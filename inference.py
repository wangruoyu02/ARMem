"""Final-stage, cached-VAE video inference with deterministic prompt sharding."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

from omegaconf import OmegaConf

from runtime import common_parser, inspect_checkpoint, load_config, read_prompts


@contextmanager
def timed_phase(timings, name, device):
    """Measure completed GPU work rather than just asynchronous kernel launches."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    try:
        yield
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings[name] = time.perf_counter() - started


def initialize_inference_device(torch, dist):
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # torchrun also sets LOCAL_RANK for one GPU; that case needs no collectives.
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl", device_id=device)
    return device


def prompt_indices(length: int, start: int, count: int, rank: int, world: int) -> range:
    if not 0 <= start < length or count < 0:
        raise ValueError(f"Invalid prompt range: start={start}, count={count}, available={length}")
    if world <= 0 or not 0 <= rank < world:
        raise ValueError("Invalid distributed rank")
    stop = length if count == 0 else min(length, start + count)
    return range(start + rank, stop, world)


def align_state_dict(state, target_keys):
    """Accept exact wrapper or bare-model state dictionaries, never partial matches."""
    target = set(target_keys)
    if target == set(state):
        return state
    prefixed = OrderedDict((f"model.{key}", value) for key, value in state.items())
    if target == set(prefixed):
        metadata = getattr(state, "_metadata", None)
        if metadata is not None:
            prefixed._metadata = {
                f"model.{key}" if key else "model": value for key, value in metadata.items()
            }
        return prefixed
    closest = prefixed if len(target.intersection(prefixed)) > len(target.intersection(state)) else state
    missing, unexpected = sorted(target - set(closest)), sorted(set(closest) - target)
    raise ValueError(
        f"Checkpoint keys do not match the generator: {len(missing)} missing "
        f"(examples: {missing[:5]}), {len(unexpected)} unexpected (examples: {unexpected[:5]})"
    )


def main() -> None:
    startup_started = time.perf_counter()
    parser = common_parser(__doc__)
    parser.add_argument("--num-latent-frames", type=int, default=240)
    parser.add_argument("--num-prompts", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vae-decode-chunk-size", type=int, default=6)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--keep-text-encoder-on-gpu", action="store_true")
    args = parser.parse_args()
    config = load_config(args)
    if args.num_latent_frames <= 0 or args.num_latent_frames % int(config.num_frame_per_block):
        raise ValueError("Latent frame count must be a positive multiple of the block size")
    if args.vae_decode_chunk_size <= 0:
        raise ValueError("VAE decode chunk size must be positive")
    prompts = read_prompts(config.data_path)
    prompt_indices(len(prompts), args.start_index, args.num_prompts, 0, 1)

    import torch
    import torch.distributed as dist
    from tqdm import tqdm
    from pipeline.memory_causal_inference import MemoryCausalInferencePipeline
    from common.utils.checkpoint import resolve_checkpoint_path
    from common.utils.misc import set_seed
    from common.wan.attention import FLASH_ATTN_2_AVAILABLE, FLASH_ATTN_3_AVAILABLE
    from utils.video_io import write_latents_mp4_atomic

    device = initialize_inference_device(torch, dist)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    hardware = {
        "gpu": torch.cuda.get_device_name(device),
        "gpu_memory_gib": torch.cuda.get_device_properties(device).total_memory / 1024**3,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "attention_backend": "flash_attn_3" if FLASH_ATTN_3_AVAILABLE else (
            "flash_attn_2" if FLASH_ATTN_2_AVAILABLE else "torch_sdpa"),
        "dtype": "bfloat16", "rank": rank,
    }
    print(f"GPU: {hardware['gpu']}; attention: {hardware['attention_backend']}; "
          f"PyTorch: {hardware['torch']}; CUDA: {hardware['cuda']}", flush=True)
    try:
        checkpoint, state, info = inspect_checkpoint(config, inference=True)
        output = Path(config.output_path)
        output.mkdir(parents=True, exist_ok=True)
        checkpoint_path = resolve_checkpoint_path(config.generator_ckpt).resolve()
        stat = checkpoint_path.stat()
        metadata = {
            "stage": "stage2", "checkpoint": str(checkpoint_path),
            "checkpoint_size": stat.st_size, "checkpoint_mtime_ns": stat.st_mtime_ns,
            "generator_weights": info.source_key, "seed": args.seed,
            "prompt_sha256": hashlib.sha256(Path(config.data_path).read_bytes()).hexdigest(),
            "num_latent_frames": args.num_latent_frames,
            "pixel_frames": 4 * args.num_latent_frames - 3, "fps": 16,
            "generation_config": checkpoint["generation_config"],
            "image_or_video_shape": list(config.image_or_video_shape),
            "denoising_step_list": list(config.denoising_step_list),
        }
        if rank == 0:
            manifest = output / "run.json"
            if manifest.exists():
                if json.loads(manifest.read_text(encoding="utf-8")) != metadata:
                    raise ValueError("Output directory belongs to a different run; choose a new --output")
            else:
                with manifest.open("x", encoding="utf-8") as handle:
                    json.dump(metadata, handle, indent=2, ensure_ascii=False)
            config_path = output / "inference_config.yaml"
            if config_path.is_symlink():
                raise ValueError(f"Refusing an output config symlink: {config_path}")
            if not config_path.exists():
                with config_path.open("x", encoding="utf-8") as handle:
                    handle.write(OmegaConf.to_yaml(config, resolve=True))
        if dist.is_initialized():
            dist.barrier(device_ids=[device.index])

        set_seed(args.seed)
        pipeline = MemoryCausalInferencePipeline(config, device=device)
        state = align_state_dict(state, pipeline.generator.state_dict().keys())
        pipeline.generator.load_state_dict(state, strict=True)
        del checkpoint, state
        gc.collect()
        pipeline = pipeline.to(dtype=torch.bfloat16).eval()
        pipeline.generator.to(device=device)
        pipeline.vae.to(device=device)
        torch.cuda.synchronize(device)
        startup_seconds = time.perf_counter() - startup_started
        print(f"Model ready: startup {startup_seconds:.2f}s (excluded from per-video timings)", flush=True)
        indices = prompt_indices(len(prompts), args.start_index, args.num_prompts, rank, world)
        channels, height, width = map(int, config.image_or_video_shape[2:])
        with torch.inference_mode():
            for index in tqdm(indices, disable=rank != 0):
                path = output / f"sample_{index:05d}.mp4"
                if path.exists():
                    if args.skip_existing and path.stat().st_size > 0:
                        continue
                    raise FileExistsError(f"Refusing to overwrite {path}; use --skip-existing or a new --output")
                lock = path.with_suffix(".lock")
                with lock.open("x", encoding="utf-8") as handle:
                    handle.write(f"rank={rank}\n")
                try:
                    timings = {}
                    torch.cuda.reset_peak_memory_stats(device)
                    total_started = time.perf_counter()
                    with timed_phase(timings, "text_seconds", device):
                        pipeline.text_encoder.to(device=device)
                        conditional = pipeline.encode_prompts([prompts[index]])
                        if not args.keep_text_encoder_on_gpu:
                            pipeline.text_encoder.to(device="cpu")
                            torch.cuda.empty_cache()
                    with timed_phase(timings, "denoise_seconds", device):
                        set_seed(args.seed + index)
                        noise = torch.randn(
                            1, args.num_latent_frames, channels, height, width,
                            device=device, dtype=torch.bfloat16)
                        latents = pipeline.inference(
                            noise, conditional_dict=conditional, return_latents=True, decode_output=False)
                    with timed_phase(timings, "decode_and_write_seconds", device):
                        torch.cuda.empty_cache()
                        frames = write_latents_mp4_atomic(
                            path, latents, pipeline.vae, fps=16,
                            latent_chunk_size=args.vae_decode_chunk_size, timings=timings)
                    timings["total_seconds"] = time.perf_counter() - total_started
                    if frames != 4 * args.num_latent_frames - 3:
                        raise RuntimeError(f"Unexpected decoded frame count {frames}: {path}")
                    performance = {
                        **hardware, **timings, "startup_seconds": startup_seconds,
                        "frames": frames, "num_latent_frames": args.num_latent_frames,
                        "seed": args.seed + index, "generator_weights": info.source_key,
                        "denoising_steps": len(pipeline.steps),
                        "end_to_end_fps": frames / timings["total_seconds"],
                        "denoise_fps": frames / timings["denoise_seconds"],
                        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                    }
                    path.with_suffix(".timings.json").write_text(
                        json.dumps(performance, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"Saved {path} ({frames} frames, seed={args.seed + index})", flush=True)
                    print(
                        f"Timing: text={timings['text_seconds']:.2f}s, "
                        f"denoise={timings['denoise_seconds']:.2f}s, "
                        f"VAE={timings['vae_decode_seconds']:.2f}s, "
                        f"pixel transfer={timings['pixel_transfer_seconds']:.2f}s, "
                        f"video write={timings['video_write_seconds']:.2f}s; "
                        f"total={timings['total_seconds']:.2f}s, "
                        f"{performance['end_to_end_fps']:.2f} FPS "
                        f"(denoise only: {performance['denoise_fps']:.2f} FPS)", flush=True)
                    del noise, latents, conditional
                    torch.cuda.empty_cache()
                finally:
                    lock.unlink(missing_ok=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
