"""Final-stage, cached-VAE video inference with deterministic prompt sharding."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from runtime import common_parser, inspect_checkpoint, load_config, preflight


def prompt_indices(length: int, start: int, count: int, rank: int, world: int) -> range:
    if not 0 <= start < length or count < 0:
        raise ValueError(f"Invalid prompt range: start={start}, count={count}, available={length}")
    if world <= 0 or not 0 <= rank < world:
        raise ValueError("Invalid distributed rank")
    stop = length if count == 0 else min(length, start + count)
    return range(start + rank, stop, world)


def align_state_dict(state, target_keys):
    target = set(target_keys)
    if target.intersection(state):
        return state
    prefixed = {f"model.{key}": value for key, value in state.items()}
    return prefixed if target.intersection(prefixed) else state


def main() -> None:
    parser = common_parser(__doc__)
    parser.add_argument("--num-latent-frames", type=int, default=240)
    parser.add_argument("--num-prompts", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vae-decode-chunk-size", type=int, default=6)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    config = load_config(args)
    if args.num_latent_frames <= 0 or args.num_latent_frames % int(config.num_frame_per_block):
        raise ValueError("Latent frame count must be a positive multiple of the block size")
    if args.vae_decode_chunk_size <= 0:
        raise ValueError("VAE decode chunk size must be positive")
    count = preflight(config, inference=True, require_cuda=not args.check_only)
    prompt_indices(count, args.start_index, args.num_prompts, 0, 1)
    if args.check_only:
        if args.inspect_checkpoint:
            inspect_checkpoint(config, inference=True)
        return

    import torch
    import torch.distributed as dist
    from tqdm import tqdm
    from pipeline.memory_causal_inference import MemoryCausalInferencePipeline
    from utils.checkpoint import resolve_checkpoint_path
    from utils.dataset import TextDataset
    from utils.misc import set_seed
    from utils.video_io import write_latents_mp4_atomic

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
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
            dist.barrier()

        set_seed(args.seed)
        pipeline = MemoryCausalInferencePipeline(config, device=device)
        state = align_state_dict(state, pipeline.generator.state_dict().keys())
        pipeline.generator.load_state_dict(state, strict=True)
        del checkpoint, state
        gc.collect()
        pipeline = pipeline.to(device=device, dtype=torch.bfloat16).eval()
        dataset = TextDataset(config.data_path)
        indices = prompt_indices(len(dataset), args.start_index, args.num_prompts, rank, world)
        channels, height, width = map(int, config.image_or_video_shape[2:])
        with torch.no_grad():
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
                    set_seed(args.seed + index)
                    noise = torch.randn(
                        1, args.num_latent_frames, channels, height, width,
                        device=device, dtype=torch.bfloat16)
                    latents = pipeline.inference(
                        noise, [dataset[index]["prompts"]], return_latents=True, decode_output=False)
                    torch.cuda.empty_cache()
                    frames = write_latents_mp4_atomic(
                        path, latents, pipeline.vae, fps=16,
                        latent_chunk_size=args.vae_decode_chunk_size)
                    if frames != 4 * args.num_latent_frames - 3:
                        raise RuntimeError(f"Unexpected decoded frame count {frames}: {path}")
                    print(f"Saved {path} ({frames} frames, seed={args.seed + index})", flush=True)
                    del noise, latents
                    torch.cuda.empty_cache()
                finally:
                    lock.unlink(missing_ok=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
