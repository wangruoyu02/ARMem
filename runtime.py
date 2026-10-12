"""Shared configuration and preflight checks; no model is allocated here."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

from omegaconf import OmegaConf

from armem import ROOT, absolute_path, output_path


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--inspect-checkpoint", action="store_true")
    return parser


def load_config(args):
    stage = os.environ.get("ARMEM_STAGE")
    if stage not in ("stage1", "stage2"):
        raise RuntimeError("Use armem.py or the scripts/ launchers, not this worker directly")
    config = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/default.yaml"),
        OmegaConf.load(args.config),
        OmegaConf.from_dotlist(args.set),
    )
    OmegaConf.resolve(config)
    for key in ("generator_model_path", "fake_model_path", "real_model_path", "shared_model_path",
                "generator_ckpt", "critic_ckpt", "data_path", "readout_data_path", "i2v_data_path"):
        if config.get(key):
            config[key] = str(absolute_path(config[key]))
    config.output_path = str(output_path(config.output_path))
    config.logdir = config.output_path
    config.config_name = stage
    config.wandb_save_dir = str(output_path(Path(config.output_path) / "wandb"))
    config.no_visualize = True
    config.tf = False
    return config


def _require(path, *, directory=False):
    path = Path(path)
    exists = path.is_dir() if directory else path.is_file()
    if not exists:
        raise FileNotFoundError(f"Missing {'directory' if directory else 'file'}: {path}")
    return path


def _model_files(root, *, text_vae=False):
    root = _require(root, directory=True)
    _require(root / "config.json")
    if not any(root.glob("*.safetensors")):
        raise FileNotFoundError(f"No diffusion safetensors in {root}")
    if text_vae:
        for filename in ("models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth"):
            _require(root / filename)
        _require(root / "google/umt5-xxl", directory=True)


def preflight(config, *, inference=False, require_cuda=False):
    import torch
    from packaging.version import Version

    if Version(torch.__version__.split("+")[0]) < Version("2.5"):
        raise RuntimeError("PyTorch >= 2.5 is required by FlexAttention")
    for name in ("torchvision", "diffusers", "transformers", "tokenizers", "safetensors",
                 "einops", "ftfy", "sentencepiece", "lmdb", "wandb", "imageio", "imageio_ffmpeg"):
        importlib.import_module(name)
    _model_files(config.generator_model_path, text_vae=True)
    if not inference:
        _model_files(config.real_model_path)
        _model_files(config.fake_model_path)
        if config.get("readout_enabled", False):
            cache_root = _require(config.readout_data_path, directory=True)
            if not require_cuda:
                from utils.dataset import ReadoutPtFeatureDataset
                sample_path = next(cache_root.rglob("*.pt"), None)
                if sample_path is None:
                    raise ValueError(f"No readout .pt samples in {cache_root}")
                sample = ReadoutPtFeatureDataset(
                    sample_path, target_regions=list(config.readout_target_regions),
                    num_probes=int(config.readout_num_probes), max_load_attempts=1,
                )[0]
                print(f"Readout cache sample OK: {tuple(sample['first_frame_latent'].shape)}", flush=True)
        if config.get("i2v_data_path"):
            _require(config.i2v_data_path, directory=True)
    from utils.checkpoint import resolve_checkpoint_path
    resolve_checkpoint_path(config.generator_ckpt)
    if not inference and config.get("require_critic_ckpt", False):
        resolve_checkpoint_path(config.critic_ckpt)
        if absolute_path(config.critic_ckpt) != absolute_path(config.generator_ckpt):
            raise ValueError("Paired critic must share the generator checkpoint")
    prompt_file = _require(config.data_path)
    with prompt_file.open(encoding="utf-8") as handle:
        count = sum(bool(line.strip()) for line in handle)
    if count == 0:
        raise ValueError("Prompt file contains no nonempty lines")
    importlib.import_module("pipeline.memory_causal_inference" if inference else "trainer.memory_distillation")
    if not inference:
        from trainer.memory_distillation import Trainer
        validator = getattr(Trainer, "_validate_config", None)
        if validator is not None:
            validator(config)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Preflight: stage={os.environ['ARMEM_STAGE']}, prompts={count}, "
              f"torch={torch.__version__}, CUDA={torch.cuda.is_available()}", flush=True)
    if require_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use a GPU host. --check-only performs CPU preflight only")
        if not torch.distributed.is_nccl_available():
            raise RuntimeError("This build of PyTorch does not provide NCCL")
        from wan.modules.attention import FLASH_ATTN_2_AVAILABLE, FLASH_ATTN_3_AVAILABLE
        if not (FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE):
            raise RuntimeError("Install CUDA-compatible FlashAttention; do not silently change attention semantics")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError("Requested more local ranks than visible GPUs")
        torch.cuda.set_device(local_rank)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16-capable GPUs are required")
    return count


def inspect_checkpoint(config, *, inference=False):
    import torch
    from collections.abc import Mapping
    from utils.checkpoint import extract_generator_state_dict, load_checkpoint

    checkpoint = load_checkpoint(config.generator_ckpt)
    expected = "memory" if os.environ["ARMEM_STAGE"] == "stage2" else "parent"
    state, info = extract_generator_state_dict(
        checkpoint, str(config.generator_weights), expected_kind=expected, return_info=True)
    if not inference and config.get("require_critic_ckpt", False):
        critic = checkpoint.get("critic")
        if not isinstance(critic, Mapping) or not critic or not all(
            isinstance(value, torch.Tensor) for value in critic.values()
        ):
            raise ValueError("Stage 2 paired initialization requires a nonempty tensor-only critic")
    if inference:
        from utils.generation_contract import validate_generation_metadata
        validate_generation_metadata(checkpoint, config)
    print(f"Checkpoint OK: kind={info.checkpoint_kind}, selected={info.source_key}, "
          f"tensors={len(state)}, critic={'critic' in checkpoint}", flush=True)
    return checkpoint, state, info
