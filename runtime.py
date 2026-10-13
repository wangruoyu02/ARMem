"""Shared configuration, prompt loading, and checkpoint selection."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from omegaconf import OmegaConf

from armem import ROOT, absolute_path, output_path


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[])
    return parser


def load_config(args):
    stage = os.environ.get("ARMEM_STAGE")
    if stage not in ("stage1", "stage2"):
        raise RuntimeError("Use armem.py or the scripts/ launchers, not this worker directly")
    stage_config = OmegaConf.load(args.config)
    overrides = OmegaConf.from_dotlist(args.set)
    config = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/default.yaml"),
        stage_config, overrides,
    )
    paired_training = stage == "stage2" and os.environ.get("ARMEM_COMMAND", "train") == "train"
    if paired_training:
        _configure_stage2_critic(config, stage_config, overrides)
    OmegaConf.resolve(config)
    for key in ("generator_model_path", "fake_model_path", "real_model_path", "shared_model_path",
                "generator_ckpt", "critic_ckpt", "data_path", "readout_data_path", "i2v_data_path"):
        if config.get(key):
            path = absolute_path(config[key])
            if key in ("generator_ckpt", "critic_ckpt") and path.is_dir():
                path = (path / "model.pt").resolve()
            config[key] = str(path)
    if paired_training and config.critic_init == "paired" and config.critic_ckpt != config.generator_ckpt:
        raise ValueError("Paired generator and critic must come from the same checkpoint")
    config.output_path = str(output_path(config.output_path))
    config.logdir = config.output_path
    config.config_name = stage
    config.no_visualize = True
    config.tf = False
    return config


def _configure_stage2_critic(config, stage_config, overrides):
    """Derive paired/base defaults from the final mode and generator path."""
    mode = str(config.get("critic_init", "paired")).strip().lower()
    if mode not in ("paired", "base"):
        raise ValueError("critic_init must be paired or base")
    config.critic_init = mode
    raw = OmegaConf.to_container(stage_config, resolve=False)

    def explicit(key, env_key, automatic):
        return key in overrides or env_key in os.environ or (
            key in raw and raw[key] not in automatic
        )

    explicit_critic = explicit(
        "critic_ckpt", "CRITIC_CKPT", ("${oc.env:CRITIC_CKPT,${generator_ckpt}}", "${generator_ckpt}"),
    )
    explicit_required = explicit(
        "require_critic_ckpt", "REQUIRE_CRITIC_CKPT",
        ("${oc.decode:${oc.env:REQUIRE_CRITIC_CKPT,true}}",),
    )
    if not explicit_critic:
        config.critic_ckpt = "${generator_ckpt}" if mode == "paired" else ""
    if not explicit_required:
        config.require_critic_ckpt = mode == "paired"
    required = config.get("require_critic_ckpt", False)
    if not isinstance(required, bool) or required != (mode == "paired"):
        raise ValueError(f"critic_init={mode} requires require_critic_ckpt={str(mode == 'paired').lower()}")
    if mode == "paired" and not config.get("critic_ckpt"):
        raise ValueError("critic_init=paired requires a critic checkpoint")
    if mode == "base" and config.get("critic_ckpt"):
        raise ValueError("critic_init=base requires empty critic_ckpt")


def read_prompts(path):
    """Use nonempty-line indices consistently when reading prompt files."""
    with Path(path).open(encoding="utf-8") as handle:
        prompts = [line.strip() for line in handle if line.strip()]
    if not prompts:
        raise ValueError(f"Prompt file contains no nonempty lines: {path}")
    return prompts


def inspect_checkpoint(config, *, inference=False):
    import torch
    from collections.abc import Mapping
    from common.utils.checkpoint import extract_generator_state_dict, load_checkpoint

    checkpoint = load_checkpoint(config.generator_ckpt)
    expected = "memory" if os.environ["ARMEM_STAGE"] == "stage2" else "any"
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
