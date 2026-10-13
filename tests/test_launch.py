from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf

from armem import ROOT, PATH_KEYS, absolute_path, build_launch, output_path, parser
from inference import align_state_dict, prompt_indices
from runtime import inspect_checkpoint, load_config, read_prompts


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in PATH_KEYS | {
        "GENERATOR_CKPT", "GENERATOR_WEIGHTS", "CRITIC_CKPT", "CRITIC_INIT",
        "REQUIRE_CRITIC_CKPT", "ARMEM_COMMAND", "ARMEM_STAGE",
        "DATA_PATH", "LOGDIR", "GPUS_PER_NODE", "NNODES", "NODE_RANK", "MASTER_ADDR",
        "MASTER_PORT", "READOUT_ENABLED", "MAX_STEPS", "LONG_LORA_ENABLED",
        "ARMEM_CACHE_DIR", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "TMPDIR",
        "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "WANDB_DIR", "WANDB_CACHE_DIR",
        "WANDB_CONFIG_DIR", "MPLCONFIGDIR", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    }:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MASTER_ADDR", "training-node-0")


def launch(*arguments):
    args = parser().parse_args([*arguments, "--paths", "configs/paths.example.json"])
    return build_launch(args)


def resolved_launch(monkeypatch, *arguments):
    args = parser().parse_args([*arguments, "--paths", "configs/paths.example.json"])
    _, env = build_launch(args)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    args.config = str(absolute_path(args.config or f"configs/{args.stage}.yaml"))
    return load_config(args)


def test_stage1_uses_ode_and_single_stage_import_path():
    command, env = launch("train", "--stage", "stage1")
    assert env["GENERATOR_CKPT"] == str(ROOT / "checkpoints/ode_init.pt")
    assert env["GENERATOR_WEIGHTS"] == "auto"
    assert env["PYTHONPATH"] == str(ROOT / "stages/stage1")
    assert "torch.distributed.run" in command and "--standalone" not in command
    assert "--nnodes=2" in command and "--nproc_per_node=8" in command
    assert command[0] == sys.executable


def test_stage2_inherits_paired_ema_and_critic(monkeypatch):
    config = resolved_launch(monkeypatch, "train", "--stage", "stage2")
    assert config.generator_ckpt == str(ROOT / "checkpoints/stage1/checkpoint_000600.pt")
    assert config.critic_ckpt == config.generator_ckpt
    assert config.generator_weights == "ema"
    assert config.require_critic_ckpt is True


def test_base_critic_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("CRITIC_INIT", "base")
    config = resolved_launch(monkeypatch, "train", "--stage", "stage2")
    assert config.critic_ckpt == ""
    assert config.require_critic_ckpt is False
    monkeypatch.setenv("CRITIC_CKPT", "different.pt")
    with pytest.raises(ValueError, match="empty critic_ckpt"):
        resolved_launch(monkeypatch, "train", "--stage", "stage2")


def test_inference_uses_final_checkpoint_and_benchmark():
    command, env = launch("infer", "--num-prompts", "0")
    assert "--nnodes=1" in command and "--nproc_per_node=1" in command
    assert "--standalone" in command
    assert env["GENERATOR_CKPT"] == str(ROOT / "checkpoints/armem_stage2.pt")
    assert env["DATA_PATH"] == str(ROOT / "prompts/MovieGenVideoBench_extended.txt")
    assert command[command.index("--num-latent-frames") + 1] == "240"
    assert command[command.index("--num-prompts") + 1] == "0"


def test_cli_overrides_profile_and_environment(monkeypatch):
    monkeypatch.setenv("GENERATOR_CKPT", "old.pt")
    monkeypatch.setenv("DATA_PATH", "old.txt")
    _, env = launch("infer", "--checkpoint", "new.pt", "--prompts", "new.txt",
                    "--generator-weights", "online")
    assert env["GENERATOR_CKPT"] == str(ROOT / "new.pt")
    assert env["DATA_PATH"] == str(ROOT / "new.txt")
    assert env["GENERATOR_WEIGHTS"] == "online"


def test_multinode_requires_address_and_preserves_argv(monkeypatch):
    monkeypatch.delenv("MASTER_ADDR")
    with pytest.raises(ValueError, match="master-addr"):
        launch("train", "--stage", "stage2")
    command, _ = launch("train", "--stage", "stage2", "--nnodes", "2",
                        "--node-rank", "1", "--master-addr", "training-node-0")
    assert "--nnodes=2" in command and "--nproc_per_node=8" in command
    assert "--node_rank=1" in command
    assert "--master_addr=training-node-0" in command
    assert "--standalone" not in command


def test_single_node_training_remains_an_explicit_override(monkeypatch):
    monkeypatch.delenv("MASTER_ADDR")
    command, _ = launch("train", "--stage", "stage1", "--nnodes", "1")
    assert "--nnodes=1" in command and "--nproc_per_node=8" in command
    assert "--standalone" in command


@pytest.mark.parametrize("arguments", [
    ("infer", "--num-latent-frames", "22"),
    ("infer", "--num-prompts", "-1"),
    ("infer", "--start-index", "-1"),
    ("infer", "--vae-decode-chunk-size", "0"),
    ("infer", "--nproc-per-node", "0"),
    ("train", "--stage", "stage1", "--max-steps", "0"),
])
def test_invalid_launch_values_rejected(arguments):
    with pytest.raises(ValueError):
        launch(*arguments)


def test_output_accepts_external_storage_but_not_repository_root(tmp_path):
    assert output_path(tmp_path / "renders") == tmp_path / "renders"
    with pytest.raises(ValueError):
        output_path(ROOT)
    link = tmp_path / "outside-link"
    link.symlink_to(ROOT.parent, target_is_directory=True)
    assert output_path(link / "new-output") == ROOT.parent / "new-output"
    assert output_path("outputs/test") == ROOT / "outputs/test"


def test_cache_and_distributed_environment_are_isolated(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/unrelated/package")
    monkeypatch.setenv("RANK", "99")
    _, env = launch("infer")
    assert "RANK" not in env
    assert env["PYTHONPATH"] == str(ROOT / "stages/stage2")
    for key in ("HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "TMPDIR"):
        assert Path(env[key]).is_relative_to(ROOT)
    assert "HF_HUB_OFFLINE" not in env


def test_user_cache_and_offline_preferences_are_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("ARMEM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "shared-huggingface"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _, env = launch("infer", "--output", str(tmp_path / "videos"))
    assert env["HF_HOME"] == str(tmp_path / "shared-huggingface")
    assert env["TMPDIR"] == str(tmp_path / "scratch")
    assert env["TORCH_HOME"] == str(tmp_path / "cache/torch")
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["LOGDIR"] == str(tmp_path / "videos")


def test_text_encoder_gpu_option_is_forwarded():
    command, _ = launch("infer", "--keep-text-encoder-on-gpu")
    assert "--keep-text-encoder-on-gpu" in command


def test_profile_rejects_executable_or_secret_fields(tmp_path):
    path = tmp_path / "paths.json"
    path.write_text(json.dumps({"WANDB_API_KEY": "not-a-resource"}), encoding="utf-8")
    args = parser().parse_args(["infer", "--paths", str(path)])
    with pytest.raises(ValueError, match="mapping with keys"):
        build_launch(args)


def test_prompt_shards_have_no_padding_or_duplicates():
    shards = [list(prompt_indices(11, 2, 7, rank, 3)) for rank in range(3)]
    assert shards == [[2, 5, 8], [3, 6], [4, 7]]
    assert sorted(index for shard in shards for index in shard) == list(range(2, 9))
    assert list(prompt_indices(3, 0, 0, 7, 8)) == []
    assert list(prompt_indices(3, 1, 0, 0, 1)) == [1, 2]
    with pytest.raises(ValueError):
        prompt_indices(3, 3, 1, 0, 1)


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_resolved_stage_configs_preserve_algorithm(stage, monkeypatch):
    _, env = launch("train", "--stage", stage)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    args = type("Args", (), {"config": str(ROOT / f"configs/{stage}.yaml"), "set": []})()
    config = load_config(args)
    assert config.denoising_step_list == [1000, 750, 500, 250]
    assert config.model_kwargs.sink_size == 3
    assert config.model_kwargs.local_attn_size == 9
    assert config.max_steps == 2000
    assert config.readout_enabled == (stage == "stage1")
    assert config.save_critic == (stage == "stage1")
    assert config.generator_weights == ("auto" if stage == "stage1" else "ema")
    if stage == "stage2":
        assert config.clean_first_block_memory_bootstrap
        assert config.stream_total_latent_frames == 240
        assert not config.long_lora.enabled
        assert config.long_critic_warmup_steps == 100


def test_config_override_accepts_external_output(monkeypatch, tmp_path):
    _, env = launch("train", "--stage", "stage1")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    args = type("Args", (), {
        "config": str(ROOT / "configs/stage1.yaml"),
        "set": [f"output_path={tmp_path / 'outside'}"],
    })()
    assert load_config(args).output_path == str(tmp_path / "outside")


def test_generator_override_updates_implicit_paired_critic(monkeypatch):
    config = resolved_launch(
        monkeypatch, "train", "--stage", "stage2", "--set", "generator_ckpt=new.pt",
    )
    assert config.generator_ckpt == str(ROOT / "new.pt")
    assert config.critic_ckpt == config.generator_ckpt


def test_final_mode_override_derives_critic_defaults(monkeypatch):
    monkeypatch.setenv("CRITIC_INIT", "paired")
    config = resolved_launch(
        monkeypatch, "train", "--stage", "stage2", "--set", "critic_init=base",
    )
    assert config.critic_init == "base"
    assert config.critic_ckpt == ""
    assert config.require_critic_ckpt is False
    monkeypatch.setenv("CRITIC_INIT", "base")
    config = resolved_launch(
        monkeypatch, "train", "--stage", "stage2", "--set", "critic_init=paired",
    )
    assert config.critic_init == "paired"
    assert config.critic_ckpt == config.generator_ckpt
    assert config.require_critic_ckpt is True


@pytest.mark.parametrize("mode,required", [("base", "true"), ("paired", "false")])
def test_explicit_contradictory_critic_requirement_is_rejected(monkeypatch, mode, required):
    with pytest.raises(ValueError, match=f"critic_init={mode} requires require_critic_ckpt"):
        resolved_launch(
            monkeypatch, "train", "--stage", "stage2", "--set", f"critic_init={mode}",
            "--set", f"require_critic_ckpt={required}",
        )


def test_final_explicit_critic_values_override_environment(monkeypatch):
    monkeypatch.setenv("CRITIC_INIT", "paired")
    monkeypatch.setenv("CRITIC_CKPT", "old.pt")
    monkeypatch.setenv("REQUIRE_CRITIC_CKPT", "true")
    config = resolved_launch(
        monkeypatch, "train", "--stage", "stage2", "--set", "critic_init=base",
        "--set", "critic_ckpt=", "--set", "require_critic_ckpt=false",
    )
    assert not config.critic_ckpt
    assert config.require_critic_ckpt is False


def test_explicit_paired_path_is_not_silently_replaced(monkeypatch):
    monkeypatch.setenv("CRITIC_CKPT", "old.pt")
    with pytest.raises(ValueError, match="same checkpoint"):
        resolved_launch(
            monkeypatch, "train", "--stage", "stage2", "--set", "generator_ckpt=new.pt",
        )


def test_checkpoint_directory_and_file_have_same_paired_identity(monkeypatch, tmp_path):
    checkpoint_dir = tmp_path / "checkpoint_000600"
    checkpoint_dir.mkdir()
    checkpoint_file = checkpoint_dir / "model.pt"
    checkpoint_file.touch()
    monkeypatch.setenv("CRITIC_CKPT", str(checkpoint_file))
    config = resolved_launch(
        monkeypatch, "train", "--stage", "stage2", "--checkpoint", str(checkpoint_dir),
    )
    assert config.generator_ckpt == config.critic_ckpt == str(checkpoint_file)


def test_inference_ignores_training_critic_mode_settings(monkeypatch):
    monkeypatch.setenv("CRITIC_INIT", "base")
    monkeypatch.setenv("CRITIC_CKPT", "unused.pt")
    monkeypatch.setenv("REQUIRE_CRITIC_CKPT", "true")
    config = resolved_launch(monkeypatch, "infer")
    assert config.generator_ckpt == str(ROOT / "checkpoints/armem_stage2.pt")


def test_prompt_loading_preserves_nonempty_line_indices(tmp_path):
    path = tmp_path / "prompts.txt"
    path.write_text("\n  first scene  \n\nsecond scene\n", encoding="utf-8")
    assert read_prompts(path) == ["first scene", "second scene"]
    path.write_text(" \n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no nonempty"):
        read_prompts(path)


def test_state_dict_alignment_is_exact_and_preserves_metadata():
    from collections import OrderedDict

    state = OrderedDict([("weight", object()), ("bias", object())])
    state._metadata = {"": {"version": 1}}
    target = ["model.weight", "model.bias"]
    aligned = align_state_dict(state, target)
    assert list(aligned) == target
    assert aligned._metadata == {"model": {"version": 1}}
    assert align_state_dict(aligned, target) is aligned
    with pytest.raises(ValueError, match="1 missing"):
        align_state_dict({"model.weight": object()}, target)
    with pytest.raises(ValueError, match="1 unexpected"):
        align_state_dict({**aligned, "extra": object()}, target)


def test_stage1_checkpoint_inspection_accepts_memory_warm_start(monkeypatch, tmp_path):
    import torch

    path = tmp_path / "warm_start.pt"
    torch.save({"generator": {"model.memory_interface.tokens": torch.ones(1)}}, path)
    monkeypatch.setenv("ARMEM_STAGE", "stage1")
    config = OmegaConf.create({"generator_ckpt": str(path), "generator_weights": "auto"})
    _, state, selection = inspect_checkpoint(config)
    assert selection.checkpoint_kind == "memory"
    assert "model.memory_interface.tokens" in state
