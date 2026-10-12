from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf

from armem import ROOT, PATH_KEYS, build_launch, output_path, parser
from inference import prompt_indices
from runtime import load_config


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in PATH_KEYS | {
        "GENERATOR_CKPT", "GENERATOR_WEIGHTS", "CRITIC_CKPT", "CRITIC_INIT",
        "DATA_PATH", "LOGDIR", "GPUS_PER_NODE", "NNODES", "NODE_RANK", "MASTER_ADDR",
        "MASTER_PORT", "READOUT_ENABLED", "MAX_STEPS", "LONG_LORA_ENABLED",
    }:
        monkeypatch.delenv(key, raising=False)


def launch(*arguments):
    args = parser().parse_args([*arguments, "--paths", "configs/paths.example.json"])
    return build_launch(args)


def test_stage1_uses_ode_and_single_stage_import_path():
    command, env = launch("train", "--stage", "stage1")
    assert env["GENERATOR_CKPT"] == str(ROOT / "checkpoints/ode_init.pt")
    assert env["GENERATOR_WEIGHTS"] == "auto"
    assert env["PYTHONPATH"] == str(ROOT / "stages/stage1")
    assert "torch.distributed.run" in command and "--standalone" in command
    assert command[0] == sys.executable


def test_stage2_inherits_paired_ema_and_critic():
    _, env = launch("train", "--stage", "stage2")
    assert env["GENERATOR_CKPT"] == str(ROOT / "checkpoints/stage1/checkpoint_000600.pt")
    assert env["CRITIC_CKPT"] == env["GENERATOR_CKPT"]
    assert env["GENERATOR_WEIGHTS"] == "ema"
    assert env["REQUIRE_CRITIC_CKPT"] == "true"


def test_base_critic_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("CRITIC_INIT", "base")
    _, env = launch("train", "--stage", "stage2")
    assert env["CRITIC_CKPT"] == ""
    assert env["REQUIRE_CRITIC_CKPT"] == "false"
    monkeypatch.setenv("CRITIC_CKPT", "different.pt")
    with pytest.raises(ValueError, match="empty CRITIC_CKPT"):
        launch("train", "--stage", "stage2")


def test_inference_uses_final_checkpoint_and_benchmark():
    command, env = launch("infer", "--num-prompts", "0")
    assert env["GENERATOR_CKPT"] == str(ROOT / "checkpoints/stage2/checkpoint_001000.pt")
    assert env["DATA_PATH"] == str(ROOT / "data/MovieGenVideoBench_extended.txt")
    assert command[command.index("--num-latent-frames") + 1] == "240"
    assert command[command.index("--num-prompts") + 1] == "0"


def test_check_only_does_not_start_torchrun():
    command, _ = launch("infer", "--check-only", "--inspect-checkpoint")
    assert "torch.distributed.run" not in command
    assert "--inspect-checkpoint" in command


def test_cli_overrides_profile_and_environment(monkeypatch):
    monkeypatch.setenv("GENERATOR_CKPT", "old.pt")
    monkeypatch.setenv("DATA_PATH", "old.txt")
    _, env = launch("infer", "--checkpoint", "new.pt", "--prompts", "new.txt",
                    "--generator-weights", "online")
    assert env["GENERATOR_CKPT"] == str(ROOT / "new.pt")
    assert env["DATA_PATH"] == str(ROOT / "new.txt")
    assert env["GENERATOR_WEIGHTS"] == "online"


def test_multinode_requires_address_and_preserves_argv():
    with pytest.raises(ValueError, match="master-addr"):
        launch("train", "--stage", "stage2", "--nnodes", "2")
    command, _ = launch("train", "--stage", "stage2", "--nnodes", "2",
                        "--node-rank", "1", "--master-addr", "training-node-0")
    assert "--nnodes=2" in command and "--node_rank=1" in command
    assert "--master_addr=training-node-0" in command
    assert "--standalone" not in command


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


def test_output_must_stay_inside_repo(tmp_path):
    with pytest.raises(ValueError):
        output_path(ROOT.parent / "outside")
    with pytest.raises(ValueError):
        output_path(ROOT)
    link = tmp_path / "outside-link"
    link.symlink_to(ROOT.parent, target_is_directory=True)
    with pytest.raises(ValueError):
        output_path(link / "new-output")
    assert output_path("outputs/test") == ROOT / "outputs/test"


def test_cache_and_distributed_environment_are_isolated(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/unrelated/package")
    monkeypatch.setenv("RANK", "99")
    _, env = launch("infer")
    assert "RANK" not in env
    assert env["PYTHONPATH"] == str(ROOT / "stages/stage2")
    for key in ("HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "TMPDIR", "WANDB_DIR"):
        assert Path(env[key]).is_relative_to(ROOT)
    assert env["HF_HUB_OFFLINE"] == "1"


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


def test_config_override_cannot_escape_output_boundary(monkeypatch):
    _, env = launch("train", "--stage", "stage1")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    args = type("Args", (), {
        "config": str(ROOT / "configs/stage1.yaml"),
        "set": [f"output_path={ROOT.parent / 'outside'}"],
    })()
    with pytest.raises(ValueError):
        load_config(args)
