"""The shared backbone must retain each stage's checkpoint and class contract."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from armem import ROOT


ROUNDTRIP = textwrap.dedent("""
    import sys
    from pathlib import Path
    import torch
    from wan.modules.causal_model import (
        CausalWanModel, CausalWanAttentionBlock, CausalWanSelfAttention,
    )

    torch.manual_seed(7)
    destination = Path(sys.argv[1])
    original = CausalWanModel(
        dim=32, ffn_dim=64, freq_dim=16, num_heads=4, num_layers=1,
        text_len=8, local_attn_size=9, sink_size=3,
    )
    original.save_pretrained(destination / "base", safe_serialization=True)
    restored = CausalWanModel.from_pretrained(
        destination / "base", local_files_only=True, low_cpu_mem_usage=False,
    )
    assert restored.config.dim == 32
    assert restored.config.num_layers == 1
    assert restored.config.local_attn_size == 9
    assert restored.config.sink_size == 3

    for model in (original, restored):
        assert type(model.blocks[0]) is CausalWanAttentionBlock
        assert type(model.blocks[0].self_attn) is CausalWanSelfAttention
        assert type(model.blocks[0]).__name__ == "CausalWanAttentionBlock"
    base = original.state_dict()
    assert set(base) == set(restored.state_dict())
    assert "blocks.0.self_attn.q.weight" in base
    for key, value in base.items():
        assert torch.equal(value, restored.state_dict()[key]), key

    for model in (original, restored):
        model.enable_recurrent_memory(
            num_tokens=4, memory_dim=8, lora_rank=2, lora_alpha=2.0,
        )
    state = original.state_dict()
    assert set(base).issubset(state)
    assert "memory_interface.memory_init" in state
    assert "blocks.0.self_attn.memory_read_lora.q.a.weight" in state
    assert "blocks.0.self_attn.memory_write_lora.q.a.weight" in state
    assert not any(key.startswith(("shared.", "backbone.", "base_model.")) for key in state)
    torch.save(state, destination / "memory.pt")
    result = restored.load_state_dict(
        torch.load(destination / "memory.pt", weights_only=True), strict=True,
    )
    assert not result.missing_keys and not result.unexpected_keys
    for key, value in state.items():
        assert torch.equal(value, restored.state_dict()[key]), key
""")


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_stage_model_pretrained_and_memory_roundtrip(stage, tmp_path):
    # Each stage exposes the same module names and needs a fresh interpreter.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "stages" / stage), str(ROOT)))
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", ROUNDTRIP, str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
