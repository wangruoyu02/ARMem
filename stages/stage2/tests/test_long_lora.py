from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from utils.long_lora import (
    LongLoRALinear,
    inject_long_lora,
    is_long_lora_parameter,
    is_long_lora_parameter_name,
    iter_long_lora_named_parameters,
    summarize_long_lora,
)
import pipeline.memory_causal_inference as inference_module


class _MemoryBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4, 4, bias=False)


class CausalWanAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q = nn.Linear(4, 4)
        self.self_attn.k = nn.Linear(4, 4)
        self.self_attn.memory_read_lora = _MemoryBranch()
        self.self_attn.memory_write_lora = _MemoryBranch()
        self.cross_attn = nn.Module()
        self.cross_attn.q = nn.Linear(4, 4)
        self.ffn = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4))
        # Not present here in the production topology, but keeping one inside
        # the toy target block verifies that the path exclusion is explicit.
        self.memory_interface = nn.Module()
        self.memory_interface.in_proj = nn.Linear(4, 4)


class WanAttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q = nn.Linear(4, 4)
        self.cross_attn = nn.Module()
        self.cross_attn.q = nn.Linear(4, 4)
        self.ffn = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4))


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([CausalWanAttentionBlock()])
        self.critic_blocks = nn.ModuleList([WanAttentionBlock()])
        self.memory_interface = nn.Module()
        self.memory_interface.in_proj = nn.Linear(4, 4)
        self.outside = nn.Linear(4, 4)


def _backbone_output(block: CausalWanAttentionBlock, x: torch.Tensor) -> torch.Tensor:
    return (
        block.self_attn.q(x)
        + block.self_attn.k(x)
        + block.cross_attn.q(x)
        + block.ffn(x)
    )


def test_generator_injection_is_broad_but_excludes_memory_and_critic():
    torch.manual_seed(0)
    model = _ToyModel()
    x = torch.randn(2, 4)
    expected = _backbone_output(model.blocks[0], x)
    old_weight = model.blocks[0].self_attn.q.weight
    old_keys = set(model.state_dict())

    stats = inject_long_lora(
        model,
        block_class_names=("CausalWanAttentionBlock",),
        rank=2,
        alpha=4.0,
        dropout=0.0,
    )

    assert stats.target_block_count == 1
    assert stats.target_linear_count == 5
    assert stats.injected_linear_count == 5
    assert stats.existing_linear_count == 0
    assert stats.lora_tensor_count == 10
    assert stats.lora_parameter_count == 2 * ((4 + 4) + (4 + 4) + (4 + 4) + (4 + 8) + (8 + 4))
    assert isinstance(model.blocks[0].self_attn.q, LongLoRALinear)
    assert isinstance(model.blocks[0].self_attn.k, LongLoRALinear)
    assert isinstance(model.blocks[0].cross_attn.q, LongLoRALinear)
    assert isinstance(model.blocks[0].ffn[0], LongLoRALinear)
    assert isinstance(model.blocks[0].ffn[2], LongLoRALinear)
    assert model.blocks[0].self_attn.q.weight is old_weight
    assert not isinstance(
        model.blocks[0].self_attn.memory_read_lora.q, LongLoRALinear
    )
    assert not isinstance(
        model.blocks[0].self_attn.memory_write_lora.q, LongLoRALinear
    )
    assert not isinstance(model.blocks[0].memory_interface.in_proj, LongLoRALinear)
    assert not isinstance(model.memory_interface.in_proj, LongLoRALinear)
    assert not isinstance(model.critic_blocks[0].self_attn.q, LongLoRALinear)
    assert not isinstance(model.outside, LongLoRALinear)

    # B starts at zero, so injection is exactly function preserving.
    torch.testing.assert_close(_backbone_output(model.blocks[0], x), expected)
    assert torch.count_nonzero(
        model.blocks[0].self_attn.q.long_lora_B.weight
    ).item() == 0

    # Every old key remains load-compatible at the original module path.
    assert old_keys.issubset(model.state_dict().keys())
    assert "blocks.0.self_attn.q.weight" in model.state_dict()
    assert "blocks.0.self_attn.q.long_lora_A.weight" in model.state_dict()


def test_critic_injection_targets_only_bidirectional_attention_blocks():
    model = _ToyModel()
    stats = inject_long_lora(
        model, block_class_names=("WanAttentionBlock",), rank=3
    )

    assert stats.block_class_names == ("WanAttentionBlock",)
    assert stats.target_block_count == 1
    assert stats.target_linear_count == 4
    assert isinstance(model.critic_blocks[0].self_attn.q, LongLoRALinear)
    assert isinstance(model.critic_blocks[0].cross_attn.q, LongLoRALinear)
    assert isinstance(model.critic_blocks[0].ffn[0], LongLoRALinear)
    assert isinstance(model.critic_blocks[0].ffn[2], LongLoRALinear)
    assert not isinstance(model.blocks[0].self_attn.q, LongLoRALinear)


def test_parameter_identification_stats_and_initial_gradient_contract():
    model = _ToyModel()
    inject_long_lora(
        model, block_class_names=("CausalWanAttentionBlock",), rank=2
    )
    adapter = model.blocks[0].self_attn.q
    x = torch.randn(2, 4)
    adapter(x).sum().backward()

    named = tuple(iter_long_lora_named_parameters(model))
    assert len(named) == 10
    assert all(is_long_lora_parameter_name(item.name) for item in named)
    assert all(is_long_lora_parameter(item.name) for item in named)
    assert adapter.long_lora_B.weight.grad is not None
    assert torch.count_nonzero(adapter.long_lora_B.weight.grad).item() > 0
    # With B=0, the first backward updates B but cannot yet reach A.
    torch.testing.assert_close(
        adapter.long_lora_A.weight.grad,
        torch.zeros_like(adapter.long_lora_A.weight.grad),
    )

    inspected = summarize_long_lora(
        model, block_class_names=("CausalWanAttentionBlock",)
    )
    assert inspected.existing_linear_count == 5
    assert inspected.injected_linear_count == 0
    assert inspected.lora_tensor_count == 10
    assert inspected.lora_parameter_count == sum(
        item.parameter.numel() for item in named
    )


def test_repeated_injection_is_idempotent_and_validates_configuration():
    model = _ToyModel()
    first = inject_long_lora(
        model,
        block_class_names=("CausalWanAttentionBlock",),
        rank=2,
        alpha=2.0,
    )
    state = copy.deepcopy(model.state_dict())
    second = inject_long_lora(
        model,
        block_class_names=("CausalWanAttentionBlock",),
        rank=2,
        alpha=2.0,
    )

    assert first.injected_linear_count == 5
    assert second.injected_linear_count == 0
    assert second.existing_linear_count == 5
    assert model.state_dict().keys() == state.keys()
    for key, value in state.items():
        torch.testing.assert_close(model.state_dict()[key], value)

    with pytest.raises(ValueError, match="different rank/alpha/dropout"):
        inject_long_lora(
            model,
            block_class_names=("CausalWanAttentionBlock",),
            rank=4,
            alpha=4.0,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rank": 0}, "rank must be positive"),
        ({"rank": 2, "alpha": 0.0}, "alpha must be positive"),
        ({"rank": 2, "dropout": 1.0}, "dropout must be in"),
    ],
)
def test_invalid_lora_configuration_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        inject_long_lora(
            _ToyModel(),
            block_class_names=("CausalWanAttentionBlock",),
            **kwargs,
        )


def test_missing_target_block_is_rejected():
    with pytest.raises(ValueError, match="no target transformer blocks"):
        inject_long_lora(
            nn.Sequential(nn.Linear(4, 4)),
            block_class_names=("CausalWanAttentionBlock",),
        )


def test_inference_injects_matching_generator_long_lora_before_checkpoint_load(monkeypatch):
    calls = []

    class Wrapper(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            self.model = nn.Module()

        @staticmethod
        def get_scheduler():
            return SimpleNamespace(timesteps=torch.arange(1000, -1, -1))

    class Encoder(nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()

    class VAE(nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()

    def inject(model, **kwargs):
        calls.append((model, kwargs))
        return SimpleNamespace(target_linear_count=30)

    monkeypatch.setattr(inference_module, "WanDiffusionWrapper", Wrapper)
    monkeypatch.setattr(inference_module, "WanTextEncoder", Encoder)
    monkeypatch.setattr(inference_module, "WanVAEWrapper", VAE)
    monkeypatch.setattr(inference_module, "inject_long_lora", inject)
    args = SimpleNamespace(
        model_kwargs={"sink_size": 1, "local_attn_size": 9},
        generator_model_path="/models/wan-1.3b",
        shared_model_path="/models/wan-1.3b",
        num_memory_tokens=16,
        memory_dim=512,
        memory_lora_rank=32,
        memory_lora_alpha=32.0,
        memory_lora_dropout=0.0,
        long_lora=SimpleNamespace(enabled=True, rank=256, alpha=256.0, dropout=0.0),
        denoising_step_list=[1000, 750, 500, 250],
        warp_denoising_step=False,
        num_frame_per_block=3,
        context_noise=0,
        relative_rope_horizon_frames=21,
        num_training_frames=21,
        clean_first_block_memory_bootstrap=True,
    )

    pipeline = inference_module.MemoryCausalInferencePipeline(
        args, device=torch.device("cpu")
    )

    assert calls == [
        (
            pipeline.generator.model,
            {
                "block_class_names": ("CausalWanAttentionBlock",),
                "rank": 256,
                "alpha": 256.0,
                "dropout": 0.0,
            },
        )
    ]
