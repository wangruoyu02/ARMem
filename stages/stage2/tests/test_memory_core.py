import pytest
import torch

from pipeline.memory_self_gradient_forcing import MemorySelfGradientForcingTrainingPipeline
import wan.modules.causal_model as causal_model
from wan.modules.causal_model import (
    CausalWanAttentionBlock,
    CausalWanSelfAttention,
    _checkpoint_with_flattened_inputs,
)
from wan.modules.memory import MemoryConfig, WanMemoryInterface


def _attention(local=9, sink=3):
    module = CausalWanSelfAttention(
        dim=16,
        num_heads=2,
        local_attn_size=local,
        sink_size=sink,
    )
    module.enable_memory_adapters(
        MemoryConfig(num_tokens=4, dim=8, lora_rank=2, lora_alpha=2.0)
    )
    return module


def _functional_cache(*, batch=1, frames=3, frame_seqlen=2, height=1, width=2):
    shape = (batch, frames * frame_seqlen, 2, 8)
    return {
        "k": torch.randn(shape),
        "v": torch.randn(shape),
        "frame_indices": torch.arange(frames, dtype=torch.long),
        "frame_seqlen": frame_seqlen,
        "height": height,
        "width": width,
    }


def test_checkpoint_exposes_nested_cache_tensors_as_positional_inputs(monkeypatch):
    x = torch.ones(2, requires_grad=True)
    cache_k = torch.full((2,), 2.0, requires_grad=True)
    seen = {}

    def fake_checkpoint(function, *args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return function(*args)

    monkeypatch.setattr(causal_model, "activation_checkpoint", fake_checkpoint)

    def operation(value, *, cache, enabled):
        assert enabled is True
        return value + cache["k"]

    result = _checkpoint_with_flattened_inputs(
        operation,
        x,
        {"cache": {"k": cache_k, "metadata": 3}, "enabled": True},
    )
    assert torch.equal(result, torch.full((2,), 3.0))
    assert any(item is cache_k for item in seen["args"])
    assert seen["kwargs"] == {"use_reentrant": False}


def test_memory_interface_shapes():
    memory = WanMemoryInterface(
        16, MemoryConfig(num_tokens=4, dim=8, lora_rank=2, lora_alpha=2.0)
    )
    state = memory.initial(2, dtype=torch.float32)
    hidden = memory.embed(state)
    flow = memory.velocity(hidden, torch.randn(2, 16))
    assert state.shape == (2, 4, 8)
    assert hidden.shape == (2, 4, 16)
    assert flow.shape == state.shape


def test_functional_cache_sink_recent_geometry_and_gradient():
    module = _attention(local=9, sink=3)
    cache = None
    sources = []
    frame_seqlen = 2
    # Five three-frame chunks force eviction. The next block must see fixed
    # sink3 + recent6 because local=9 includes its own current3.
    for start in range(0, 15, 3):
        k = torch.randn(1, 3 * frame_seqlen, 2, 8, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        sources.append((k, v))
        cache = module._cache_append(
            cache,
            k,
            v,
            torch.arange(start, start + 3),
            frame_seqlen,
            1,
            frame_seqlen,
        )

    visible = module._cache_visible(cache, current_num_frames=3)
    # The stored functional cache is already the exact next-query state; it no
    # longer carries an extra, permanently invisible three-frame block.
    assert cache["frame_indices"].tolist() == [0, 1, 2, 9, 10, 11, 12, 13, 14]
    assert visible["frame_indices"].tolist() == [0, 1, 2, 9, 10, 11, 12, 13, 14]
    assert visible["k"].shape[1] == 9 * frame_seqlen

    # Cache construction must be functional and retain an autograd route to
    # re-encoded recent context (the essence of SGF Pass2).
    visible["k"].sum().backward()
    assert sources[-1][0].grad is not None
    assert sources[-1][0].grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("branch", "mutate", "message"),
    [
        ("read_cache", lambda cache: cache.update(k=torch.randn(2, 6, 2, 8),
                                                   v=torch.randn(2, 6, 2, 8)),
         "read_cache batch mismatch"),
        ("write_cache", lambda cache: cache.update(frame_seqlen=3, height=1, width=3),
         "write_cache frame_seqlen mismatch"),
        ("read_cache", lambda cache: cache.update(height=2, width=1),
         "read_cache spatial geometry mismatch"),
        ("write_cache", lambda cache: cache.update(k=torch.randn(1, 5, 2, 8),
                                                    v=torch.randn(1, 5, 2, 8)),
         "write_cache token geometry mismatch"),
    ],
)
def test_restored_cache_geometry_fails_before_attention(branch, mutate, message):
    module = _attention(local=9, sink=3)
    cache = _functional_cache()
    mutate(cache)
    kwargs = {"read_cache": None, "write_cache": None}
    kwargs[branch] = cache

    # ``freqs`` is intentionally unusable.  Receiving the geometry-specific
    # exception proves validation happens before cache concat/RoPE/attention.
    with pytest.raises(ValueError, match=message):
        module.forward_memory_mixed(
            video_x=torch.randn(1, 6, 16),
            memory_hist_x=torch.randn(1, 4, 16),
            memory_live_x=torch.randn(1, 4, 16),
            grid_sizes=torch.tensor([[3, 1, 2]], dtype=torch.long),
            freqs=None,
            **kwargs,
        )


def test_restored_cache_validates_kv_and_frame_metadata_structure():
    module = _attention(local=9, sink=3)
    cache = _functional_cache()
    cache["v"] = cache["v"][:, :-1]
    with pytest.raises(ValueError, match="read_cache k/v shape mismatch"):
        module._validate_functional_cache_geometry(
            cache,
            name="read_cache",
            batch_size=1,
            frame_seqlen=2,
            height=1,
            width=2,
        )

    cache = _functional_cache()
    del cache["width"]
    with pytest.raises(ValueError, match="read_cache is missing required fields: width"):
        module._validate_functional_cache_geometry(
            cache,
            name="read_cache",
            batch_size=1,
            frame_seqlen=2,
            height=1,
            width=2,
        )


def test_read_write_lora_do_not_replace_base_projection_keys():
    module = CausalWanSelfAttention(dim=16, num_heads=2)
    original = set(module.state_dict())
    module.enable_memory_adapters(
        MemoryConfig(num_tokens=4, dim=8, lora_rank=2, lora_alpha=2.0)
    )
    augmented = set(module.state_dict())
    assert original <= augmented
    assert "q.weight" in augmented and "o.weight" in augmented
    assert any("memory_read_lora" in name for name in augmented)
    assert any("memory_write_lora" in name for name in augmented)


def test_mixed_adaln_helpers_accept_chunked_modulation():
    """Regression test for the tuple returned by ``Tensor.chunk(6)``."""
    batch, groups, tokens_per_group, width = 2, 3, 4, 16
    x = torch.randn(batch, groups * tokens_per_group, width)
    y = torch.randn_like(x)
    modulation = torch.randn(batch, groups, 6, width).chunk(6, dim=2)

    modulated = CausalWanAttentionBlock._modulated(
        x, modulation, torch.nn.Identity(), 0, 1
    )
    residual = CausalWanAttentionBlock._gated_residual(
        x, y, modulation, 2
    )

    assert modulated.shape == x.shape
    assert residual.shape == x.shape


def test_zero_context_noise_is_exactly_clean():
    class SchedulerThatMustNotRun:
        def add_noise(self, *args, **kwargs):
            raise AssertionError("zero context noise must bypass the finite sigma grid")

    pipeline = MemorySelfGradientForcingTrainingPipeline.__new__(
        MemorySelfGradientForcingTrainingPipeline
    )
    pipeline.scheduler = SchedulerThatMustNotRun()
    clean = torch.randn(1, 3, 16, 2, 2)
    timestep = torch.zeros(1, 3, dtype=torch.long)

    result = pipeline._renoise(clean, timestep)

    assert result is clean
