import torch

from pipeline.memory_self_gradient_forcing import MemorySelfGradientForcingTrainingPipeline
from wan.modules.causal_model import CausalWanAttentionBlock, CausalWanSelfAttention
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
    assert visible["frame_indices"].tolist() == [0, 1, 2, 9, 10, 11, 12, 13, 14]
    assert visible["k"].shape[1] == 9 * frame_seqlen

    # Cache construction must be functional and retain an autograd route to
    # re-encoded recent context (the essence of SGF Pass2).
    visible["k"].sum().backward()
    assert sources[-1][0].grad is not None
    assert sources[-1][0].grad.abs().sum() > 0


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


def test_replacement_clean_cache_cannot_be_overwritten_by_noisy_targets():
    module = _attention().to(torch.bfloat16)
    hist = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    freqs = torch.ones(64, 4, dtype=torch.complex128)
    anchor = module.forward_memory_mixed(
        video_x=torch.randn(1, 2, 16, dtype=torch.bfloat16),
        memory_hist_x=hist, memory_live_x=None,
        grid_sizes=torch.tensor([[1, 1, 2]]), freqs=freqs,
        current_start=0, update_cache=True,
    )
    read, write = anchor[-2:]
    old_read = read["k"].clone()
    old_write = write["k"].clone()
    result = module.forward_memory_mixed(
        video_x=torch.randn(1, 4, 16, dtype=torch.bfloat16),
        memory_hist_x=hist, memory_live_x=torch.randn_like(hist),
        grid_sizes=torch.tensor([[2, 1, 2]]), freqs=freqs,
        read_cache=read, write_cache=write,
        current_start=2, update_cache=False,  # frame1 * two spatial tokens
    )
    assert result[-2] is read and result[-1] is write
    assert torch.equal(read["k"], old_read)
    assert torch.equal(write["k"], old_write)
    assert read["frame_indices"].tolist() == [0]
