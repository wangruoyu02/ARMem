"""Inference metadata optimizations preserve the trained cache contract."""

import copy

import pytest
import torch

import common.wan.model as wan_model
import wan.modules.causal_model as causal_model
from wan.modules.causal_model import CausalWanModel, CausalWanSelfAttention


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _assert_cache_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        if isinstance(actual[key], torch.Tensor):
            torch.testing.assert_close(actual[key].cpu(), expected[key].cpu(), rtol=0, atol=0)
        else:
            assert actual[key] == expected[key]


@pytest.mark.parametrize("device", DEVICES)
def test_host_metadata_append_replacement_eviction_and_visibility(device):
    reference = CausalWanSelfAttention(dim=16, num_heads=2, local_attn_size=9, sink_size=3)
    optimized = copy.deepcopy(reference)
    optimized.inference_metadata_on_cpu = True
    caches = [None, None]
    with torch.no_grad():
        # Include both eviction and replacement of already-cached frames.
        for start in [0, 3, 6, 9, 6, 12, 15]:
            k = torch.randn(1, 6, 2, 8, device=device)
            v = torch.randn_like(k)
            for i, module in enumerate([reference, optimized]):
                caches[i] = module._cache_append(
                    caches[i], k, v, torch.arange(start, start + 3, device=device), 2, 1, 2
                )
            _assert_cache_equal(caches[1], caches[0])
            assert caches[1]["frame_indices"].device.type == "cpu"
            assert caches[1]["k"].device.type == device
            visible = optimized._cache_visible(caches[1], 3)
            assert visible is caches[1]
            _assert_cache_equal(visible, reference._cache_visible(caches[0], 3))
            # A larger current chunk requires actual cache selection.
            _assert_cache_equal(
                optimized._cache_visible(caches[1], 6),
                reference._cache_visible(caches[0], 6),
            )


@pytest.mark.parametrize("device", DEVICES)
def test_host_metadata_flag_does_not_change_training_cache_or_gradient(device):
    module = CausalWanSelfAttention(dim=16, num_heads=2, local_attn_size=9, sink_size=3)
    module.inference_metadata_on_cpu = True
    k = torch.randn(1, 6, 2, 8, device=device, requires_grad=True)
    cache = module._cache_append(
        None, k, k, torch.arange(3, device=device), 2, 1, 2
    )
    assert cache["frame_indices"].device.type == device
    visible = module._cache_visible(cache, 3)
    assert visible is not cache
    visible["k"].sum().backward()
    torch.testing.assert_close(k.grad, torch.ones_like(k), rtol=0, atol=0)


def _reference_attention(q, k, v, **kwargs):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_rollout_matches_original_geometry_path_and_reuses_text(monkeypatch, relative, device):
    monkeypatch.setattr(causal_model, "attention", _reference_attention)
    monkeypatch.setattr(wan_model, "flash_attention", _reference_attention)
    torch.manual_seed(17)
    model = CausalWanModel(
        dim=32, ffn_dim=64, freq_dim=16, text_dim=24, num_heads=4,
        num_layers=2, text_len=8, local_attn_size=9, sink_size=3,
    ).enable_recurrent_memory(num_tokens=4, memory_dim=8, lora_rank=2, lora_alpha=2.0)
    # Constructors zero the video head and LoRA outputs; exercise learned,
    # nonzero video predictions and distinct READ/WRITE projections instead.
    with torch.no_grad():
        model.head.head.weight.normal_(std=0.02)
        for name, parameter in model.named_parameters():
            if "memory_" in name and name.endswith(".b.weight"):
                parameter.normal_(std=0.02)
    model = model.to(device).eval()
    optimized = copy.deepcopy(model)
    state_keys = set(optimized.state_dict())
    optimized.inference_metadata_on_cpu = True
    for block in optimized.blocks:
        block.self_attn.inference_metadata_on_cpu = True
    assert set(optimized.state_dict()) == state_keys
    for candidate in (model, optimized):
        for block in candidate.blocks:
            block.self_attn.kv_rope_relative = relative
            block.self_attn.kv_cache_sink = 3
            block.self_attn.kv_cache_train_frames = 21

    projection_calls = []
    hook = optimized.text_embedding.register_forward_hook(
        lambda *args: projection_calls.append(1)
    )
    contexts = [torch.randn(1, 8, 24, device=device) for _ in range(2)]
    with torch.no_grad():
        for context in contexts:
            caches = [(None, None), (None, None)]
            crossattn_cache = [{"is_init": False} for _ in optimized.blocks]
            memory = model.initial_memory(1, device=device)
            # Cross the 21-frame relative-RoPE horizon and several evictions.
            for start in range(0, 27, 3):
                video = [torch.randn(16, 3, 2, 4, device=device)]
                live = torch.randn_like(memory)
                for writer in [live, None]:
                    outputs = []
                    for i, candidate in enumerate([model, optimized]):
                        outputs.append(candidate.forward_memory_chunk(
                            video, torch.full((1, 3), 250.0 if writer is not None else 0.0,
                                              device=device), context, 64,
                            memory_hist=memory, memory_live=writer,
                            read_cache=caches[i][0], write_cache=caches[i][1],
                            current_start=start, update_cache=writer is None,
                            crossattn_cache=None if i == 0 else crossattn_cache,
                        ))
                        caches[i] = outputs[i][2:]
                    for index in [0, 1]:
                        if outputs[0][index] is None:
                            assert outputs[1][index] is None
                        else:
                            torch.testing.assert_close(outputs[1][index], outputs[0][index],
                                                       rtol=0, atol=0)
                    for branch in [0, 1]:
                        for actual, expected in zip(caches[1][branch], caches[0][branch]):
                            if expected is not None:
                                _assert_cache_equal(actual, expected)
                    if writer is not None:
                        next_memory = outputs[0][1]
                memory = next_memory
    hook.remove()
    assert len(projection_calls) == len(contexts)
