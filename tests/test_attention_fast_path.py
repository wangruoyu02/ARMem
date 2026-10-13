"""Exercise external-kernel dispatch on CPU with numerical mock kernels."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from common.wan import attention as attention_module


def reference_attention(q, k, v, *, softmax_scale=None, causal=False,
                        window_size=(-1, -1), **kwargs):
    qf, kf, vf = [x.float().transpose(1, 2) for x in (q, k, v)]
    repeats = qf.shape[1] // kf.shape[1]
    kf, vf = [x.repeat_interleave(repeats, dim=1) for x in (kf, vf)]
    scores = qf @ kf.transpose(-1, -2)
    scores *= q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    # FlashAttention aligns unequal-length causal/window masks to the right.
    positions = torch.arange(q.shape[1])[:, None] + k.shape[1] - q.shape[1]
    keys = torch.arange(k.shape[1])[None, :]
    mask = torch.ones(q.shape[1], k.shape[1], dtype=torch.bool)
    if causal:
        mask &= keys <= positions
    if window_size[0] >= 0:
        mask &= keys >= positions - window_size[0]
    if window_size[1] >= 0:
        mask &= keys <= positions + window_size[1]
    probabilities = scores.masked_fill(~mask, float("-inf")).softmax(-1)
    return (probabilities.nan_to_num() @ vf).transpose(1, 2).to(q.dtype)


def reference_varlen(q, k, v, *, cu_seqlens_q, cu_seqlens_k, **kwargs):
    outputs = []
    for batch in range(len(cu_seqlens_q) - 1):
        qs, qe = map(int, cu_seqlens_q[batch:batch + 2])
        ks, ke = map(int, cu_seqlens_k[batch:batch + 2])
        outputs.append(reference_attention(
            q[None, qs:qe], k[None, ks:ke], v[None, ks:ke], **kwargs)[0])
    return torch.cat(outputs)


@pytest.fixture
def kernels(monkeypatch):
    # Pretend only the dispatch predicate is CUDA; all tensors and mock kernel
    # arithmetic stay on CPU, so these tests do not require FlashAttention/GPU.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    dense = Mock(side_effect=reference_attention)
    varlen = Mock(side_effect=reference_varlen)
    monkeypatch.setattr(attention_module, "FLASH_ATTN_2_AVAILABLE", True)
    monkeypatch.setattr(attention_module, "FLASH_ATTN_3_AVAILABLE", False)
    monkeypatch.setattr(attention_module, "flash_attn", SimpleNamespace(
        flash_attn_func=dense, flash_attn_varlen_func=varlen), raising=False)
    return dense, varlen


def inputs(*, dtype=torch.float32, requires_grad=False):
    rng = torch.Generator().manual_seed(42)
    return [torch.randn(shape, generator=rng, dtype=dtype,
                        requires_grad=requires_grad)
            for shape in ((2, 3, 4, 8), (2, 5, 2, 8), (2, 5, 2, 8))]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_fixed_matches_varlen_with_unequal_lengths_and_grouped_heads(kernels, dtype, causal):
    dense, varlen = kernels
    q, k, v = inputs(dtype=dtype)
    options = dict(q_scale=0.75, softmax_scale=0.2, causal=causal,
                   window_size=(3, 1), deterministic=True)
    with torch.inference_mode():
        actual = attention_module.attention(q, k, v, **options)
    # Grad-enabled calls retain the original varlen route, even if the inputs
    # themselves happen not to require gradients.
    expected = attention_module.attention(q, k, v, **options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == q.shape
    assert actual.dtype == q.dtype
    assert dense.call_count == varlen.call_count == 1


def test_fixed_preserves_parameters_and_avoids_length_tensor_construction(kernels, monkeypatch):
    dense, varlen = kernels
    q, k, v = inputs()
    v = v.to(torch.float16)
    dense.side_effect = lambda **kwargs: kwargs["q"].clone()
    monkeypatch.setattr(torch, "tensor", Mock(side_effect=AssertionError(
        "fixed-length inference should not allocate sequence length tensors")))
    with torch.inference_mode():
        output = attention_module.flash_attention(
            q, k, v, q_scale=0.5, softmax_scale=0.125, dropout_p=0.1,
            causal=True, window_size=(4, 0), deterministic=True,
            dtype=torch.bfloat16)
    call = dense.call_args.kwargs
    torch.testing.assert_close(call["q"], q.bfloat16().half() * 0.5)
    torch.testing.assert_close(call["k"], k.bfloat16().half())
    assert call["v"] is v
    assert call["q"].dtype == call["k"].dtype == call["v"].dtype == torch.float16
    assert {key: call[key] for key in (
        "softmax_scale", "dropout_p", "causal", "window_size", "deterministic")
    } == dict(softmax_scale=0.125, dropout_p=0.1, causal=True,
              window_size=(4, 0), deterministic=True)
    assert output.dtype == q.dtype
    varlen.assert_not_called()


@pytest.mark.parametrize("explicit_q,explicit_k", [(True, False), (False, True), (True, True)])
def test_explicit_lengths_keep_varlen_path(kernels, explicit_q, explicit_k):
    dense, varlen = kernels
    q, k, v = inputs(dtype=torch.bfloat16)
    q_lens = torch.tensor([3, 3], dtype=torch.int32) if explicit_q else None
    k_lens = torch.tensor([5, 4], dtype=torch.int32) if explicit_k else None
    with torch.inference_mode():
        actual = attention_module.flash_attention(q, k, v, q_lens=q_lens, k_lens=k_lens)
    expected = torch.cat([
        reference_attention(q[i:i + 1], k[i:i + 1, :length], v[i:i + 1, :length])
        for i, length in enumerate([5, 4] if explicit_k else [5, 5])])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dense.assert_not_called()
    assert varlen.call_count == 1


def test_training_retains_varlen_kernel_and_gradients(kernels):
    dense, varlen = kernels
    q, k, v = inputs(requires_grad=True)
    output = attention_module.flash_attention(q, k, v)
    output.square().mean().backward()
    assert output.requires_grad
    for tensor in (q, k, v):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad)
    dense.assert_not_called()
    assert varlen.call_count == 1


def test_no_grad_training_rollout_retains_varlen_kernel(kernels):
    dense, varlen = kernels
    q, k, v = inputs(dtype=torch.bfloat16)
    with torch.no_grad():
        output = attention_module.flash_attention(q, k, v)
    torch.testing.assert_close(output, reference_attention(q, k, v), rtol=0, atol=0)
    assert not output.requires_grad
    dense.assert_not_called()
    assert varlen.call_count == 1


@pytest.mark.parametrize("version", [None, 3])
def test_fa3_preference_and_tuple_return_remain_unchanged(kernels, monkeypatch, version):
    dense, varlen = kernels
    fa3 = Mock(side_effect=lambda **kwargs: (reference_varlen(**kwargs), None))
    monkeypatch.setattr(attention_module, "FLASH_ATTN_3_AVAILABLE", True)
    monkeypatch.setattr(attention_module, "flash_attn_interface", SimpleNamespace(
        flash_attn_varlen_func=fa3), raising=False)
    q, k, v = inputs(dtype=torch.bfloat16)
    with torch.inference_mode():
        actual = attention_module.flash_attention(q, k, v, version=version)
    torch.testing.assert_close(actual, reference_attention(q, k, v), rtol=0, atol=0)
    assert fa3.call_count == 1
    dense.assert_not_called()
    varlen.assert_not_called()


def test_explicit_fa2_overrides_fa3_preference(kernels, monkeypatch):
    dense, varlen = kernels
    monkeypatch.setattr(attention_module, "FLASH_ATTN_3_AVAILABLE", True)
    with torch.inference_mode():
        attention_module.flash_attention(*inputs(), version=2)
    assert dense.call_count == 1
    varlen.assert_not_called()


def test_unavailable_fa3_warns_and_uses_fa2_fixed_path(kernels):
    dense, varlen = kernels
    with torch.inference_mode(), pytest.warns(UserWarning, match="Flash attention 3 is not available"):
        attention_module.flash_attention(*inputs(), version=3)
    assert dense.call_count == 1
    varlen.assert_not_called()


def test_cpu_sdpa_fallback_is_unchanged(kernels, monkeypatch):
    dense, varlen = kernels
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: False))
    q, k, v = [torch.randn(1, 3, 2, 8) for _ in range(3)]
    with torch.inference_mode():
        actual = attention_module.attention(q, k, v)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.bfloat16().transpose(1, 2), k.bfloat16().transpose(1, 2),
        v.bfloat16().transpose(1, 2)).transpose(1, 2).contiguous()
    torch.testing.assert_close(actual, expected)
    dense.assert_not_called()
    varlen.assert_not_called()
