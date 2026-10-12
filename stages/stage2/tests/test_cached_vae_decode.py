from __future__ import annotations

import torch
import torch.nn as nn

from utils.wan_wrapper import WanVAEWrapper


class _TracingCachedDecoder:
    def __init__(self, *, reset_each_call: bool = False):
        self.reset_each_call = reset_each_call
        self.clear_calls = 0
        self.chunk_sizes: list[int] = []
        self._seen_latents = 0

    def clear_cache(self):
        self.clear_calls += 1
        self._seen_latents = 0

    def cached_decode(self, z, _scale):
        latent_frames = int(z.shape[2])
        self.chunk_sizes.append(latent_frames)
        first = self._seen_latents == 0
        pixel_frames = 4 * latent_frames - (3 if first else 0)
        if self.reset_each_call:
            pixel_frames = 4 * latent_frames - 3
        self._seen_latents += latent_frames
        return torch.zeros(
            z.shape[0], 3, pixel_frames, 2, 2, device=z.device, dtype=z.dtype
        )


def _wrapper(model) -> WanVAEWrapper:
    wrapper = object.__new__(WanVAEWrapper)
    nn.Module.__init__(wrapper)
    wrapper.mean = torch.zeros(16)
    wrapper.std = torch.ones(16)
    wrapper.model = model
    return wrapper


def test_cached_chunked_decode_preserves_exact_wan_frame_count():
    model = _TracingCachedDecoder()
    vae = _wrapper(model)
    latents = torch.zeros(1, 21, 16, 1, 1)

    chunks = list(vae.iter_decode_to_pixel_chunks(latents, latent_chunk_size=6))

    assert model.chunk_sizes == [6, 6, 6, 3]
    assert [int(chunk.shape[1]) for chunk in chunks] == [21, 24, 24, 12]
    assert sum(int(chunk.shape[1]) for chunk in chunks) == 81
    assert vae.decoded_frame_count(21) == 81
    # Exactly once before and once after the complete video, never per chunk.
    assert model.clear_calls == 2


@torch.no_grad()
def test_cached_chunked_decode_matches_5_30_60_second_lengths():
    for latent_frames, expected_pixels in ((21, 81), (120, 477), (240, 957)):
        model = _TracingCachedDecoder()
        vae = _wrapper(model)
        latents = torch.zeros(1, latent_frames, 16, 1, 1)
        actual = sum(
            int(chunk.shape[1])
            for chunk in vae.iter_decode_to_pixel_chunks(
                latents, latent_chunk_size=6
            )
        )
        assert actual == expected_pixels
        assert model.clear_calls == 2


def test_cached_chunked_decode_rejects_a_cache_reset_at_chunk_boundary():
    model = _TracingCachedDecoder(reset_each_call=True)
    vae = _wrapper(model)
    latents = torch.zeros(1, 12, 16, 1, 1)

    iterator = vae.iter_decode_to_pixel_chunks(latents, latent_chunk_size=6)
    first = next(iterator)
    assert first.shape[1] == 21
    try:
        next(iterator)
    except RuntimeError as error:
        assert "unexpected temporal length" in str(error)
    else:
        raise AssertionError("a reset cache must fail the temporal-length contract")
    assert model.clear_calls == 2


def test_cached_chunked_decode_clears_cache_when_consumer_stops_early():
    model = _TracingCachedDecoder()
    vae = _wrapper(model)
    iterator = vae.iter_decode_to_pixel_chunks(
        torch.zeros(1, 21, 16, 1, 1), latent_chunk_size=6
    )
    next(iterator)
    iterator.close()
    assert model.clear_calls == 2

