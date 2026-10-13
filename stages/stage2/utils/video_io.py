"""Memory-bounded video writing for causal Wan latent sequences."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

import imageio.v2 as imageio
import torch

from utils.wan_wrapper import WanVAEWrapper


def write_latents_mp4_atomic(
    path: str | Path,
    latents: torch.Tensor,
    vae: WanVAEWrapper,
    *,
    fps: int = 16,
    codec: str = "libx264",
    quality: int = 7,
    latent_chunk_size: int = 6,
    timings: dict[str, float] | None = None,
) -> int:
    """Cached-decode ``latents`` chunk by chunk and atomically write an MP4.

    Pixel chunks are converted to uint8 before the device-to-host copy, so GPU
    and host memory scale with ``latent_chunk_size`` rather than video length.
    Returns the exact number of written pixel frames. If ``timings`` is given,
    accumulate synchronized wall times for decode, pixel conversion/transfer,
    and video writing (including encoder finalization). Timing adds CUDA
    synchronization at phase boundaries; it is disabled by default.
    """
    @contextmanager
    def measure(key: str, *, synchronize: bool = False):
        if timings is None:
            yield
            return
        if synchronize and latents.is_cuda:
            torch.cuda.synchronize(latents.device)
        started = time.perf_counter()
        try:
            yield
        finally:
            if synchronize and latents.is_cuda:
                torch.cuda.synchronize(latents.device)
            timings[key] = timings.get(key, 0.0) + time.perf_counter() - started

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp{path.suffix}")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing temporary video: {temporary}")
    expected_frames = vae.decoded_frame_count(int(latents.shape[1]))
    frames_written = 0
    with measure("video_write_seconds"):
        writer = imageio.get_writer(
            temporary,
            fps=int(fps),
            codec=codec,
            quality=int(quality),
            macro_block_size=None,
        )
    chunks = None
    try:
        try:
            chunks = iter(vae.iter_decode_to_pixel_chunks(
                latents, latent_chunk_size=latent_chunk_size
            ))
            while True:
                try:
                    with measure("vae_decode_seconds", synchronize=True):
                        pixels = next(chunks)
                except StopIteration:
                    break
                with measure("pixel_transfer_seconds", synchronize=True):
                    frames = (
                        pixels[0]
                        .permute(0, 2, 3, 1)
                        .add(1)
                        .mul(127.5)
                        .round()
                        .clamp(0, 255)
                        .to(torch.uint8)
                        .cpu()
                        .numpy()
                    )
                with measure("video_write_seconds"):
                    for frame in frames:
                        writer.append_data(frame)
                frames_written += int(frames.shape[0])
                del frames, pixels
        finally:
            try:
                close_chunks = getattr(chunks, "close", None)
                if close_chunks is not None:
                    close_chunks()
            finally:
                with measure("video_write_seconds"):
                    writer.close()

        if frames_written != expected_frames:
            raise RuntimeError(
                f"wrote {frames_written} pixel frames, expected {expected_frames}"
            )
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return frames_written


__all__ = ["write_latents_mp4_atomic"]
