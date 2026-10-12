"""Memory-bounded video writing for causal Wan latent sequences."""

from __future__ import annotations

import os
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
) -> int:
    """Cached-decode ``latents`` chunk by chunk and atomically write an MP4.

    Pixel chunks are converted to uint8 before the device-to-host copy, so GPU
    and host memory scale with ``latent_chunk_size`` rather than video length.
    Returns the exact number of written pixel frames.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp{path.suffix}")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing temporary video: {temporary}")
    expected_frames = vae.decoded_frame_count(int(latents.shape[1]))
    frames_written = 0
    writer = imageio.get_writer(
        temporary,
        fps=int(fps),
        codec=codec,
        quality=int(quality),
        macro_block_size=None,
    )
    try:
        for pixels in vae.iter_decode_to_pixel_chunks(
            latents, latent_chunk_size=latent_chunk_size
        ):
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
            for frame in frames:
                writer.append_data(frame)
            frames_written += int(frames.shape[0])
            del frames, pixels
    except BaseException:
        writer.close()
        temporary.unlink(missing_ok=True)
        raise
    else:
        writer.close()

    if frames_written != expected_frames:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"wrote {frames_written} pixel frames, expected {expected_frames}"
        )
    os.replace(temporary, path)
    return frames_written


__all__ = ["write_latents_mp4_atomic"]
