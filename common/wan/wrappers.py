"""Shared text encoder and normalized Wan VAE, including streaming decode."""

import os
from collections.abc import Iterator
from typing import List
import torch
from common.wan.tokenizers import HuggingfaceTokenizer
from common.wan.vae import _video_vae
from common.wan.t5 import umt5_xxl


class WanTextEncoder(torch.nn.Module):
    def __init__(self, model_root: str = "wan_models/Wan2.1-T2V-1.3B") -> None:
        super().__init__()

        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)
        self.text_encoder.load_state_dict(
            torch.load(os.path.join(model_root, "models_t5_umt5-xxl-enc-bf16.pth"),
                       map_location='cpu', weights_only=True)
        )

        self.tokenizer = HuggingfaceTokenizer(
            name=os.path.join(model_root, "google", "umt5-xxl"), seq_len=512, clean='whitespace')

    @property
    def device(self):
        # Assume we are always on GPU
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(
            text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)

        for u, v in zip(context, seq_lens):
            u[v:] = 0.0  # set padding to 0.0

        return {
            "prompt_embeds": context
        }


class WanVAEWrapper(torch.nn.Module):
    def __init__(self, model_root: str = "wan_models/Wan2.1-T2V-1.3B"):
        super().__init__()
        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

        # init model
        self.model = _video_vae(
            pretrained_path=os.path.join(model_root, "Wan2.1_VAE.pth"),
            z_dim=16,
        ).eval().requires_grad_(False)

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        # pixel: [batch_size, num_channels, num_frames, height, width]
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = [
            self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
            for u in pixel
        ]
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        # from [batch_size, num_frames, num_channels, height, width]
        # to [batch_size, num_channels, num_frames, height, width]
        zs = latent.permute(0, 2, 1, 3, 4)
        if use_cache:
            assert latent.shape[0] == 1, "Batch size must be 1 when using cache"

        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        if use_cache:
            decode_function = self.model.cached_decode
        else:
            decode_function = self.model.decode

        output = []
        for u in zs:
            output.append(decode_function(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0))
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    @staticmethod
    def decoded_frame_count(num_latent_frames: int) -> int:
        """Return Wan's exact temporal decode length for a latent sequence."""
        num_latent_frames = int(num_latent_frames)
        if num_latent_frames <= 0:
            raise ValueError("num_latent_frames must be positive")
        return 4 * num_latent_frames - 3

    def iter_decode_to_pixel_chunks(
        self,
        latent: torch.Tensor,
        *,
        latent_chunk_size: int = 6,
    ) -> Iterator[torch.Tensor]:
        """Decode one video with a persistent causal-VAE cache.

        Each yielded tensor is ``[1, pixel_frames, 3, H, W]`` in ``[-1, 1]``.
        The cache is cleared once before the sequence and once after it; clearing
        between chunks would incorrectly lose three temporal frames at every
        boundary.  Keeping only one decoded chunk live avoids materializing a
        full 30/60-second float pixel tensor on the GPU.
        """
        if latent.ndim != 5:
            raise ValueError(
                "latent must have shape [batch, latent_frames, channels, height, width]"
            )
        if latent.shape[0] != 1:
            raise ValueError("cached chunked decode currently requires batch size 1")
        latent_frames = int(latent.shape[1])
        if latent_frames <= 0:
            raise ValueError("latent sequence must contain at least one frame")
        latent_chunk_size = int(latent_chunk_size)
        if latent_chunk_size <= 0:
            raise ValueError("latent_chunk_size must be positive")

        # [B,T,C,H,W] -> [B,C,T,H,W]
        zs = latent.permute(0, 2, 1, 3, 4)
        device, dtype = latent.device, latent.dtype
        scale = [
            self.mean.to(device=device, dtype=dtype),
            1.0 / self.std.to(device=device, dtype=dtype),
        ]
        expected_total = self.decoded_frame_count(latent_frames)
        decoded_total = 0
        self.model.clear_cache()
        try:
            for start in range(0, latent_frames, latent_chunk_size):
                end = min(start + latent_chunk_size, latent_frames)
                decoded = self.model.cached_decode(zs[:, :, start:end], scale)
                decoded = decoded.float().clamp_(-1, 1)
                # [B,C,T,H,W] -> [B,T,C,H,W]
                decoded = decoded.permute(0, 2, 1, 3, 4)

                # The first latent produces one pixel frame and every later
                # latent produces four.  With a persistent cache this means
                # 4*N-3 frames for the first chunk and 4*N thereafter.
                expected_chunk = 4 * (end - start) - (3 if start == 0 else 0)
                actual_chunk = int(decoded.shape[1])
                if actual_chunk != expected_chunk:
                    raise RuntimeError(
                        "cached Wan VAE returned an unexpected temporal length: "
                        f"latent[{start}:{end}] produced {actual_chunk}, "
                        f"expected {expected_chunk}"
                    )
                decoded_total += actual_chunk
                yield decoded
                # Release the previous float pixel chunk before decoding the
                # next one; otherwise a suspended generator can briefly keep
                # both chunks resident during ``cached_decode``.
                del decoded
        finally:
            self.model.clear_cache()

        if decoded_total != expected_total:
            raise RuntimeError(
                f"cached Wan VAE produced {decoded_total} total frames; "
                f"expected {expected_total} from {latent_frames} latents"
            )
