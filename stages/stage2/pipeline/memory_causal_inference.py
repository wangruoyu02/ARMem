"""Inference matching the v2 clean-first-chunk bootstrap contract."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
from utils.long_lora import inject_long_lora


class MemoryCausalInferencePipeline(torch.nn.Module):
    def __init__(self, args, device: torch.device):
        super().__init__()
        if not bool(getattr(args, "clean_first_block_memory_bootstrap", False)):
            raise ValueError(
                "readout_v011_critic_v2 inference requires "
                "clean_first_block_memory_bootstrap=true"
            )
        model_kwargs = dict(getattr(args, "model_kwargs", {}) or {})
        model_kwargs["model_path"] = str(args.generator_model_path)
        model_kwargs["memory_config"] = {
            "num_tokens": int(args.num_memory_tokens),
            "memory_dim": int(args.memory_dim),
            "lora_rank": int(args.memory_lora_rank),
            "lora_alpha": float(args.memory_lora_alpha),
            "lora_dropout": float(args.memory_lora_dropout),
        }
        self.generator = WanDiffusionWrapper(**model_kwargs, is_causal=True)
        long_lora = getattr(args, "long_lora", None)
        self.long_lora_stats = None
        if bool(getattr(long_lora, "enabled", False)):
            self.long_lora_stats = inject_long_lora(
                self.generator.model,
                block_class_names=("CausalWanAttentionBlock",),
                rank=int(long_lora.rank),
                alpha=float(long_lora.alpha),
                dropout=float(getattr(long_lora, "dropout", 0.0)),
            )
        self.text_encoder = WanTextEncoder(model_root=str(args.shared_model_path))
        self.vae = WanVAEWrapper(model_root=str(args.shared_model_path))
        self.scheduler = self.generator.get_scheduler()
        self.steps = torch.as_tensor(args.denoising_step_list, dtype=torch.float32)
        if bool(args.warp_denoising_step):
            schedule = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0.0])))
            self.steps = schedule[1000 - self.steps.long()]
        if self.steps.numel() and float(self.steps[-1].item()) == 0.0:
            self.steps = self.steps[:-1]
        if not self.steps.numel():
            raise ValueError("denoising_step_list must contain a non-zero step")
        self.block_size = int(args.num_frame_per_block)
        self.context_noise = int(args.context_noise)
        self.num_layers = 30
        self.rope_horizon = int(
            getattr(args, "relative_rope_horizon_frames", args.num_training_frames)
        )
        self.device_hint = device

    def _configure_video_rope(self, frames: int) -> None:
        """Keep long inference inside the temporal range used by training.

        The 21-frame training path uses the original absolute Wan positions.
        Once generation exceeds that horizon, the fixed sink keeps positions
        0..sink-1 and the rolling recent/current window is top-aligned to the
        end of the trained range, exactly as the upstream streaming inference
        path does.  Memory slots continue to use identity RoPE.
        """
        use_relative = frames > self.rope_horizon
        model = self.generator.model
        model.inference_metadata_on_cpu = True
        for block in model.blocks:
            attention = block.self_attn
            attention.inference_metadata_on_cpu = True
            attention.kv_rope_relative = use_relative
            attention.kv_cache_train_frames = self.rope_horizon
            attention.kv_cache_max_frames = self.rope_horizon
            attention.kv_cache_sink = int(model.sink_size)
            attention.kv_cache_position_mode = "top_aligned"

    def _timestep(self, value, batch: int, frames: int, device):
        return torch.full((batch, frames), float(value), device=device)

    def _renoise_memory(self, x0, timestep):
        steps = self.scheduler.timesteps.to(x0.device)
        sigmas = self.scheduler.sigmas.to(x0.device)
        ids = torch.argmin((steps.unsqueeze(0) - timestep[:, :1]).abs(), dim=1)
        sigma = sigmas[ids].view(-1, 1, 1).float()
        return ((1 - sigma) * x0.float() + sigma * torch.randn_like(x0).float()).to(x0.dtype)

    def _context_video(self, x0, timestep):
        if self.context_noise == 0:
            return x0
        return self.scheduler.add_noise(
            x0.flatten(0, 1),
            torch.randn_like(x0).flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, x0.shape[:2])

    def _bootstrap_memory_from_first_chunk(
        self,
        clean_chunk: torch.Tensor,
        conditional: Dict[str, torch.Tensor],
        *,
        memory_hist: torch.Tensor,
        read_cache,
        write_cache,
        start_frame: int,
        crossattn_cache=None,
    ) -> torch.Tensor:
        """Denoise memory from a fixed clean first chunk.

        The video remains at t=0.  Only M_live follows the four-step solver.
        The incoming caches are empty for T2V and contain only clean frame0 for
        I2V, so this writer sees the complete first logical block exactly once.
        """
        batch, frames = clean_chunk.shape[:2]
        video_t = self._timestep(0, batch, frames, clean_chunk.device)
        memory_live = torch.randn_like(memory_hist)
        memory_x0 = None
        for step_index, step in enumerate(self.steps):
            memory_t = self._timestep(step, batch, 1, clean_chunk.device)
            result = self.generator.memory_chunk(
                noisy_image_or_video=clean_chunk,
                conditional_dict=conditional,
                timestep=video_t,
                memory_hist=memory_hist,
                memory_live=memory_live,
                memory_timestep=memory_t,
                read_cache=read_cache,
                write_cache=write_cache,
                current_start=start_frame,
                update_cache=False,
                crossattn_cache=crossattn_cache,
            )
            memory_x0 = result["memory_x0"]
            if memory_x0 is None:
                raise RuntimeError("clean-first-chunk bootstrap returned no memory_x0")
            if step_index + 1 < len(self.steps):
                next_t = self._timestep(
                    self.steps[step_index + 1], batch, 1, clean_chunk.device
                )
                memory_live = self._renoise_memory(memory_x0, next_t)
        if memory_x0 is None:
            raise RuntimeError("empty memory bootstrap denoising schedule")
        return memory_x0

    @torch.no_grad()
    def encode_prompts(self, text_prompts: List[str]) -> Dict[str, torch.Tensor]:
        """Encode text once so a checkpoint watcher can reuse the context."""
        return self.text_encoder(text_prompts=text_prompts)

    @torch.no_grad()
    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: Optional[List[str]] = None,
        *,
        conditional_dict: Optional[Dict[str, torch.Tensor]] = None,
        initial_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        decode_output: bool = True,
    ):
        batch, frames = noise.shape[:2]
        if frames % self.block_size:
            raise ValueError(
                f"num latent frames ({frames}) must be divisible by chunk size {self.block_size}"
            )
        # I2V uses one clean VAE latent as frame 0.  It is written to the
        # read/write K/V caches before the generated blocks, but does not write
        # recurrent memory itself.  This mirrors the structural I2V anchor in
        # ``memory_short_sgf`` and keeps the serialized-memory rollout intact.
        if initial_latent is not None:
            expected = (batch, 1, *noise.shape[2:])
            if tuple(initial_latent.shape) != expected:
                raise ValueError(
                    "initial_latent must be one clean Wan latent frame with "
                    f"shape {expected}, got {tuple(initial_latent.shape)}"
                )
            initial_latent = initial_latent.to(device=noise.device, dtype=noise.dtype)
        anchor_frames = 1 if initial_latent is not None else 0
        self._configure_video_rope(frames + anchor_frames)
        if (text_prompts is None) == (conditional_dict is None):
            raise ValueError(
                "pass exactly one of text_prompts or precomputed conditional_dict"
            )
        conditional = (
            conditional_dict
            if conditional_dict is not None
            else self.encode_prompts(text_prompts or [])
        )
        memory = self.generator.initial_memory(batch, noise.device, noise.dtype)
        read_cache = [None for _ in range(self.num_layers)]
        write_cache = [None for _ in range(self.num_layers)]
        # Text is fixed throughout this video. A fresh cache per inference call
        # prevents one prompt's projected keys/values leaking into the next.
        crossattn_cache = [{"is_init": False} for _ in range(self.num_layers)]
        blocks = [] if initial_latent is None else [initial_latent]

        if initial_latent is not None:
            anchor_t = self._timestep(0, batch, 1, noise.device)
            anchor = self.generator.memory_chunk(
                noisy_image_or_video=initial_latent,
                conditional_dict=conditional,
                timestep=anchor_t,
                memory_hist=memory,
                memory_live=None,
                read_cache=read_cache,
                write_cache=write_cache,
                current_start=0,
                update_cache=True,
                crossattn_cache=crossattn_cache,
            )
            read_cache, write_cache = anchor["read_cache"], anchor["write_cache"]

        for block_index, start in enumerate(range(0, frames, self.block_size)):
            current_start = start + anchor_frames
            current = noise[:, start:start + self.block_size]
            memory_live = torch.randn_like(memory)
            memory_in = memory
            video_x0 = memory_x0 = None
            for step_index, step in enumerate(self.steps):
                timestep = self._timestep(step, batch, self.block_size, noise.device)
                result = self.generator.memory_chunk(
                    noisy_image_or_video=current,
                    conditional_dict=conditional,
                    timestep=timestep,
                    memory_hist=memory_in,
                    memory_live=memory_live,
                    read_cache=read_cache,
                    write_cache=write_cache,
                    current_start=current_start,
                    update_cache=False,
                    crossattn_cache=crossattn_cache,
                )
                video_x0, memory_x0 = result["pred_x0"], result["memory_x0"]
                if step_index + 1 < len(self.steps):
                    next_t = self._timestep(
                        self.steps[step_index + 1], batch, self.block_size, noise.device
                    )
                    current = self.scheduler.add_noise(
                        video_x0.flatten(0, 1),
                        torch.randn_like(video_x0).flatten(0, 1),
                        next_t.flatten(0, 1),
                    ).unflatten(0, video_x0.shape[:2])
                    memory_live = self._renoise_memory(memory_x0, next_t)
            if video_x0 is None or memory_x0 is None:
                raise RuntimeError("empty denoising schedule")

            if block_index == 0:
                # The joint first-chunk write saw noisy video and is discarded.
                # Commit a dedicated write from its completed x0 before chunk 1
                # is generated.  This happens before caching the clean chunk so
                # the writer cannot see the same frames twice.
                memory = self._bootstrap_memory_from_first_chunk(
                    video_x0,
                    conditional,
                    memory_hist=memory_in,
                    read_cache=read_cache,
                    write_cache=write_cache,
                    start_frame=current_start,
                    crossattn_cache=crossattn_cache,
                )

            # With clean context, the final cache update has no consumer and
            # consumes no randomness. Earlier updates retain the exact policy.
            if start + self.block_size < frames or self.context_noise != 0:
                context_t = self._timestep(self.context_noise, batch, self.block_size, noise.device)
                cached = self.generator.memory_chunk(
                    noisy_image_or_video=self._context_video(video_x0, context_t),
                    conditional_dict=conditional,
                    timestep=context_t,
                    memory_hist=memory_in,
                    memory_live=None,
                    read_cache=read_cache,
                    write_cache=write_cache,
                    current_start=current_start,
                    update_cache=True,
                    crossattn_cache=crossattn_cache,
                )
                read_cache, write_cache = cached["read_cache"], cached["write_cache"]
            # Chunk 0 committed through the clean bootstrap above.  Every later
            # chunk commits its ordinary recurrent writer output.
            if block_index > 0:
                memory = memory_x0
            blocks.append(video_x0)

        latents = torch.cat(blocks, dim=1)
        if not decode_output:
            if not return_latents:
                raise ValueError("decode_output=False requires return_latents=True")
            return latents
        pixels = self.vae.decode_to_pixel(latents).add(1).div(2).clamp(0, 1)
        return (pixels, latents) if return_latents else pixels


__all__ = ["MemoryCausalInferencePipeline"]
