"""Inference matching the recurrent-memory training contract."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class MemoryCausalInferencePipeline(torch.nn.Module):
    def __init__(self, args, device: torch.device):
        super().__init__()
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

    def _configure_video_rope(self, frames: int, *, has_initial_frame: bool) -> None:
        """Keep long inference inside the temporal range used by training.

        The 21-frame training path uses the original absolute Wan positions.
        Once generation exceeds that horizon, the fixed sink keeps positions
        0..sink-1 and the rolling recent/current window is top-aligned to the
        end of the trained range, exactly as the upstream streaming inference
        path does.  Memory slots continue to use identity RoPE.
        """
        # Frame0 replaces one row of the first chunk; T2V and I2V have the
        # same total horizon and absolute chunk boundaries.
        task_horizon = self.rope_horizon
        use_relative = frames > task_horizon
        model = self.generator.model
        for block in model.blocks:
            attention = block.self_attn
            attention.kv_rope_relative = use_relative
            attention.kv_cache_train_frames = task_horizon
            attention.kv_cache_max_frames = task_horizon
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
    ):
        batch, frames = noise.shape[:2]
        if frames % self.block_size:
            raise ValueError(
                f"num latent frames ({frames}) must be divisible by chunk size {self.block_size}"
            )
        if initial_latent is not None:
            expected = (batch, 1, *noise.shape[2:])
            if tuple(initial_latent.shape) != expected:
                raise ValueError(
                    f"initial_latent must have shape {expected}, got "
                    f"{tuple(initial_latent.shape)}"
                )
            initial_latent = initial_latent.to(
                device=noise.device, dtype=noise.dtype
            )
        total_frames = frames
        self._configure_video_rope(
            total_frames, has_initial_frame=initial_latent is not None
        )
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
        blocks = []

        if initial_latent is not None:
            # Cache frame0 in isolation. This is the inference counterpart of
            # the training-time structural I2V mask: no target frame exists yet
            # and memory_live=None prevents an anchor-only memory update.
            anchor_t = self._timestep(0, batch, 1, noise.device)
            cached = self.generator.memory_chunk(
                noisy_image_or_video=initial_latent,
                conditional_dict=conditional,
                timestep=anchor_t,
                memory_hist=memory,
                memory_live=None,
                read_cache=read_cache,
                write_cache=write_cache,
                current_start=0,
                update_cache=True,
            )
            read_cache, write_cache = cached["read_cache"], cached["write_cache"]
            blocks.append(initial_latent)

        for block_index, noise_start in enumerate(range(0, frames, self.block_size)):
            start = max(noise_start, 1) if initial_latent is not None else noise_start
            current = noise[:, start:noise_start + self.block_size]
            chunk_frames = current.shape[1]
            memory_live = torch.randn_like(memory)
            memory_in = memory
            video_x0 = memory_x0 = None
            for step_index, step in enumerate(self.steps):
                timestep = self._timestep(step, batch, chunk_frames, noise.device)
                result = self.generator.memory_chunk(
                    noisy_image_or_video=current,
                    conditional_dict=conditional,
                    timestep=timestep,
                    memory_hist=memory_in,
                    memory_live=memory_live,
                    read_cache=read_cache,
                    write_cache=write_cache,
                    current_start=start,
                    update_cache=False,
                )
                video_x0, memory_x0 = result["pred_x0"], result["memory_x0"]
                if step_index + 1 < len(self.steps):
                    next_t = self._timestep(
                        self.steps[step_index + 1], batch, chunk_frames, noise.device
                    )
                    current = self.scheduler.add_noise(
                        video_x0.flatten(0, 1),
                        torch.randn_like(video_x0).flatten(0, 1),
                        next_t.flatten(0, 1),
                    ).unflatten(0, video_x0.shape[:2])
                    memory_live = self._renoise_memory(memory_x0, next_t)
            if video_x0 is None or memory_x0 is None:
                raise RuntimeError("empty denoising schedule")

            context_t = self._timestep(self.context_noise, batch, chunk_frames, noise.device)
            cached = self.generator.memory_chunk(
                noisy_image_or_video=self._context_video(video_x0, context_t),
                conditional_dict=conditional,
                timestep=context_t,
                memory_hist=memory_in,
                memory_live=None,
                read_cache=read_cache,
                write_cache=write_cache,
                current_start=start,
                update_cache=True,
            )
            read_cache, write_cache = cached["read_cache"], cached["write_cache"]
            # v011 delayed-first-write contract.
            if block_index > 0:
                memory = memory_x0
            blocks.append(video_x0)

        latents = torch.cat(blocks, dim=1)
        pixels = self.vae.decode_to_pixel(latents).add(1).div(2).clamp(0, 1)
        return (pixels, latents) if return_latents else pixels


__all__ = ["MemoryCausalInferencePipeline"]
