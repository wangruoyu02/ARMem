"""Memory-aware Self Gradient Forcing for chunk-wise causal Wan.

The implementation intentionally keeps Wan's native three-latent-frame causal
topology.  Abstract memory is an additional recurrent state and is never mixed
into the VAE latent tensor.  Each generated chunk is evaluated twice:

* pass 1 builds a detached on-policy trajectory and records the noisy state at
  one shared exit timestep;
* pass 2 replays those recorded states with gradients.  Pass-1 video values are
  detached, but are encoded again, so attention K/V and writer parameters still
  receive the Self-Gradient-Forcing signal.  Recurrent memory remains connected
  across pass-2 chunks (optionally truncated).

The first chunk's provisional write is discarded, matching the v011 LTX
experiment.  Consequently, chunk 1 (zero based) performs the first effective
memory commit and chunk 2 is the first chunk that can read written memory.

For I2V, ``initial_latent`` is a single clean latent frame.  It is encoded into
the READ/WRITE caches in its own t=0 forward before any noisy target chunk is
evaluated. Frame0 replaces the first noise row: the layout is
``[clean frame0 + two targets] + 3 + 3 + ...``, with 21 total latent frames.
Frame0 can never read targets because its clean K/V is computed first and is
never overwritten by target denoising. The cache-only call does not write memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from common.utils.scheduler import SchedulerInterface


@dataclass
class ReplayRecord:
    block_index: int
    start_frame: int
    noisy_video: torch.Tensor
    noisy_memory: torch.Tensor
    timestep: torch.Tensor
    context_video: torch.Tensor
    context_timestep: torch.Tensor
    memory_hist: torch.Tensor
    updates_memory: bool


class MemorySelfGradientForcingTrainingPipeline:
    """Serial SGF replay with a recurrent abstract-memory state."""

    def __init__(
        self,
        denoising_step_list: Sequence[int | float | torch.Tensor],
        scheduler: SchedulerInterface,
        generator,
        *,
        num_frame_per_block: int = 3,
        num_max_frames: int = 21,
        context_noise: int = 0,
        same_step_across_blocks: bool = True,
        last_step_only: bool = False,
        per_rank_exit_step: bool = False,
        sgf_replay_mode: str = "full",
        sgf_truncate_blocks: int = 0,
        self_gradient_forcing_match_context: bool = True,
        self_gradient_forcing_cache_mode: str = "exit",
        num_transformer_blocks: int = 30,
        **_: object,
    ) -> None:
        if num_frame_per_block <= 0:
            raise ValueError("num_frame_per_block must be positive")
        if num_max_frames % num_frame_per_block:
            raise ValueError(
                "num_max_frames must be divisible by num_frame_per_block for T2V; "
                f"got {num_max_frames} and {num_frame_per_block}"
            )
        if sgf_replay_mode not in {"full", "detached"}:
            raise ValueError("sgf_replay_mode must be 'full' or 'detached'")
        if self_gradient_forcing_cache_mode not in {"exit", "final_clean"}:
            raise ValueError(
                "self_gradient_forcing_cache_mode must be 'exit' or 'final_clean'"
            )

        steps = list(denoising_step_list)
        if steps and float(torch.as_tensor(steps[-1]).item()) == 0.0:
            steps = steps[:-1]
        if not steps:
            raise ValueError("denoising_step_list must contain at least one non-zero step")

        self.denoising_step_list = steps
        self.scheduler = scheduler
        self.generator = generator
        self.num_frame_per_block = int(num_frame_per_block)
        self.num_max_frames = int(num_max_frames)
        self.context_noise = int(context_noise)
        self.same_step_across_blocks = bool(same_step_across_blocks)
        self.last_step_only = bool(last_step_only)
        self.per_rank_exit_step = bool(per_rank_exit_step)
        self.sgf_replay_mode = sgf_replay_mode
        self.sgf_truncate_blocks = int(sgf_truncate_blocks)
        self.match_context = bool(self_gradient_forcing_match_context)
        self.cache_mode = self_gradient_forcing_cache_mode
        self.num_transformer_blocks = int(num_transformer_blocks)
        self.last_memory_metrics: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _distributed() -> bool:
        return dist.is_available() and dist.is_initialized()

    def _sample_exit_indices(self, num_blocks: int, device: torch.device) -> List[int]:
        num_steps = len(self.denoising_step_list)
        if self.last_step_only:
            indices = torch.full((num_blocks,), num_steps - 1, device=device, dtype=torch.long)
        elif self.same_step_across_blocks:
            indices = torch.randint(0, num_steps, (1,), device=device).expand(num_blocks).clone()
        else:
            indices = torch.randint(0, num_steps, (num_blocks,), device=device)

        # v011 uses one globally shared exit schedule.  ``per_rank_exit_step`` is
        # accepted only for compatibility with the upstream SGF config.
        if self._distributed() and not self.per_rank_exit_step:
            dist.broadcast(indices, src=0)
        return [int(v) for v in indices.tolist()]

    @staticmethod
    def _timestep(
        value: int | float | torch.Tensor,
        batch: int,
        frames: int,
        device: torch.device,
    ) -> torch.Tensor:
        scalar = float(torch.as_tensor(value).item())
        dtype = torch.float32 if not scalar.is_integer() else torch.int64
        return torch.full((batch, frames), scalar, device=device, dtype=dtype)

    def _renoise(self, x0: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        # FlowMatchScheduler's finite training grid has no exact sigma=0 entry
        # (its last retained sigma is still non-zero).  In this experiment
        # context_noise=0 means a genuinely clean cached latent, matching
        # inference, rather than silently injecting residual scheduler noise.
        if bool(torch.all(timestep == 0).item()):
            return x0
        return self.scheduler.add_noise(
            x0.flatten(0, 1),
            torch.randn_like(x0).flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, x0.shape[:2])

    def _renoise_memory(self, x0: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        # FlowMatchScheduler.add_noise hard-codes a four-dimensional sigma view,
        # while abstract memory is [B, slots, D].  Apply the same interpolation
        # explicitly instead of relying on accidental broadcasting.
        scheduler_steps = self.scheduler.timesteps.to(x0.device)
        scheduler_sigmas = self.scheduler.sigmas.to(x0.device)
        ids = torch.argmin(
            (scheduler_steps.unsqueeze(0) - timestep[:, :1]).abs(), dim=1
        )
        sigma = scheduler_sigmas[ids].view(-1, 1, 1).to(torch.float32)
        noise = torch.randn_like(x0)
        return ((1.0 - sigma) * x0.float() + sigma * noise.float()).to(x0.dtype)

    def _memory_forward(
        self,
        video: torch.Tensor,
        timestep: torch.Tensor,
        conditional_dict: Dict[str, torch.Tensor],
        *,
        memory_hist: torch.Tensor,
        memory_live: Optional[torch.Tensor],
        read_cache,
        write_cache,
        start_frame: int,
        update_cache: bool,
    ) -> Dict[str, object]:
        return self.generator(
            memory_chunk_forward=True,
            noisy_image_or_video=video,
            conditional_dict=conditional_dict,
            timestep=timestep,
            memory_hist=memory_hist,
            memory_live=memory_live,
            read_cache=read_cache,
            write_cache=write_cache,
            current_start=start_frame,
            update_cache=update_cache,
        )

    def _new_cache(self):
        # A cache entry is created functionally by each Transformer layer on its
        # first use.  Keeping construction parameter-free avoids bypassing FSDP.
        return [None for _ in range(self.num_transformer_blocks)]

    def _initial_memory(self, batch: int, device: torch.device, dtype: torch.dtype):
        return self.generator(
            initialize_memory=True,
            batch_size=batch,
        ).to(device=device, dtype=dtype)

    def inference_with_trajectory(
        self,
        noise: torch.Tensor,
        clean_image_or_video: Optional[torch.Tensor] = None,
        initial_latent: Optional[torch.Tensor] = None,
        return_sim_step: bool = False,
        with_grad: bool = True,
        **conditional_dict: torch.Tensor,
    ):
        if clean_image_or_video is not None:
            raise NotImplementedError("backward-simulated clean inputs are not used by this experiment")
        return self._rollout(
            noise=noise,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent,
            with_grad=with_grad,
            return_sim_step=return_sim_step,
        )

    def readout_loss(
        self,
        *,
        noise: torch.Tensor,
        conditional_dict: Dict[str, torch.Tensor],
        empty_conditional_dict: Dict[str, torch.Tensor],
        targets: Sequence[torch.Tensor],
        sigma: torch.Tensor,
        initial_latent: Optional[torch.Tensor] = None,
        loss_target: str = "velocity",
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run one independent v011 auxiliary update on a shared rollout.

        Targets must already be Wan-VAE crop latents in ``[B,F,C,H,W]`` with
        ``C=16``.  They never enter writer/current attention; each target is a
        separate READ query that sees only clean memory and itself.
        """
        if not targets:
            raise ValueError("readout_loss requires at least one target")
        if loss_target not in {"velocity", "x0"}:
            raise ValueError("loss_target must be 'velocity' or 'x0'")
        _, _, _, metrics = self._rollout(
            noise=noise,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent,
            with_grad=True,
            return_sim_step=False,
            readout_targets=list(targets),
            readout_sigma=sigma,
            empty_conditional_dict=empty_conditional_dict,
            readout_loss_target=loss_target,
            return_readout=True,
        )
        return metrics["readout_loss"], metrics

    def _rollout(
        self,
        *,
        noise: torch.Tensor,
        conditional_dict: Dict[str, torch.Tensor],
        initial_latent: Optional[torch.Tensor] = None,
        with_grad: bool,
        return_sim_step: bool,
        readout_targets: Optional[List[torch.Tensor]] = None,
        readout_sigma: Optional[torch.Tensor] = None,
        empty_conditional_dict: Optional[Dict[str, torch.Tensor]] = None,
        readout_loss_target: str = "velocity",
        return_readout: bool = False,
    ):
        batch, num_frames = noise.shape[:2]
        if num_frames % self.num_frame_per_block:
            raise ValueError(
                f"noise has {num_frames} latent frames, not divisible by chunk size "
                f"{self.num_frame_per_block}"
            )
        if initial_latent is not None:
            expected = (batch, 1, *noise.shape[2:])
            if tuple(initial_latent.shape) != expected:
                raise ValueError(
                    "initial_latent must be one clean Wan latent frame with shape "
                    f"{expected}, got {tuple(initial_latent.shape)}"
                )
            initial_latent = initial_latent.to(device=noise.device, dtype=noise.dtype)
        if readout_targets is not None:
            if initial_latent is None:
                raise ValueError("paired readout requires a clean ConsisID first frame")
            capacity = num_frames // self.num_frame_per_block - 2
            if not 1 <= len(readout_targets) <= capacity:
                raise ValueError(f"readout targets exceed delayed-write probe capacity {capacity}")
            if readout_sigma is None:
                raise ValueError("readout requires sigma")
            readout_sigma = readout_sigma.to(noise.device).reshape(-1)
            if readout_sigma.numel() == 1:
                readout_sigma = readout_sigma.expand(batch)
            elif readout_sigma.numel() != batch:
                raise ValueError("readout sigma must be scalar or one value per sample")
            # Use one exact scheduler sigma for both input corruption and x0
            # conversion. Sampling continuously but converting with the nearest
            # scheduler point silently disagrees for x0 supervision/metrics.
            readout_sigma = self._quantize_readout_sigma(readout_sigma)
        num_blocks = num_frames // self.num_frame_per_block
        exits = self._sample_exit_indices(num_blocks, noise.device)
        initial_memory = self._initial_memory(batch, noise.device, noise.dtype)
        memory = initial_memory.detach()
        read_cache = self._new_cache()
        write_cache = self._new_cache()
        records: List[ReplayRecord] = []
        pass1_blocks: List[torch.Tensor] = []

        with torch.no_grad():
            if initial_latent is not None:
                # Structural I2V mask: encode frame0 before target K/V exists.
                # update_cache=True populates both READ and WRITE video K/V, but
                # memory_live=None guarantees that this cannot commit memory.
                anchor_t = self._timestep(0, batch, 1, noise.device)
                anchor_out = self._memory_forward(
                    initial_latent,
                    anchor_t,
                    conditional_dict,
                    memory_hist=memory,
                    memory_live=None,
                    read_cache=read_cache,
                    write_cache=write_cache,
                    start_frame=0,
                    update_cache=True,
                )
                read_cache = anchor_out["read_cache"]
                write_cache = anchor_out["write_cache"]
                del anchor_out
                pass1_blocks.append(initial_latent.detach())

            for block_index in range(num_blocks):
                noise_start = block_index * self.num_frame_per_block
                noise_end = noise_start + self.num_frame_per_block
                # Replace frame0 within block 0. Subsequent block boundaries
                # remain 3,6,9,... for both T2V and first-frame-conditioned runs.
                start = max(noise_start, 1) if initial_latent is not None else noise_start
                current = noise[:, start:noise_end]
                chunk_frames = noise_end - start
                memory_live = torch.randn_like(memory)
                memory_in = memory
                exit_video = exit_memory = exit_noisy_video = exit_noisy_memory = None
                exit_timestep = None
                final_video = final_memory = None

                for step_index, step in enumerate(self.denoising_step_list):
                    timestep = self._timestep(step, batch, chunk_frames, noise.device)
                    if step_index == exits[block_index]:
                        exit_noisy_video = current.detach()
                        exit_noisy_memory = memory_live.detach()
                        exit_timestep = timestep.detach()

                    output = self._memory_forward(
                        current,
                        timestep,
                        conditional_dict,
                        memory_hist=memory_in,
                        memory_live=memory_live,
                        read_cache=read_cache,
                        write_cache=write_cache,
                        start_frame=start,
                        update_cache=False,
                    )
                    final_video = output["pred_x0"]
                    final_memory = output["memory_x0"]
                    if final_memory is None:
                        raise RuntimeError("writer forward did not return memory_x0")
                    stop_at_exit = False
                    if step_index == exits[block_index]:
                        exit_video = final_video
                        exit_memory = final_memory
                        # A rank-local exit may differ across FSDP ranks. Keep
                        # executing the remaining solver calls in that mode so
                        # every rank enters the same collectives; only the
                        # recorded state comes from the sampled local exit.
                        if self.cache_mode == "exit" and not self.per_rank_exit_step:
                            stop_at_exit = True
                    if not stop_at_exit and step_index + 1 < len(self.denoising_step_list):
                        next_t = self._timestep(
                            self.denoising_step_list[step_index + 1],
                            batch,
                            chunk_frames,
                            noise.device,
                        )
                        current = self._renoise(final_video, next_t)
                        memory_live = self._renoise_memory(final_memory, next_t)
                    # The update_cache=False result also echoes the large input
                    # cache objects. Keep only the predicted tensors needed by
                    # the trajectory so this temporary dictionary cannot extend
                    # their lifetime.
                    del output
                    if stop_at_exit:
                        break

                if exit_video is None or exit_memory is None or exit_timestep is None:
                    raise RuntimeError("failed to capture the configured SGF exit state")
                cache_video = final_video if self.cache_mode == "final_clean" else exit_video
                cache_memory = final_memory if self.cache_mode == "final_clean" else exit_memory
                context_t = self._timestep(
                    self.context_noise, batch, chunk_frames, noise.device
                )
                context_video = self._renoise(cache_video, context_t)

                # Encode the detached generated value into fresh functional K/V.
                # Do this before committing memory: it is the representation of
                # the current chunk under the state that actually generated it.
                cache_out = self._memory_forward(
                    context_video,
                    context_t,
                    conditional_dict,
                    memory_hist=memory_in,
                    memory_live=None,
                    read_cache=read_cache,
                    write_cache=write_cache,
                    start_frame=start,
                    update_cache=True,
                )
                read_cache = cache_out["read_cache"]
                write_cache = cache_out["write_cache"]
                del cache_out

                updates_memory = block_index > 0
                if updates_memory:
                    memory = cache_memory.detach()
                pass1_blocks.append(cache_video.detach())
                records.append(
                    ReplayRecord(
                        block_index=block_index,
                        start_frame=start,
                        noisy_video=exit_noisy_video,
                        noisy_memory=exit_noisy_memory,
                        timestep=exit_timestep,
                        context_video=context_video.detach(),
                        context_timestep=context_t.detach(),
                        memory_hist=memory_in.detach(),
                        updates_memory=updates_memory,
                    )
                )

        # Do not carry the multi-GB no-grad READ/WRITE caches into Pass2 (or
        # into the critic regression). Records contain every detached value
        # needed to reconstruct the replay graph.
        del read_cache, write_cache

        if not with_grad:
            result = torch.cat(pass1_blocks, dim=1)
            return self._format_return(result, exits[0], return_sim_step)

        live_memory = initial_memory
        read_cache = self._new_cache()
        write_cache = self._new_cache()
        replay_blocks: List[torch.Tensor] = (
            [] if initial_latent is None else [initial_latent.detach()]
        )
        commits_since_detach = 0
        readout_losses: List[torch.Tensor] = []
        readout_x0_mses: List[torch.Tensor] = []
        readout_noises = (
            None
            if readout_targets is None
            else [torch.randn_like(target) for target in readout_targets]
        )
        probe_index = 0

        if initial_latent is not None:
            # Re-encode the detached conditioning value under autograd.  Later
            # losses can train its K/V projections, but can never flow into the
            # input image or a nonexistent image-generation trajectory.
            anchor_t = self._timestep(0, batch, 1, noise.device)
            anchor_out = self._memory_forward(
                initial_latent.detach(),
                anchor_t,
                conditional_dict,
                memory_hist=live_memory,
                memory_live=None,
                read_cache=read_cache,
                write_cache=write_cache,
                start_frame=0,
                update_cache=True,
            )
            read_cache = anchor_out["read_cache"]
            write_cache = anchor_out["write_cache"]
            del anchor_out

        for record in records:
            if self.sgf_replay_mode == "detached" and record.block_index > 0:
                memory_in = record.memory_hist
            else:
                memory_in = live_memory

            # The first committed write is produced by block 1.  Therefore the
            # first valid probe is attached to block 2 and reads memory_in before
            # the current block writes it again.  This exactly avoids supervising
            # the empty learned state or leaking the target into the writer.
            if (
                readout_targets is not None
                and record.block_index >= 2
                and probe_index < len(readout_targets)
            ):
                if empty_conditional_dict is None or readout_sigma is None:
                    raise ValueError("empty context and sigma are required for readout")
                target = readout_targets[probe_index].to(
                    device=noise.device, dtype=noise.dtype
                )
                if target.ndim != 5 or target.shape[2] != 16:
                    raise ValueError(
                        "Wan readout target must be [B,F,16,H,W]; "
                        f"got {tuple(target.shape)}"
                    )
                sigma = readout_sigma.to(device=noise.device, dtype=torch.float32)
                if sigma.ndim == 0:
                    sigma = sigma.expand(batch)
                sigma5 = sigma.view(batch, 1, 1, 1, 1)
                target_noise = readout_noises[probe_index]
                noisy_target = (
                    (1.0 - sigma5) * target.float() + sigma5 * target_noise.float()
                ).to(noise.dtype)
                target_t = self._sigma_to_timestep(sigma, target.shape[1])
                readout_out = self.generator(
                    memory_readout_forward=True,
                    noisy_image_or_video=noisy_target,
                    conditional_dict=empty_conditional_dict,
                    memory_conditional_dict=conditional_dict,
                    timestep=target_t,
                    memory_hist=memory_in,
                )
                if readout_loss_target == "velocity":
                    target_value = target_noise.float() - target.float()
                    loss = torch.nn.functional.mse_loss(
                        readout_out["flow_pred"].float(), target_value
                    )
                else:
                    loss = torch.nn.functional.mse_loss(
                        readout_out["pred_x0"].float(), target.float()
                    )
                readout_losses.append(loss)
                readout_x0_mses.append(
                    torch.nn.functional.mse_loss(
                        readout_out["pred_x0"].detach().float(), target.float()
                    )
                )
                probe_index += 1
                del readout_out

            output = self._memory_forward(
                record.noisy_video,
                record.timestep,
                conditional_dict,
                memory_hist=memory_in,
                memory_live=record.noisy_memory,
                read_cache=read_cache,
                write_cache=write_cache,
                start_frame=record.start_frame,
                update_cache=False,
            )
            replay_blocks.append(output["pred_x0"])
            new_memory = output["memory_x0"]
            if new_memory is None:
                raise RuntimeError("writer replay did not return memory_x0")
            del output

            # Context values stay detached, while the second encoding is under
            # autograd.  Later chunks can therefore train K/V and writer weights
            # without backpropagating through the sampled video trajectory.
            cache_out = self._memory_forward(
                record.context_video,
                record.context_timestep,
                conditional_dict,
                memory_hist=memory_in.detach(),
                memory_live=None,
                read_cache=read_cache,
                write_cache=write_cache,
                start_frame=record.start_frame,
                update_cache=True,
            )
            read_cache = cache_out["read_cache"]
            write_cache = cache_out["write_cache"]
            del cache_out

            if record.updates_memory:
                live_memory = new_memory
                if self.sgf_truncate_blocks > 0:
                    commits_since_detach += 1
                    if commits_since_detach >= self.sgf_truncate_blocks:
                        live_memory = live_memory.detach()
                        commits_since_detach = 0

        # The autograd graph keeps only tensors required by the replay outputs;
        # release the final explicit cache containers before score-model DMD.
        del read_cache, write_cache
        result = torch.cat(replay_blocks, dim=1)
        self._record_memory_metrics(live_memory)
        formatted = self._format_return(result, exits[0], return_sim_step)
        if return_readout:
            if not readout_losses:
                raise RuntimeError(
                    "no readout probe was scheduled; a 21-frame/7-block rollout "
                    "has capacity for five probes after the first effective write"
                )
            metrics = {
                "readout_loss": torch.stack(readout_losses).mean(),
                "readout_x0_mse": torch.stack(readout_x0_mses).mean(),
                "readout_t": readout_sigma.detach().float().mean(),
                "readout_num_probes": torch.tensor(
                    len(readout_losses), device=noise.device, dtype=torch.float32
                ),
            }
            if len(formatted) == 3:
                return (*formatted, metrics)
            return (*formatted, metrics)
        return formatted

    def _sigma_to_timestep(self, sigma: torch.Tensor, frames: int) -> torch.Tensor:
        scheduler_sigmas = self.scheduler.sigmas.to(sigma.device)
        scheduler_steps = self.scheduler.timesteps.to(sigma.device)
        ids = torch.argmin(
            (scheduler_sigmas.unsqueeze(0) - sigma.unsqueeze(1)).abs(), dim=1
        )
        return scheduler_steps[ids].view(-1, 1).expand(-1, frames)

    def _quantize_readout_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        sigmas = self.scheduler.sigmas.to(sigma.device)
        ids = (sigmas.unsqueeze(0) - sigma.reshape(-1, 1)).abs().argmin(dim=1)
        return sigmas[ids].float()

    def _record_memory_metrics(self, memory: torch.Tensor) -> None:
        with torch.no_grad():
            m = memory.detach().float()
            norm = torch.nn.functional.normalize(m, dim=-1)
            sim = norm @ norm.transpose(1, 2)
            slots = sim.shape[-1]
            offdiag = (sim.sum(dim=(-1, -2)) - slots) / max(1, slots * (slots - 1))
            self.last_memory_metrics = {
                "memory_slot_cosine": offdiag.mean(),
                "memory_slot_std": m.std(dim=1).mean(),
            }

    def _format_return(self, result: torch.Tensor, exit_index: int, include_index: bool):
        device = result.device
        current = torch.as_tensor(self.denoising_step_list[exit_index], device=device)
        if exit_index + 1 < len(self.denoising_step_list):
            following = torch.as_tensor(self.denoising_step_list[exit_index + 1], device=device)
        else:
            following = torch.zeros((), device=device, dtype=current.dtype)
        scheduler_steps = self.scheduler.timesteps.to(device)
        denoised_from = int(1000 - torch.argmin((scheduler_steps - current).abs()).item())
        denoised_to = (
            0
            if exit_index + 1 == len(self.denoising_step_list)
            else int(1000 - torch.argmin((scheduler_steps - following).abs()).item())
        )
        if include_index:
            return result, denoised_from, denoised_to, exit_index + 1
        return result, denoised_from, denoised_to


__all__ = ["MemorySelfGradientForcingTrainingPipeline", "ReplayRecord"]
