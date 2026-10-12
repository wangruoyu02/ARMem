"""Stateful Wan SGF: detached episode boundary, two-pass replay within each segment.

Based on the v2 short-stage clean-first-block writer. One timeline and sample
serve both generator DMD and critic; only Pass1 advances the deployed state.
"""
from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, Optional
import torch
from .memory_short_sgf import MemorySelfGradientForcingTrainingPipeline as ShortPipeline

@dataclass
class SerializedRolloutResult:
    score_video: torch.Tensor
    gradient_score_video: Optional[torch.Tensor]
    next_state: Dict[str, Any]
    context_frames: int
    denoised_timestep_from: int
    denoised_timestep_to: int
    score_start_frame: int = 0
    new_frames: int = 0
    supervised_frames: int = 0
    score_reencode_video: Optional[torch.Tensor] = None
    prepared_score_video: Optional[torch.Tensor] = None

class MemorySelfGradientForcingTrainingPipeline(ShortPipeline):
    def __init__(self, *args, stream_sink_frames=3, stream_recent_frames=6,
                 sgf_saved_tensors_cpu_offload=False,
                 sgf_saved_tensors_pin_memory=False,
                 stream_state_cpu_offload=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.stream_sink_frames = int(stream_sink_frames)
        self.stream_recent_frames = int(stream_recent_frames)
        self.sgf_saved_tensors_cpu_offload = sgf_saved_tensors_cpu_offload
        self.sgf_saved_tensors_pin_memory = sgf_saved_tensors_pin_memory
        self.stream_state_cpu_offload = stream_state_cpu_offload

    def _saved_tensor_context(self, device):
        if device.type != "cuda" or not self.sgf_saved_tensors_cpu_offload:
            return nullcontext()
        return torch.autograd.graph.save_on_cpu(
            pin_memory=self.sgf_saved_tensors_pin_memory, device_type="cuda")

    def _state_cache_device(self, device):
        return torch.device("cpu") if self.stream_state_cpu_offload else device

    @staticmethod
    def _cache_to_detached(value, *, device, dtype):
        move = MemorySelfGradientForcingTrainingPipeline._cache_to_detached
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=device,
                dtype=dtype if value.is_floating_point() else value.dtype).contiguous()
        if isinstance(value, dict):
            return {k: move(v, device=device, dtype=dtype) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(move(v, device=device, dtype=dtype) for v in value)
        return value

    @staticmethod
    def _append_stream_frames(prefix, history_tail, score_tail, frames, *,
                              prefix_limit, history_limit, score_limit):
        frames = frames.detach()
        n = 0 if prefix is None else prefix.shape[1]
        take = min(max(prefix_limit - n, 0), frames.shape[1])
        if take:
            prefix = frames[:, :take] if prefix is None else torch.cat(
                [prefix, frames[:, :take]], dim=1)
        rest = frames[:, take:]
        if rest.shape[1] and history_limit:
            history_tail = rest if history_tail is None else torch.cat(
                [history_tail, rest], dim=1)
            history_tail = history_tail[:, -history_limit:].contiguous()
        if score_limit:
            score_tail = frames if score_tail is None else torch.cat(
                [score_tail, frames], dim=1)
            score_tail = score_tail[:, -score_limit:].contiguous()
        return prefix, history_tail, score_tail

    def rollout_serialized(self, *, noise, conditional_dict, total_frames,
                           episode_state=None, score_context_frames=3, with_grad=True):
        batch, frames = noise.shape[:2]
        block = self.num_frame_per_block
        if frames <= 0 or frames % block or total_frames % block:
            raise ValueError("serialized episode and segment must contain whole chunks")
        if not self.same_step_across_blocks or self.context_noise != 0:
            raise ValueError("serialized SGF requires a shared exit and clean context")
        if episode_state is not None and episode_state.get("complete"):
            raise ValueError("cannot advance a completed serialized episode")
        start_block = 0 if episode_state is None else int(episode_state["next_block"])
        count = frames // block
        stop_block = start_block + count
        if start_block < 0 or stop_block * block > total_frames:
            raise ValueError("serialized segment outside episode")
        if start_block == 0 and frames != self.num_max_frames:
            raise ValueError("first segment must generate the whole short horizon")
        if frames not in {self.num_max_frames, self.num_max_frames - block}:
            raise ValueError("segment must contain 18 or 21 new latent frames")
        overlap = self.num_max_frames - frames
        if overlap > score_context_frames:
            raise ValueError("insufficient score overlap budget")
        initial = self._initial_memory(batch, noise.device, noise.dtype) if start_block == 0 else (
            episode_state["memory"].detach().to(noise))
        incoming_read = self._new_cache() if episode_state is None else episode_state["read_cache"]
        incoming_write = self._new_cache() if episode_state is None else episode_state["write_cache"]
        incoming_read = self._cache_to_detached(incoming_read, device=noise.device, dtype=noise.dtype)
        incoming_write = self._cache_to_detached(incoming_write, device=noise.device, dtype=noise.dtype)
        prefix = None if episode_state is None else episode_state.get("prefix")
        tail = None if episode_state is None else episode_state.get("history_tail")
        score_tail = None if episode_state is None else episode_state.get("score_tail")
        prefix, tail, score_tail = self._cache_to_detached(
            (prefix, tail, score_tail), device=noise.device, dtype=noise.dtype)
        if start_block and (score_tail is None or score_tail.shape[1] < self.num_max_frames):
            raise ValueError("episode needs retained VAE boundary history")
        score_prefix = None if score_tail is None else score_tail.detach()
        context = None if overlap == 0 else score_tail[:, -overlap:].detach()
        exits = self._sample_exit_indices(count + int(start_block == 0), noise.device)
        records, pass1 = [], []
        read_cache, write_cache = incoming_read, incoming_write
        memory = initial.detach()
        # Pass1 always has no graph. Record exact exit inputs; no resampling in replay.
        with torch.no_grad():
            for i in range(count):
                global_block = start_block + i
                start = global_block * block
                current = noise[:, i * block:(i + 1) * block]
                memory_in = memory
                live = torch.randn_like(memory)
                exit_idx = exits[0] if global_block == 0 else exits[i + int(start_block == 0)]
                for j, step in enumerate(self.denoising_step_list):
                    t = self._timestep(step, batch, block, noise.device)
                    noisy, noisy_mem = current.detach(), live.detach()
                    out = self._memory_forward(current, t, conditional_dict,
                        memory_hist=memory_in, memory_live=live,
                        read_cache=read_cache, write_cache=write_cache,
                        start_frame=start, update_cache=False)
                    video, written = out["pred_x0"], out["memory_x0"]
                    del out
                    if j == exit_idx:
                        break
                    nt = self._timestep(self.denoising_step_list[j + 1], batch, block, noise.device)
                    current = self._renoise(video, nt)
                    live = self._renoise_memory(written, nt)
                clean_t = self._timestep(0, batch, block, noise.device)
                bootstrap_noise = bootstrap_t = None
                if global_block == 0:
                    live = torch.randn_like(memory_in)
                    for j, step in enumerate(self.denoising_step_list):
                        mt = self._timestep(step, batch, 1, noise.device)
                        bootstrap_noise, bootstrap_t = live.detach(), mt
                        out = self._memory_forward(video.detach(), clean_t, conditional_dict,
                            memory_hist=memory_in, memory_live=live, memory_timestep=mt,
                            read_cache=read_cache, write_cache=write_cache,
                            start_frame=start, update_cache=False)
                        written = out["memory_x0"]
                        del out
                        if j == exits[1]:
                            break
                        nt = self._timestep(self.denoising_step_list[j + 1], batch, 1, noise.device)
                        live = self._renoise_memory(written, nt)
                if written is None:
                    raise RuntimeError("writer returned no memory")
                out = self._memory_forward(video.detach(), clean_t, conditional_dict,
                    memory_hist=memory_in, memory_live=None,
                    read_cache=read_cache, write_cache=write_cache,
                    start_frame=start, update_cache=True)
                read_cache, write_cache = out["read_cache"], out["write_cache"]
                del out
                memory = written.detach()
                pass1.append(video.detach())
                records.append((start, noisy, noisy_mem, t, video.detach(),
                                memory_in.detach(), bootstrap_noise, bootstrap_t))
                prefix, tail, score_tail = self._append_stream_frames(
                    prefix, tail, score_tail, video,
                    prefix_limit=self.stream_sink_frames, history_limit=self.stream_recent_frames,
                    score_limit=self.num_max_frames)
        # Save only Pass1 state, never a mixture of post-update or Pass2 state.
        next_state = self._cache_to_detached(dict(
            next_block=stop_block, memory=memory, prefix=prefix, history_tail=tail,
            score_tail=score_tail, read_cache=read_cache, write_cache=write_cache,
            complete=stop_block * block >= total_frames),
            device=self._state_cache_device(noise.device), dtype=noise.dtype)
        del read_cache, write_cache
        replay = []
        if with_grad:
            read_cache, write_cache = incoming_read, incoming_write
            memory = initial
            with self._saved_tensor_context(noise.device):
                for i, (start, noisy, live, t, clean, recorded_mem, bn, bt) in enumerate(records):
                    memory_in = memory if self.sgf_replay_mode == "full" else recorded_mem
                    out = self._memory_forward(noisy, t, conditional_dict,
                        memory_hist=memory_in, memory_live=live,
                        read_cache=read_cache, write_cache=write_cache,
                        start_frame=start, update_cache=False)
                    replay.append(out["pred_x0"])
                    written = out["memory_x0"]
                    del out
                    clean_t = self._timestep(0, batch, block, noise.device)
                    if bn is not None:
                        out = self._memory_forward(clean, clean_t, conditional_dict,
                            memory_hist=memory_in, memory_live=bn, memory_timestep=bt,
                            read_cache=read_cache, write_cache=write_cache,
                            start_frame=start, update_cache=False)
                        written = out["memory_x0"]
                        del out
                    # Detached latent VALUE, but K/V encoding remains differentiable.
                    out = self._memory_forward(clean, clean_t, conditional_dict,
                        memory_hist=memory_in.detach(), memory_live=None,
                        read_cache=read_cache, write_cache=write_cache,
                        start_frame=start, update_cache=True)
                    read_cache, write_cache = out["read_cache"], out["write_cache"]
                    del out
                    memory = written
                    if self.sgf_truncate_blocks > 0 and (i + 1) % self.sgf_truncate_blocks == 0:
                        memory = memory.detach()
            del read_cache, write_cache
        self._record_memory_metrics(memory)
        generated = torch.cat(pass1, dim=1)
        scored = torch.cat(([context] if context is not None else []) + [generated], dim=1)
        gradient_scored = None
        raw = torch.cat(([score_prefix] if score_prefix is not None else []) + [generated], dim=1)
        if with_grad:
            replayed = torch.cat(replay, dim=1)
            # Preserve exact deployed values while giving DMD the replay graph.
            replayed = generated + (replayed - replayed.detach())
            gradient_scored = torch.cat(([context] if context is not None else []) + [replayed], dim=1)
            raw = torch.cat(([score_prefix] if score_prefix is not None else []) + [replayed], dim=1)
        _, lower, upper = self._format_return(generated, exits[0], False)
        return SerializedRolloutResult(
            score_video=scored.detach(), gradient_score_video=gradient_scored,
            next_state=next_state, context_frames=overlap,
            denoised_timestep_from=lower, denoised_timestep_to=upper,
            score_start_frame=start_block * block - overlap, new_frames=frames,
            # Origin is T2V: supervise the first block too. Later 21-new windows
            # retain three bridge frames, as their VAE boundary is reconstructed.
            supervised_frames=frames if start_block == 0 else min(frames, self.num_max_frames - block),
            score_reencode_video=raw)
