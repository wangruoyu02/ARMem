from __future__ import annotations

import copy

import torch

from pipeline.memory_self_gradient_forcing import (
    MemorySelfGradientForcingTrainingPipeline,
)


class TinyScheduler:
    def __init__(self):
        self.timesteps = torch.tensor([1000.0, 0.0])
        self.sigmas = torch.tensor([1.0, 0.0])

    def add_noise(self, clean, noise, timestep):
        sigma = (timestep.float() / 1000.0).view(-1, 1, 1, 1)
        return (1.0 - sigma) * clean + sigma * noise


class TraceGenerator(torch.nn.Module):
    """Tiny FSDP-shaped stub exposing one-pass cache and memory semantics."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.memory_init = torch.nn.Parameter(torch.zeros(1, 2, 4))
        self.calls: list[dict[str, object]] = []
        self.segment_memory_inputs: list[torch.Tensor] = []

    @staticmethod
    def _advance_cache(cache, start):
        previous = [] if cache[0] is None else list(cache[0])
        return [previous + [int(start)]]

    def forward(self, **kwargs):
        if kwargs.get("initialize_memory", False):
            batch = int(kwargs["batch_size"])
            return self.memory_init.expand(batch, -1, -1)

        assert kwargs.get("memory_chunk_forward", False)
        video = kwargs["noisy_image_or_video"]
        memory_hist = kwargs["memory_hist"]
        memory_live = kwargs["memory_live"]
        update_cache = bool(kwargs["update_cache"])
        self.calls.append(
            {
                "update_cache": update_cache,
                "grad": torch.is_grad_enabled(),
                "start": int(kwargs["current_start"]),
                "video_requires_grad": video.requires_grad,
                "memory_requires_grad": memory_hist.requires_grad,
                "bootstrap": kwargs.get("memory_timestep") is not None,
                "video_t": kwargs["timestep"].detach().clone(),
                "read_cache": copy.deepcopy(kwargs["read_cache"]),
            }
        )
        if not update_cache and torch.is_grad_enabled() and memory_hist.requires_grad:
            if not memory_hist.is_leaf:
                memory_hist.retain_grad()
            self.segment_memory_inputs.append(memory_hist)

        memory_signal = memory_hist.mean(dim=(1, 2)).view(-1, 1, 1, 1, 1)
        pred = video + self.scale + memory_signal
        memory_x0 = None if memory_live is None else memory_hist + self.scale
        read_cache = kwargs["read_cache"]
        write_cache = kwargs["write_cache"]
        if update_cache:
            read_cache = self._advance_cache(read_cache, kwargs["current_start"])
            write_cache = self._advance_cache(write_cache, kwargs["current_start"])
        return {
            "pred_x0": pred,
            "memory_x0": memory_x0,
            "read_cache": read_cache,
            "write_cache": write_cache,
        }


def _pipeline(generator, *, saved_tensor_offload=False):
    return MemorySelfGradientForcingTrainingPipeline(
        denoising_step_list=[1000],
        scheduler=TinyScheduler(),
        generator=generator,
        num_frame_per_block=3,
        num_max_frames=21,
        same_step_across_blocks=True,
        last_step_only=True,
        per_rank_exit_step=True,
        sgf_replay_mode="full",
        sgf_truncate_blocks=0,
        self_gradient_forcing_cache_mode="exit",
        num_transformer_blocks=1,
        stream_sink_frames=3,
        stream_recent_frames=6,
        sgf_saved_tensors_cpu_offload=saved_tensor_offload,
        stream_state_cpu_offload=True,
    )


def _noise(frames):
    return torch.randn(1, frames, 16, 2, 2)


def _conditional():
    return {"prompt_embeds": torch.zeros(1, 1, 4)}


def _state_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _state_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _state_tensors(item)


def test_first_21_then_18_plus_3_and_21_without_overlap_contract():
    generator = TraceGenerator()
    pipeline = _pipeline(generator)

    first = pipeline.rollout_serialized(
        noise=_noise(21), conditional_dict=_conditional(), total_frames=240,
        score_context_frames=0, with_grad=False,
    )
    assert first.next_state["next_block"] == 7
    assert first.new_frames == 21
    assert first.supervised_frames == 21
    assert first.context_frames == 0
    assert first.score_start_frame == 0
    assert first.score_video.shape[1] == 21
    assert first.gradient_score_video is None
    # Global block0 commits its dedicated clean bootstrap; blocks1..6 update.
    assert torch.allclose(first.next_state["memory"], torch.full((1, 2, 4), 7.0))
    assert first.next_state["prefix"].shape[1] == 3
    assert first.next_state["history_tail"].shape[1] == 6
    assert first.next_state["score_tail"].shape[1] == 21
    assert first.next_state["read_cache"][0] == list(range(0, 21, 3))

    second = pipeline.rollout_serialized(
        noise=_noise(18), conditional_dict=_conditional(), total_frames=240,
        episode_state=first.next_state, score_context_frames=3, with_grad=False,
    )
    assert second.next_state["next_block"] == 13
    assert second.new_frames == 18
    assert second.supervised_frames == 18
    assert second.context_frames == 3
    assert second.score_start_frame == 18
    assert second.score_video.shape[1] == 21
    # Full previous 21 + 18 new are retained for temporal-VAE boundary repair.
    assert second.score_reencode_video.shape[1] == 39
    assert torch.allclose(second.next_state["memory"], torch.full((1, 2, 4), 13.0))

    third = pipeline.rollout_serialized(
        noise=_noise(21), conditional_dict=_conditional(), total_frames=240,
        episode_state=second.next_state, score_context_frames=0, with_grad=False,
    )
    assert third.next_state["next_block"] == 20
    assert third.new_frames == 21
    assert third.supervised_frames == 18
    assert third.context_frames == 0
    # A non-origin, no-overlap window still needs temporal-VAE boundary repair.
    assert third.score_start_frame == 39
    assert third.score_reencode_video.shape[1] == 42


def test_exact_240_frame_episode_can_finish_with_dynamic_18_21_plan():
    pipeline = _pipeline(TraceGenerator())
    # 21 + 11*18 + 21 = 240. This proves no illegal short tail is needed.
    advances = [21] + [18] * 11 + [21]
    assert sum(advances) == 240
    state = None
    for index, frames in enumerate(advances):
        result = pipeline.rollout_serialized(
            noise=_noise(frames), conditional_dict=_conditional(), total_frames=240,
            episode_state=state, score_context_frames=21 - frames, with_grad=False,
        )
        assert result.score_video.shape[1] == 21
        assert result.next_state["next_block"] == sum(advances[: index + 1]) // 3
        state = result.next_state
    assert state["next_block"] == 80
    assert state["complete"] is True


def test_two_pass_exit_and_differentiable_context_reencoding():
    generator = TraceGenerator()
    result = _pipeline(generator).rollout_serialized(
        noise=_noise(21), conditional_dict=_conditional(), total_frames=240,
        score_context_frames=0, with_grad=True,
    )
    exit_calls = [call for call in generator.calls if not call["update_cache"]]
    cache_calls = [call for call in generator.calls if call["update_cache"]]
    # Seven chunks + one dedicated bootstrap, separately in both passes.
    assert len(exit_calls) == 16
    assert len(cache_calls) == 14
    assert sum(call["grad"] for call in exit_calls) == 8
    assert sum(call["grad"] for call in cache_calls) == 7
    bootstrap_calls = [call for call in exit_calls if call["bootstrap"]]
    assert len(bootstrap_calls) == 2
    assert all(call["start"] == 0 and not call["video_t"].any() for call in bootstrap_calls)
    assert all(not call["video_requires_grad"] for call in cache_calls)
    assert all(not call["memory_requires_grad"] for call in cache_calls)
    assert result.score_video.requires_grad is False
    assert result.gradient_score_video.requires_grad is True
    torch.testing.assert_close(result.score_video, result.gradient_score_video.detach())


def test_segment_boundary_detaches_but_current_segment_keeps_memory_bptt():
    generator = TraceGenerator()
    pipeline = _pipeline(generator)
    first = pipeline.rollout_serialized(
        noise=_noise(21), conditional_dict=_conditional(), total_frames=240,
        score_context_frames=0, with_grad=False,
    )
    incoming = copy.deepcopy(first.next_state)
    leaves = []
    for key in ("memory", "prefix", "history_tail", "score_tail"):
        incoming[key] = incoming[key].detach().clone().requires_grad_(True)
        leaves.append(incoming[key])

    generator.segment_memory_inputs.clear()
    result = pipeline.rollout_serialized(
        noise=_noise(18), conditional_dict=_conditional(), total_frames=240,
        episode_state=incoming, score_context_frames=3, with_grad=True,
    )
    result.gradient_score_video[:, -3:].sum().backward()
    assert generator.scale.grad is not None and generator.scale.grad.abs().sum() > 0
    assert all(leaf.grad is None for leaf in leaves)
    # An early recurrent state in this segment is an ancestor of the final
    # supervised chunk; current-segment memory BPTT remains live.
    assert any(
        value.grad is not None and value.grad.abs().sum() > 0
        for value in generator.segment_memory_inputs[1:-1]
    )
    assert all(
        not tensor.requires_grad and tensor.grad_fn is None
        for tensor in _state_tensors(result.next_state)
    )
    assert incoming["next_block"] == 7


def test_first_segment_gradient_reaches_initial_memory_with_detached_video_values():
    generator = TraceGenerator()
    result = _pipeline(generator).rollout_serialized(
        noise=_noise(21), conditional_dict=_conditional(), total_frames=240,
        score_context_frames=0, with_grad=True,
    )
    result.gradient_score_video[:, -3:].sum().backward()
    assert generator.memory_init.grad is not None
    assert generator.memory_init.grad.abs().sum() > 0
    assert all(
        not call["video_requires_grad"]
        for call in generator.calls if call["update_cache"]
    )


def test_offload_policy_is_cuda_only_and_uses_pageable_memory_by_default(monkeypatch):
    pipeline = _pipeline(TraceGenerator(), saved_tensor_offload=True)
    calls = []

    class Marker:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_save_on_cpu(*, pin_memory, device_type):
        calls.append((pin_memory, device_type))
        return Marker()

    monkeypatch.setattr(torch.autograd.graph, "save_on_cpu", fake_save_on_cpu)
    assert pipeline._state_cache_device(torch.device("cuda")).type == "cpu"
    assert pipeline._state_cache_device(torch.device("cpu")).type == "cpu"
    with pipeline._saved_tensor_context(torch.device("cpu")):
        pass
    assert calls == []
    with pipeline._saved_tensor_context(torch.device("cuda")):
        pass
    assert calls == [(False, "cuda")]


def test_persisted_kv_cache_is_detached_and_preserves_integer_metadata():
    cache = [{
        "k": torch.randn(1, 2, 3, requires_grad=True),
        "v": torch.randn(1, 2, 3, requires_grad=True),
        "frame_indices": torch.tensor([0, 1], dtype=torch.long),
        "frame_seqlen": 1,
    }]
    detached = MemorySelfGradientForcingTrainingPipeline._cache_to_detached(
        cache, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    assert detached[0]["k"].dtype == torch.bfloat16
    assert detached[0]["k"].requires_grad is False
    assert detached[0]["v"].grad_fn is None
    assert detached[0]["frame_indices"].dtype == torch.long
    assert detached[0]["frame_seqlen"] == 1


def test_sgf_context_parameter_gradients_without_video_trajectory_bptt():
    class ContextGenerator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.init = torch.nn.Parameter(torch.ones(1, 2, 4))
            self.context_gain = torch.nn.Parameter(torch.tensor(0.1))
            self.write_gain = torch.nn.Parameter(torch.tensor(0.2))
            self.context_inputs = []

        def forward(self, **kw):
            if kw.get("initialize_memory"):
                return self.init.expand(kw["batch_size"], -1, -1)
            video, hist = kw["noisy_image_or_video"], kw["memory_hist"]
            cache = kw["read_cache"]
            cached_value = 0 if cache[0] is None else cache[0]
            output = video + hist.mean() + cached_value
            memory = hist + self.write_gain if kw["memory_live"] is not None else None
            if kw["update_cache"]:
                self.context_inputs.append(video)
                cache = [video.mean() * self.context_gain]
            return dict(pred_x0=output, memory_x0=memory, read_cache=cache, write_cache=cache)

    generator = ContextGenerator()
    noise = _noise(21).requires_grad_()
    result = _pipeline(generator).rollout_serialized(
        noise=noise, conditional_dict=_conditional(), total_frames=240,
        score_context_frames=0, with_grad=True)
    result.gradient_score_video[:, -3:].sum().backward()
    assert generator.context_gain.grad.abs() > 0
    assert generator.write_gain.grad.abs() > 0
    assert noise.grad is None
    assert all(not value.requires_grad for value in generator.context_inputs)
    assert all(not value.requires_grad for value in _state_tensors(result.next_state))


def test_one_step_inference_matches_serialized_bootstrap_values():
    from pipeline.memory_causal_inference import MemoryCausalInferencePipeline
    generator = TraceGenerator()
    generator.initial_memory = lambda batch, device, dtype: generator.memory_init.expand(batch, -1, -1)
    generator.memory_chunk = lambda **kwargs: generator(memory_chunk_forward=True, **kwargs)
    inference = MemoryCausalInferencePipeline.__new__(MemoryCausalInferencePipeline)
    torch.nn.Module.__init__(inference)
    inference.generator = generator
    inference.scheduler = TinyScheduler()
    inference.steps = torch.tensor([1000.])
    inference.block_size, inference.context_noise, inference.num_layers = 3, 0, 1
    inference._configure_video_rope = lambda *_args, **_kwargs: None
    noise = _noise(21)
    trained = _pipeline(generator).rollout_serialized(
        noise=noise, conditional_dict=_conditional(), total_frames=240,
        score_context_frames=0, with_grad=False)
    predicted = inference.inference(noise, conditional_dict=_conditional(),
                                    return_latents=True, decode_output=False)
    torch.testing.assert_close(predicted, trained.score_video)
