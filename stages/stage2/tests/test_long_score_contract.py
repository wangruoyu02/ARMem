from __future__ import annotations

from types import SimpleNamespace

import torch

from model.dmd import DMD
from pipeline.memory_self_gradient_forcing import SerializedRolloutResult
from utils.wan_wrapper import WanDiffusionWrapper


class _HalfSigmaScheduler:
    def add_noise(self, clean, noise, _timestep):
        return 0.5 * clean + 0.5 * noise


def test_bootstrap_memory_uses_its_own_timestep_with_clean_video_input():
    class Model(torch.nn.Module):
        memory_interface = True

        def forward_memory_chunk(self, x, t, context, seq_len, **kwargs):
            assert not t.any()
            assert torch.all(kwargs["memory_timestep"] == 1000)
            torch.testing.assert_close(torch.stack(x), clean.transpose(1, 2))
            return (torch.ones_like(torch.stack(x)),
                    torch.ones_like(kwargs["memory_live"]), None, None)

    wrapper = WanDiffusionWrapper.__new__(WanDiffusionWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = Model()
    wrapper.seq_len = 32760
    wrapper.scheduler = SimpleNamespace(timesteps=torch.tensor([1000., 0.]),
                                        sigmas=torch.tensor([1., 0.001]))
    clean = torch.randn(1, 3, 16, 2, 2)
    memory = torch.full((1, 2, 4), 3.)
    output = wrapper.memory_chunk(clean, {"prompt_embeds": torch.zeros(1, 1, 4)},
        torch.zeros(1, 3), memory_hist=memory, memory_live=memory,
        memory_timestep=torch.tensor([[1000.]]))
    # Bootstrap discards the video prediction and only commits memory_x0.
    # The wrapper preserves the baseline scheduler's nonzero terminal sigma.
    torch.testing.assert_close(output["pred_x0"], clean - 0.001)
    torch.testing.assert_close(output["memory_x0"], torch.full_like(memory, 2.))


class _TraceVAE:
    def __init__(self, marker=17.0):
        self.marker = marker
        self.decoded: list[torch.Tensor] = []
        self.encoded: list[torch.Tensor] = []

    def decode_to_pixel(self, value):
        self.decoded.append(value.detach().clone())
        # Production VAE exposes [B,T,C,H,W] pixels from decode_to_pixel.
        return torch.zeros(value.shape[0], 2, 3, value.shape[-2], value.shape[-1])

    def encode_to_latent(self, value):
        self.encoded.append(value.detach().clone())
        return torch.full(
            (value.shape[0], 1, 16, value.shape[-2], value.shape[-1]),
            self.marker,
            device=value.device,
            dtype=value.dtype,
        )


def _rollout(*, raw, start, context, gradient=True):
    score = raw[:, -21:].detach()
    return SerializedRolloutResult(
        score_video=score,
        gradient_score_video=(score.clone().requires_grad_(True) if gradient else None),
        next_state={},
        context_frames=context,
        denoised_timestep_from=1000,
        denoised_timestep_to=0,
        score_start_frame=start,
        new_frames=21 - context,
        supervised_frames=18,
        score_reencode_video=raw,
    )


def test_origin_score_window_does_not_use_temporal_vae_bridge():
    vae = _TraceVAE()
    dummy = SimpleNamespace(num_training_frames=21, vae=vae, dtype=torch.float32)
    raw = torch.randn(1, 21, 16, 1, 1, requires_grad=True)
    rollout = _rollout(raw=raw, start=0, context=0)

    prepared = DMD._prepare_serialized_score_video(
        dummy, rollout, require_generator_graph=True
    )

    torch.testing.assert_close(prepared, raw)
    assert prepared.requires_grad
    assert vae.decoded == []
    assert vae.encoded == []
    mask = DMD._serialized_frame_mask(
        prepared, rollout.context_frames, rollout.supervised_frames
    )
    assert not mask[:, :3].any()
    assert mask[:, 3:].all()


def test_nonorigin_18_new_window_reencodes_boundary_and_preserves_new_gradients():
    vae = _TraceVAE(marker=23.0)
    dummy = SimpleNamespace(num_training_frames=21, vae=vae, dtype=torch.float32)
    # Previous 21 raw latents followed by 18 newly generated latents.
    raw = torch.randn(1, 39, 16, 1, 1, requires_grad=True)
    rollout = _rollout(raw=raw, start=18, context=3)

    prepared = DMD._prepare_serialized_score_video(
        dummy, rollout, require_generator_graph=True
    )

    assert prepared.shape[1] == 21
    assert vae.decoded[0].shape[1] == 19
    assert vae.encoded[0].shape == (1, 3, 1, 1, 1)
    assert torch.equal(prepared[:, :1], torch.full_like(prepared[:, :1], 23.0))
    torch.testing.assert_close(prepared[:, 1:], raw[:, -20:])

    mask = DMD._serialized_frame_mask(prepared, rollout.context_frames)
    assert not mask[:, :3].any()
    assert mask[:, 3:].all()
    prepared[mask].sum().backward()
    # The 18 new latents are the only raw values carrying the generator loss.
    assert torch.count_nonzero(raw.grad[:, :-18]).item() == 0
    assert torch.all(raw.grad[:, -18:] == 1)


def test_nonorigin_21_new_window_still_reencodes_its_first_latent():
    vae = _TraceVAE(marker=31.0)
    dummy = SimpleNamespace(num_training_frames=21, vae=vae, dtype=torch.float32)
    # Previous 21 + new 21. Even without score overlap, the new local window
    # starts inside a temporal VAE stream and cannot reuse a video latent as
    # the score model's special image latent.
    raw = torch.randn(1, 42, 16, 1, 1, requires_grad=True)
    rollout = _rollout(raw=raw, start=21, context=0)

    prepared = DMD._prepare_serialized_score_video(
        dummy, rollout, require_generator_graph=True
    )

    assert prepared.shape[1] == 21
    assert vae.decoded[0].shape[1] == 22
    assert torch.equal(prepared[:, :1], torch.full_like(prepared[:, :1], 31.0))
    torch.testing.assert_close(prepared[:, 1:], raw[:, -20:])
    rollout.supervised_frames = 18
    mask = DMD._serialized_frame_mask(
        prepared, rollout.context_frames, rollout.supervised_frames
    )
    assert not mask[:, :3].any()
    assert mask[:, 3:].all()


def test_prepared_generator_window_is_reused_as_detached_critic_view():
    vae = _TraceVAE()
    dummy = SimpleNamespace(num_training_frames=21, vae=vae, dtype=torch.float32)
    raw = torch.randn(1, 39, 16, 1, 1, requires_grad=True)
    rollout = _rollout(raw=raw, start=18, context=3)

    generator_view = DMD._prepare_serialized_score_video(
        dummy, rollout, require_generator_graph=True
    )
    critic_view = DMD._prepare_serialized_score_video(
        dummy, rollout, require_generator_graph=False
    )

    assert len(vae.decoded) == len(vae.encoded) == 1
    assert generator_view.requires_grad
    assert not critic_view.requires_grad
    torch.testing.assert_close(critic_view, generator_view.detach())


def test_generator_dmd_masks_three_overlap_latents_and_supervises_eighteen_new():
    captured = {}
    video = torch.randn(1, 21, 16, 1, 1, requires_grad=True)
    rollout = SerializedRolloutResult(
        score_video=video.detach(),
        gradient_score_video=video,
        next_state={},
        context_frames=3,
        denoised_timestep_from=750,
        denoised_timestep_to=500,
        score_start_frame=18,
        new_frames=18,
        supervised_frames=18,
        prepared_score_video=video,
    )
    dummy = SimpleNamespace()
    dummy._prepare_serialized_score_video = (
        lambda _rollout, require_generator_graph: video
        if require_generator_graph else video.detach()
    )
    dummy._serialized_frame_mask = DMD._serialized_frame_mask

    def distribution_loss(**kwargs):
        captured.update(kwargs)
        return kwargs["image_or_video"].sum() * 0.0, {
            "dmdtrain_gradient_norm": torch.tensor(0.0)
        }

    dummy.compute_distribution_matching_loss = distribution_loss
    loss, metrics = DMD.serialized_generator_loss(
        dummy,
        rollout,
        conditional_dict={"prompt_embeds": torch.zeros(1, 1, 1)},
        unconditional_dict={"prompt_embeds": torch.zeros(1, 1, 1)},
    )

    mask = captured["gradient_mask"]
    assert not mask[:, :3].any()
    assert mask[:, 3:].all()
    assert int(mask[:, :, 0, 0, 0].sum()) == 18
    assert metrics["score_window_frames"] == 21
    assert metrics["score_context_frames"] == 3
    assert loss.requires_grad


def test_serialized_critic_converts_short_stage_x0_head_back_to_flow(monkeypatch):
    calls = {}
    dummy = SimpleNamespace(
        min_score_timestep=0,
        num_train_timestep=1000,
        num_frame_per_block=3,
        timestep_shift=1.0,
        min_step=20,
        max_step=980,
        scheduler=_HalfSigmaScheduler(),
        args=SimpleNamespace(denoising_loss_type="flow"),
    )
    dummy._get_timestep = lambda *_args, **_kwargs: torch.full((1, 21), 500.0)
    dummy._serialized_frame_mask = DMD._serialized_frame_mask
    dummy._prepare_serialized_score_video = (
        lambda rollout, require_generator_graph: rollout.score_video.detach()
    )
    # The first output is deliberately absurd raw flow. The inherited critic
    # contract must use the wrapper's second (x0) output instead.
    dummy.fake_score = lambda **_kwargs: (
        torch.full((1, 21, 16, 1, 1), 123.0),
        torch.full((1, 21, 16, 1, 1), 7.0),
    )
    monkeypatch.setattr(torch, "randn_like", lambda value: torch.ones_like(value))

    def convert(*, scheduler, x0_pred, xt, timestep):
        calls["scheduler"] = scheduler
        calls["x0"] = x0_pred.detach().clone()
        calls["xt"] = xt.detach().clone()
        calls["timestep"] = timestep.detach().clone()
        # generated=0 and sampled noise=1, so the exact flow target is 1.
        return torch.ones_like(x0_pred)

    monkeypatch.setattr(
        WanDiffusionWrapper, "_convert_x0_to_flow_pred", staticmethod(convert)
    )
    rollout = SerializedRolloutResult(
        score_video=torch.zeros(1, 21, 16, 1, 1),
        gradient_score_video=None,
        next_state={},
        context_frames=3,
        denoised_timestep_from=0,
        denoised_timestep_to=0,
        new_frames=18,
        supervised_frames=18,
    )

    loss, metrics = DMD.serialized_critic_loss(
        dummy, rollout, conditional_dict={"prompt_embeds": torch.zeros(1, 1, 1)}
    )

    assert torch.equal(loss, torch.zeros_like(loss))
    assert torch.all(calls["x0"] == 7.0)
    assert calls["scheduler"] is dummy.scheduler
    assert metrics["score_window_frames"] == 21
    assert metrics["score_context_frames"] == 3
