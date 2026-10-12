from types import MethodType, SimpleNamespace

import pytest
import torch

from model.dmd import DMD
from pipeline.memory_self_gradient_forcing import (
    MemorySelfGradientForcingTrainingPipeline,
)
from utils.loss import FlowPredLoss
from utils.wan_wrapper import WanDiffusionWrapper


class _TinyScheduler:
    """Two-point flow schedule sufficient for pipeline and loss tests."""

    def __init__(self):
        self.timesteps = torch.tensor([100.0, 0.0])
        self.sigmas = torch.tensor([0.5, 0.1])
        self.alphas_cumprod = None

    def add_noise(self, clean, noise, timestep):
        ids = torch.argmin(
            (self.timesteps.to(timestep.device).unsqueeze(0) - timestep.unsqueeze(1)).abs(),
            dim=1,
        )
        sigma = self.sigmas.to(clean.device)[ids].reshape(-1, 1, 1, 1)
        return (1.0 - sigma) * clean + sigma * noise


class _RecordingMemoryGenerator(torch.nn.Module):
    """Small functional stand-in for the FSDP-wrapped causal Wan generator."""

    def __init__(self):
        super().__init__()
        self.memory_init = torch.nn.Parameter(torch.zeros(2, 4))
        self.gain = torch.nn.Parameter(torch.tensor(0.1))
        self.calls = []

    @staticmethod
    def _append_cache(cache, start):
        prior = () if isinstance(cache, list) else cache
        return (*prior, int(start))

    def forward(
        self,
        *,
        initialize_memory=False,
        batch_size=None,
        memory_chunk_forward=False,
        noisy_image_or_video=None,
        timestep=None,
        memory_hist=None,
        memory_live=None,
        read_cache=None,
        write_cache=None,
        current_start=0,
        update_cache=False,
        **_kwargs,
    ):
        if initialize_memory:
            return self.memory_init.unsqueeze(0).expand(batch_size, -1, -1)
        assert memory_chunk_forward
        self.calls.append(
            {
                "grad": torch.is_grad_enabled(),
                "frames": int(noisy_image_or_video.shape[1]),
                "start": int(current_start),
                "update_cache": bool(update_cache),
                "has_live": memory_live is not None,
                "timestep": timestep.detach().clone(),
                "memory_hist": memory_hist.detach().clone(),
                "read_cache": read_cache,
                "write_cache": write_cache,
            }
        )

        # Make both the video output and recurrent write differentiable.  The
        # small memory term also verifies that block 2 can backpropagate through
        # block 1's effective memory commit during Pass 2.
        pred_x0 = (
            noisy_image_or_video
            + self.gain
            + memory_hist.mean(dim=(1, 2)).view(-1, 1, 1, 1, 1) * 0.01
        )
        memory_x0 = None
        if memory_live is not None:
            memory_x0 = memory_hist + self.gain * float(current_start)

        next_read = read_cache
        next_write = write_cache
        if update_cache:
            next_read = self._append_cache(read_cache, current_start)
            next_write = self._append_cache(write_cache, current_start)
        return {
            "pred_x0": pred_x0,
            "memory_x0": memory_x0,
            "read_cache": next_read,
            "write_cache": next_write,
        }


def _i2v_pipeline(generator):
    return MemorySelfGradientForcingTrainingPipeline(
        denoising_step_list=[100],
        scheduler=_TinyScheduler(),
        generator=generator,
        num_frame_per_block=3,
        num_max_frames=9,
        same_step_across_blocks=True,
        last_step_only=True,
        per_rank_exit_step=True,
        num_transformer_blocks=1,
    )


def test_i2v_rollout_replaces_frame0_inside_first_three_frame_chunk():
    generator = _RecordingMemoryGenerator()
    pipeline = _i2v_pipeline(generator)
    noise = torch.zeros(1, 9, 16, 2, 2)
    frame0 = torch.full((1, 1, 16, 2, 2), 7.0, requires_grad=True)

    video, _, _ = pipeline.inference_with_trajectory(
        noise=noise,
        initial_latent=frame0,
        with_grad=True,
        prompt_embeds=torch.zeros(1, 1, 4),
    )

    # The externally supplied frame replaces output frame0 exactly; noise only
    # supplies all rows except the replaced row 0.
    assert video.shape == (1, 9, 16, 2, 2)
    torch.testing.assert_close(video[:, :1], frame0.detach(), rtol=0, atol=0)

    pass1 = [call for call in generator.calls if not call["grad"]]
    pass2 = [call for call in generator.calls if call["grad"]]
    for phase in (pass1, pass2):
        # Structural attention mask: frame0 is encoded alone at t=0 before any
        # target K/V exists, then targets start at positions 1,3,6.
        anchor = phase[0]
        assert anchor["frames"] == 1
        assert anchor["start"] == 0
        assert anchor["update_cache"]
        assert not anchor["has_live"]
        assert torch.count_nonzero(anchor["timestep"]) == 0

        denoise_calls = [call for call in phase if call["has_live"]]
        assert [call["frames"] for call in denoise_calls] == [2, 3, 3]
        assert [call["start"] for call in denoise_calls] == [1, 3, 6]
        # The first generated target sees a cache that already contains frame0.
        assert denoise_calls[0]["read_cache"] == (0,)
        assert denoise_calls[0]["write_cache"] == (0,)

        # The anchor and generated block 0 do not commit recurrent memory.
        # Block 1 (start=3) still reads M_init; block 2 reads block 1's write.
        torch.testing.assert_close(
            denoise_calls[1]["memory_hist"], torch.zeros_like(denoise_calls[1]["memory_hist"])
        )
        torch.testing.assert_close(
            denoise_calls[2]["memory_hist"],
            torch.full_like(denoise_calls[2]["memory_hist"], 0.3),
        )

    video.sum().backward()
    # Re-encoding frame0 trains model K/V paths, never the user-supplied latent.
    assert frame0.grad is None
    assert generator.gain.grad is not None
    assert generator.gain.grad.abs() > 0


def test_i2v_rollout_requires_exactly_one_matching_clean_latent_frame():
    pipeline = _i2v_pipeline(_RecordingMemoryGenerator())
    noise = torch.zeros(1, 3, 16, 2, 2)
    with pytest.raises(ValueError, match="one clean Wan latent frame"):
        pipeline.inference_with_trajectory(
            noise=noise,
            initial_latent=torch.zeros(1, 3, 16, 2, 2),
            with_grad=False,
            prompt_embeds=torch.zeros(1, 1, 4),
        )


def test_flow_loss_mask_removes_frame0_value_and_gradient():
    clean = torch.zeros(4, 1, 1, 1)
    noise = torch.zeros_like(clean)
    flow_pred = torch.tensor([100.0, 2.0, 2.0, 2.0]).reshape_as(clean).requires_grad_()
    mask = torch.ones_like(clean, dtype=torch.bool)
    mask[:1] = False

    loss = FlowPredLoss()(
        x=clean,
        x_pred=clean,
        noise=noise,
        noise_pred=None,
        alphas_cumprod=None,
        timestep=torch.zeros(4),
        flow_pred=flow_pred,
        loss_mask=mask,
    )
    torch.testing.assert_close(loss, torch.tensor(4.0))
    loss.backward()
    torch.testing.assert_close(flow_pred.grad[:1], torch.zeros_like(flow_pred.grad[:1]))
    assert torch.count_nonzero(flow_pred.grad[1:]) == 3


class _FakeBidirectionalWan(torch.nn.Module):
    patch_size = (1, 2, 2)

    def __init__(self):
        super().__init__()
        self.seen_timestep = None
        self.seen_seq_len = None

    def forward(self, video, *, t, context, seq_len, **_kwargs):
        self.seen_timestep = t.detach().clone()
        self.seen_seq_len = int(seq_len)
        return torch.ones_like(video)


def test_bidirectional_score_accepts_replaced_frame0_and_uses_target_timestep():
    wrapper = WanDiffusionWrapper.__new__(WanDiffusionWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = _FakeBidirectionalWan()
    wrapper.uniform_timestep = True
    wrapper.seq_len = 8
    wrapper.scheduler = _TinyScheduler()

    video = torch.randn(2, 21, 1, 4, 6)
    timestep = torch.full((2, 21), 100.0)
    timestep[:, 0] = 0
    flow, pred_x0 = wrapper(
        noisy_image_or_video=video,
        conditional_dict={"prompt_embeds": torch.zeros(2, 1, 4)},
        timestep=timestep,
    )

    assert flow.shape == video.shape
    assert pred_x0.shape == video.shape
    torch.testing.assert_close(wrapper.model.seen_timestep, torch.full((2,), 100.0))
    assert wrapper.model.seen_seq_len == 21 * 2 * 3
    # Even though the score model uses the generated-frame AdaLN timestep, the
    # conversion preserves the fixed t=0 conditioning row exactly.
    torch.testing.assert_close(pred_x0[:, :1], video[:, :1], rtol=0, atol=0)


class _ConstantScore(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = float(value)

    def forward(self, *, noisy_image_or_video, **_kwargs):
        pred = torch.full_like(noisy_image_or_video, self.value)
        return torch.zeros_like(pred), pred


def test_dmd_normalizer_excludes_fixed_i2v_frame0():
    dmd = DMD.__new__(DMD)
    torch.nn.Module.__init__(dmd)
    dmd.fake_score = _ConstantScore(1.0)
    dmd.real_score = _ConstantScore(0.0)
    dmd.fake_guidance_scale = 0.0
    dmd.real_guidance_scale = 0.0

    estimated = torch.full((1, 4, 1, 1, 1), 2.0)
    estimated[:, :1] = 1000.0
    mask = torch.ones_like(estimated, dtype=torch.bool)
    mask[:, :1] = False
    grad, _ = dmd._compute_kl_grad(
        noisy_image_or_video=torch.zeros_like(estimated),
        estimated_clean_image_or_video=estimated,
        timestep=torch.tensor([[0.0, 100.0, 100.0, 100.0]]),
        conditional_dict={},
        unconditional_dict={},
        normalization_mask=mask,
    )

    # fake-real = 1 and the generated-frame-only |x-real| normalizer is 2.
    # If frame0 leaked into normalization this would be close to 0.004 instead.
    torch.testing.assert_close(grad, torch.full_like(grad, 0.5))


class _PerFrameCritic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.x0 = torch.nn.Parameter(torch.tensor([20.0, 1.0, 1.0, 1.0]))
        self.seen_video = None
        self.seen_timestep = None

    def forward(self, *, noisy_image_or_video, timestep, **_kwargs):
        self.seen_video = noisy_image_or_video.detach().clone()
        self.seen_timestep = timestep.detach().clone()
        pred = self.x0.view(1, 4, 1, 1, 1).expand_as(noisy_image_or_video)
        return torch.zeros_like(pred), pred


def test_critic_regression_keeps_frame0_clean_and_masks_its_parameter_gradient():
    dmd = DMD.__new__(DMD)
    torch.nn.Module.__init__(dmd)
    critic = _PerFrameCritic()
    dmd.fake_score = critic
    dmd.scheduler = _TinyScheduler()
    dmd.args = SimpleNamespace(denoising_loss_type="flow")
    dmd.denoising_loss_func = FlowPredLoss()
    dmd.ts_schedule = False
    dmd.ts_schedule_max = False
    dmd.min_score_timestep = 0
    dmd.num_train_timestep = 1000
    dmd.timestep_shift = 1.0
    dmd.min_step = 0
    dmd.max_step = 1000
    dmd.num_frame_per_block = 3

    generated = torch.tensor([3.0, 0.0, 0.0, 0.0]).view(1, 4, 1, 1, 1)
    mask = torch.ones_like(generated, dtype=torch.bool)
    mask[:, :1] = False

    def _run_generator(_self, **_kwargs):
        return generated, mask, 0, 0

    def _get_timestep(_self, _lo, _hi, batch, frames, _block, uniform_timestep):
        assert uniform_timestep
        return torch.full((batch, frames), 100.0)

    dmd._run_generator = MethodType(_run_generator, dmd)
    dmd._get_timestep = MethodType(_get_timestep, dmd)
    loss, _ = dmd.critic_loss(
        image_or_video_shape=[1, 3, 1, 1, 1],
        conditional_dict={},
        unconditional_dict={},
        clean_latent=torch.empty(0),
        initial_latent=generated[:, :1],
    )

    assert torch.isfinite(loss)
    assert critic.seen_video.shape[1] == 4
    torch.testing.assert_close(critic.seen_video[:, :1], generated[:, :1], rtol=0, atol=0)
    assert critic.seen_timestep[0, 0] == 0
    assert torch.all(critic.seen_timestep[:, 1:] == 100)
    loss.backward()
    torch.testing.assert_close(critic.x0.grad[:1], torch.zeros_like(critic.x0.grad[:1]))
    assert torch.count_nonzero(critic.x0.grad[1:]) == 3
