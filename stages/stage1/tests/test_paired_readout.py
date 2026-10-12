"""Paired readout, optimizer isolation, and train/inference layout regressions."""
from types import SimpleNamespace

import pytest
import torch

from pipeline.memory_causal_inference import MemoryCausalInferencePipeline
from test_i2v_memory_pipeline import _RecordingMemoryGenerator, _i2v_pipeline
from trainer.memory_distillation import Trainer


class _ProbeGenerator(_RecordingMemoryGenerator):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor(0.7))
        self.read = torch.nn.Parameter(torch.tensor(0.8))
        self.probes = []

    def forward(self, *, memory_readout_forward=False, **kwargs):
        if not memory_readout_forward:
            return super().forward(**kwargs)
        # Probe may not read any video cache, target prompt or same-step writer.
        assert "read_cache" not in kwargs and "write_cache" not in kwargs
        assert "memory_live" not in kwargs
        assert kwargs["conditional_dict"]["prompt_embeds"].count_nonzero() == 0
        assert kwargs["memory_conditional_dict"]["prompt_embeds"].count_nonzero() > 0
        memory = kwargs["memory_hist"]
        self.probes.append(memory)
        video = kwargs["noisy_image_or_video"]
        flow = self.base * video + self.read * memory.mean().view(1, 1, 1, 1, 1)
        return {"flow_pred": flow, "pred_x0": video - 0.5 * flow}

    def initial_memory(self, batch, device, dtype):
        return self.memory_init.unsqueeze(0).expand(batch, -1, -1).to(device, dtype)

    def memory_chunk(self, **kwargs):
        return self(memory_chunk_forward=True, **kwargs)


def _readout_arguments(frames=15):
    return dict(
        noise=torch.zeros(1, frames, 16, 2, 2),
        conditional_dict={"prompt_embeds": torch.ones(1, 1, 4)},
        empty_conditional_dict={"prompt_embeds": torch.zeros(1, 1, 4)},
        targets=[torch.ones(1, 1, 16, 2, width) for width in (2, 4, 6)],
        sigma=torch.tensor([0.49]),
        initial_latent=torch.full((1, 1, 16, 2, 2), 7.0, requires_grad=True),
    )


def test_probes_follow_first_commit_and_backpropagate_into_writer_and_init():
    generator = _ProbeGenerator()
    pipeline = _i2v_pipeline(generator)
    args = _readout_arguments()
    loss, metrics = pipeline.readout_loss(**args)
    assert len(generator.probes) == 3
    # Incoming histories for chunks 2/3/4 contain writes at starts 3/6/9.
    for actual, value in zip(generator.probes, (0.3, 0.9, 1.8)):
        torch.testing.assert_close(actual, torch.full_like(actual, value))
        assert actual.requires_grad
    loss.backward()
    assert generator.gain.grad.abs() > 0
    assert generator.memory_init.grad.abs().sum() > 0
    assert args["initial_latent"].grad is None
    assert metrics["readout_num_probes"] == 3
    # Input corruption and flow->x0 use the same nearest scheduler grid point.
    assert metrics["readout_t"] == 0.5


def test_readout_rejects_unpaired_or_unschedulable_targets():
    pipeline = _i2v_pipeline(_ProbeGenerator())
    args = _readout_arguments()
    args["initial_latent"] = None
    with pytest.raises(ValueError, match="clean ConsisID first frame"):
        pipeline.readout_loss(**args)
    args = _readout_arguments(frames=9)
    with pytest.raises(ValueError, match="probe capacity"):
        pipeline.readout_loss(**args)


def test_scalar_sigma_expands_to_all_samples_before_scheduler_quantization():
    pipeline = _i2v_pipeline(_ProbeGenerator())
    args = _readout_arguments()
    for name in ("noise", "initial_latent"):
        args[name] = args[name].expand(2, -1, -1, -1, -1)
    args["targets"] = [x.expand(2, -1, -1, -1, -1) for x in args["targets"]]
    args["sigma"] = torch.tensor(0.49)
    loss, metrics = pipeline.readout_loss(**args)
    assert torch.isfinite(loss)
    assert metrics["readout_t"] == 0.5


def test_real_readout_optimizer_keeps_base_and_read_bitwise_unchanged(monkeypatch):
    generator = _ProbeGenerator()
    pipeline = _i2v_pipeline(generator)
    args = _readout_arguments()
    monkeypatch.setattr("trainer.memory_distillation.dist.broadcast", lambda *_a, **_k: None)
    trainer = Trainer.__new__(Trainer)
    trainer.device = torch.device("cpu")
    trainer.dtype = torch.float32
    trainer.config = SimpleNamespace(
        readout_min_sigma=0.49, readout_max_sigma=0.49,
        readout_loss_weight=0.2, max_grad_norm_generator=1.0,
    )
    trainer._shape = lambda batch: list(args["noise"].shape)
    trainer._readout_condition = lambda batch: args["conditional_dict"]
    trainer._empty = lambda batch: args["empty_conditional_dict"]
    trainer.readout_dataloader = iter([dict(
        first_frame_latent=args["initial_latent"], readout_targets=args["targets"],
    )])

    def readout_loss(image_or_video_shape, **kwargs):
        return pipeline.readout_loss(noise=args["noise"], **kwargs)

    trainer.model = SimpleNamespace(generator=generator, readout_loss=readout_loss)
    trainer._generator_named_parameters = list(generator.named_parameters())
    allowed = [generator.gain, generator.memory_init]
    trainer._readout_parameter_ids = {id(parameter) for parameter in allowed}
    trainer.generator_optimizer = torch.optim.AdamW(generator.parameters(), lr=0.01)
    trainer.readout_optimizer = torch.optim.AdamW(allowed, lr=0.01, weight_decay=0)
    before = {name: p.detach().clone() for name, p in generator.named_parameters()}
    # Simulate residual gradients from the preceding independent DMD update.
    for parameter in generator.parameters():
        parameter.grad = torch.ones_like(parameter)
    metrics = trainer._readout_update()
    for name in ("base", "read"):
        parameter = getattr(generator, name)
        assert torch.equal(parameter, before[name])
        assert parameter.grad is None
    for name in ("gain", "memory_init"):
        assert not torch.equal(getattr(generator, name), before[name])
    assert metrics["readout_grad_norm"] > 0


@pytest.mark.parametrize("conditioned", [False, True])
def test_pass1_pass2_and_inference_have_identical_replacement_boundaries(conditioned):
    generator = _ProbeGenerator()
    pipeline = _i2v_pipeline(generator)
    args = _readout_arguments(frames=9)
    frame0 = args["initial_latent"] if conditioned else None
    expected, _, _ = pipeline.inference_with_trajectory(
        noise=args["noise"], initial_latent=frame0,
        with_grad=True, **args["conditional_dict"],
    )
    inference = MemoryCausalInferencePipeline.__new__(MemoryCausalInferencePipeline)
    torch.nn.Module.__init__(inference)
    inference.generator = generator
    inference.scheduler = pipeline.scheduler
    inference.steps = torch.tensor([100])
    inference.block_size = 3
    inference.context_noise = 0
    inference.num_layers = 1
    inference._configure_video_rope = lambda *a, **kw: None
    inference.vae = SimpleNamespace(decode_to_pixel=lambda latent: latent)
    _, actual = inference.inference(
        noise=args["noise"], conditional_dict=args["conditional_dict"],
        initial_latent=frame0, return_latents=True,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape[1] == 9
