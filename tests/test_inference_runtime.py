from types import SimpleNamespace

import pytest
import torch

from inference import initialize_inference_device, timed_phase


@pytest.mark.parametrize("world_size", [1, 2])
def test_nccl_is_only_initialized_for_multiple_gpus(monkeypatch, world_size):
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    selected, calls = [], []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(set_device=selected.append), device=torch.device,
    )
    fake_dist = SimpleNamespace(init_process_group=lambda *a, **k: calls.append((a, k)))
    device = initialize_inference_device(fake_torch, fake_dist)
    assert selected == [1] and device == torch.device("cuda", 1)
    assert calls == ([] if world_size == 1 else [(('nccl',), {"device_id": device})])


def test_gpu_phase_timer_waits_for_actual_work(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    timings = {}
    with timed_phase(timings, "denoise_seconds", torch.device("cuda", 0)):
        events.append("work")
    assert events == ["sync", "work", "sync"]
    assert timings["denoise_seconds"] >= 0


def test_cpu_phase_timer_does_not_touch_cuda(monkeypatch):
    def forbidden(*args):
        raise AssertionError("CPU timer must not synchronize CUDA")
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    timings = {}
    with pytest.raises(RuntimeError, match="failed"):
        with timed_phase(timings, "phase", torch.device("cpu")):
            raise RuntimeError("failed")
    assert timings["phase"] >= 0
