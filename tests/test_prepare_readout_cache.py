from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path

from PIL import Image
import pytest

from scripts.prepare_readout_cache import ROOT, encode_sample, main, prepare_image, read_manifest


def manifest(tmp_path):
    for name, size in (("anchor.png", (80, 48)), ("person.png", (32, 48)), ("head.png", (32, 32))):
        Image.new("RGB", size, "black").save(tmp_path / name)
    value = {"samples": [{
        "id": "subject_01", "prompt": "A person walking.", "fps": 16,
        "first_frame": "anchor.png",
        "targets": {
            "person": [{"image": "person.png", "fid": 10}, {"image": "person.png", "fid": 20}],
            "head": [{"image": "head.png", "fid": 10}],
        },
    }]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(value))
    return path, value


def test_relative_image_paths_anchor_fit_and_target_geometry(tmp_path):
    path, value = manifest(tmp_path)
    value["samples"][0]["targets"]["head"][0].update(width=16, height=16)
    path.write_text(json.dumps(value))
    sample = read_manifest(path, width=64, height=48)[0]
    assert sample.first_frame.path == tmp_path / "anchor.png"
    assert prepare_image(sample.first_frame).size == (64, 48)
    assert prepare_image(sample.targets["head"][0]).size == (16, 16)
    assert sample.targets["person"][0].width == 32


@pytest.mark.parametrize("mutation,error", [
    (lambda s: s.update(id="../escape"), "safe filename"),
    (lambda s: s.update(fps=float("nan")), "finite and positive"),
    (lambda s: s["targets"].pop("head"), "person and head"),
    (lambda s: s["targets"]["person"][0].update(fid=-1), "nonnegative integer"),
    (lambda s: s["targets"]["person"][0].update(width=31, height=32), "multiple of 16"),
    (lambda s: s["targets"]["person"][0].update(width=32), "both width and height"),
    (lambda s: s["targets"]["person"].pop(), "at least 3"),
    (lambda s: s["targets"]["person"][1].update(fid=10), "duplicate person"),
])
def test_bad_manifest_fails_before_encoding(tmp_path, mutation, error):
    path, value = manifest(tmp_path)
    mutation(value["samples"][0])
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match=error):
        read_manifest(path)


def test_duplicate_ids_and_missing_images(tmp_path):
    path, value = manifest(tmp_path)
    value["samples"].append(value["samples"][0])
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Duplicate sample id"):
        read_manifest(path)
    value["samples"].pop()
    value["samples"][0]["first_frame"] = "missing.png"
    path.write_text(json.dumps(value))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read_manifest(path)


def test_generated_payload_loads_through_actual_stage1_dataset(tmp_path):
    """Verify layout/normalization/schema independently of unavailable Wan weights."""
    import torch

    path, _ = manifest(tmp_path)
    sample = read_manifest(path, width=64, height=48)[0]

    class FakeVAE:
        def encode_to_latent(self, pixels):
            assert pixels.shape[:3] == (1, 3, 1)
            assert bool((pixels == -1).all())  # black RGB must normalize to -1
            height, width = pixels.shape[-2:]
            return torch.zeros(1, 1, 16, height // 8, width // 8)

    payload = encode_sample(sample, FakeVAE(), device="cpu", dtype=torch.float32)
    cached = tmp_path / "sample.pt"
    torch.save(payload, cached)
    spec = importlib.util.spec_from_file_location(
        "_stage1_readout_cache_dataset", ROOT / "stages/stage1/utils/dataset.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.ReadoutPtFeatureDataset(cached, target_regions=["person", "head"], num_probes=3)
    loaded = dataset[0]
    assert loaded["first_frame_latent"].shape == (16, 1, 6, 8)
    assert loaded["prompts"] == sample.prompt
    assert {probe["region"] for probe in loaded["readout_probes"]} == {"person", "head"}
    batch = module.readout_pt_collate([loaded])
    assert batch["first_frame_latent"].shape == (1, 1, 16, 6, 8)
    assert all(target.shape[1:3] == (1, 16) for target in batch["readout_targets"])


def test_encoder_rejects_wrong_geometry(tmp_path):
    import torch

    path, _ = manifest(tmp_path)
    sample = read_manifest(path, width=64, height=48)[0]

    class BrokenVAE:
        def encode_to_latent(self, pixels):
            return torch.zeros(1, 16, 1, 6, 8)  # Wrong wrapper output ordering.

    with pytest.raises(ValueError, match="invalid latents"):
        encode_sample(sample, BrokenVAE(), device="cpu", dtype=torch.float32)
