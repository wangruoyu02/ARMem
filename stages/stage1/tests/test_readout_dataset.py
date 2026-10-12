import pytest
import torch

from utils.dataset import ReadoutPtFeatureDataset, readout_pt_collate


def _latent(channels=16, value=0, height=4, width=6):
    return torch.full((channels, 1, height, width), value, dtype=torch.bfloat16)


def _wan_metadata():
    return {
        "schema_version": "consisid_wan_v1",
        "vae_family": "Wan2.1_VAE",
        "latent_layout": "C,F,H,W",
        "vae_spatial_stride": 8,
        "transformer_patch_size": [1, 2, 2],
        "pixel_alignment": 16,
    }


def _write_cache(path, *, channels=16, include_prompt=True):
    blob = {
        **_wan_metadata(),
        "first_frame_latent": _latent(channels=channels),
        "target_frame_latents": {
            "person": [
                {"latent": _latent(channels, 1), "fid": 10},
                {"latent": _latent(channels, 2), "fid": 20},
            ],
            "head": [
                {"latent": _latent(channels, 3, 2, 4), "fid": 30},
                {"latent": _latent(channels, 4, 2, 4), "fid": 40},
            ],
            "face": [{"latent": _latent(channels, 5, 2, 2), "fid": 50}],
        },
        "fps": 16,
    }
    if include_prompt:
        blob["prompt"] = "a subject walking through a garden"
    torch.save(blob, path)


def test_samples_multiple_regions_without_replacement_and_collates(tmp_path):
    _write_cache(tmp_path / "sample.pt")
    torch.manual_seed(123)
    sample = ReadoutPtFeatureDataset(
        tmp_path,
        target_regions=["person", "head"],
        num_probes=3,
    )[0]

    assert sample["first_frame_latent"].shape == (16, 1, 4, 6)
    assert sample["first_frame_latent"].dtype == torch.float32
    assert len(sample["readout_probes"]) == 3
    assert len({probe["fid"] for probe in sample["readout_probes"]}) == 3
    assert {probe["region"] for probe in sample["readout_probes"]} <= {"person", "head"}

    batch = readout_pt_collate([sample])
    assert batch["first_frame_latent"].shape == (1, 1, 16, 4, 6)
    assert len(batch["readout_targets"]) == 3
    assert all(target.shape[1:3] == (1, 16) for target in batch["readout_targets"])
    assert batch["prompts"] == ["a subject walking through a garden"]


def test_comma_separated_regions_and_raw_tensor_candidates(tmp_path):
    cache = {
        **_wan_metadata(),
        "first_frame_latent": _latent(),
        "target_frame_latents": {
            "person": [_latent(value=1)],
            "head": [_latent(value=2)],
        },
        "caption": "portrait",
    }
    torch.save(cache, tmp_path / "sample.pt")
    sample = ReadoutPtFeatureDataset(
        tmp_path, target_regions="person,head", num_probes=2
    )[0]
    assert {probe["region"] for probe in sample["readout_probes"]} == {"person", "head"}


def test_rejects_ltx_128_channel_cache_with_actionable_error(tmp_path):
    _write_cache(tmp_path / "ltx.pt", channels=128)
    dataset = ReadoutPtFeatureDataset(tmp_path, num_probes=1)
    with pytest.raises(RuntimeError, match="LTX latent cache.*Wan-VAE cache"):
        dataset[0]


def test_rejects_128_channel_target_even_when_first_frame_is_wan(tmp_path):
    cache = {
        **_wan_metadata(),
        "first_frame_latent": _latent(channels=16),
        "target_frame_latents": {
            "person": [{"latent": _latent(channels=128), "fid": 4}],
        },
        "prompt": "subject",
    }
    torch.save(cache, tmp_path / "mixed.pt")
    with pytest.raises(RuntimeError, match="person target latent has 128 channels.*LTX"):
        ReadoutPtFeatureDataset(tmp_path)[0]


def test_num_probes_cannot_exceed_pool_for_without_replacement_sampling(tmp_path):
    _write_cache(tmp_path / "sample.pt")
    dataset = ReadoutPtFeatureDataset(
        tmp_path, target_regions=["face"], num_probes=2
    )
    with pytest.raises(RuntimeError, match="without replacement.*only 1"):
        dataset[0]


def test_rejects_spatial_shape_not_divisible_by_wan_patch(tmp_path):
    cache = {
        **_wan_metadata(),
        "first_frame_latent": _latent(),
        "target_frame_latents": {
            "person": [{"latent": _latent(width=5), "fid": 4}],
        },
        "prompt": "subject",
    }
    torch.save(cache, tmp_path / "odd.pt")
    with pytest.raises(RuntimeError, match=r"patch_size=\(1,2,2\).*positive even"):
        ReadoutPtFeatureDataset(tmp_path)[0]


def test_rejects_non_finite_target_latent(tmp_path):
    cache = {
        **_wan_metadata(),
        "first_frame_latent": _latent(),
        "target_frame_latents": {
            "person": [{"latent": _latent(value=float("nan")), "fid": 4}],
        },
        "prompt": "subject",
    }
    torch.save(cache, tmp_path / "nan.pt")
    with pytest.raises(RuntimeError, match="contains NaN or Inf"):
        ReadoutPtFeatureDataset(tmp_path)[0]


def test_rejects_target_pixel_latent_geometry_mismatch(tmp_path):
    cache = {
        **_wan_metadata(),
        "first_frame_latent": _latent(),
        "target_frame_latents": {
            "person": [
                {"latent": _latent(value=1), "fid": 4, "px_h": 48, "px_w": 48}
            ],
        },
        "prompt": "subject",
    }
    torch.save(cache, tmp_path / "bad_geometry.pt")
    with pytest.raises(RuntimeError, match="does not match Wan VAE latent geometry"):
        ReadoutPtFeatureDataset(tmp_path)[0]


def test_accepts_precomputed_context_when_prompt_string_is_absent(tmp_path):
    _write_cache(tmp_path / "sample.pt", include_prompt=False)
    blob = torch.load(tmp_path / "sample.pt", weights_only=True)
    blob["video_prompt_context"] = torch.ones(5, 4096, dtype=torch.bfloat16)
    blob["prompt_attention_mask"] = torch.tensor([1, 1, 1, 0, 0], dtype=torch.bool)
    torch.save(blob, tmp_path / "sample.pt")

    sample = ReadoutPtFeatureDataset(tmp_path)[0]
    batch = readout_pt_collate([sample])
    assert "prompts" not in batch
    assert batch["video_prompt_context"].shape == (1, 5, 4096)
    assert batch["prompt_attention_mask"].dtype == torch.bool


def test_rejects_arbitrary_16_channel_cache_without_wan_metadata(tmp_path):
    cache = {
        "first_frame_latent": _latent(),
        "target_frame_latents": {"person": [_latent(value=1)]},
        "prompt": "subject",
    }
    torch.save(cache, tmp_path / "unknown.pt")
    with pytest.raises(RuntimeError, match="incompatible Wan readout cache metadata"):
        ReadoutPtFeatureDataset(tmp_path)[0]


def test_legacy_metadata_escape_hatch_is_explicit(tmp_path):
    cache = {
        "first_frame_latent": _latent(),
        "target_frame_latents": {"person": [_latent(value=1)]},
        "prompt": "subject",
    }
    torch.save(cache, tmp_path / "legacy.pt")
    sample = ReadoutPtFeatureDataset(
        tmp_path,
        allow_legacy_wan_cache=True,
    )[0]
    assert sample["first_frame_latent"].shape == (16, 1, 4, 6)
