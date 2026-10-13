"""Encode user-selected images/crops into Stage 1 Wan readout cache files."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {
    "schema_version": "consisid_wan_v1",
    "vae_family": "Wan2.1_VAE",
    "latent_layout": "C,F,H,W",
    "vae_spatial_stride": 8,
    "transformer_patch_size": [1, 2, 2],
    "pixel_alignment": 16,
}


@dataclass(frozen=True)
class ImageSpec:
    path: Path
    width: int
    height: int
    fid: int = 0


@dataclass(frozen=True)
class SampleSpec:
    name: str
    prompt: str
    fps: float
    first_frame: ImageSpec
    targets: dict[str, tuple[ImageSpec, ...]]


def _dimension(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value % 16:
        raise ValueError(f"{label} must be a positive integer multiple of 16")
    return value


def prepare_image(spec: ImageSpec) -> Image.Image:
    """Use EXIF-oriented RGB pixels, preserving aspect ratio via center crop."""
    with Image.open(spec.path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.load()
        if image.size != (spec.width, spec.height):
            image = ImageOps.fit(
                image, (spec.width, spec.height), method=Image.Resampling.LANCZOS,
            )
        return image.copy()


def _image_spec(value, base: Path, *, label: str, size=None, target=False) -> ImageSpec:
    if isinstance(value, str) and not target:
        value = {"image": value}
    if not isinstance(value, dict) or not isinstance(value.get("image"), str):
        raise ValueError(f"{label} must contain an image path")
    allowed = {"image", "width", "height", "fid"} if target else {"image"}
    if set(value) - allowed:
        raise ValueError(f"{label} contains unknown fields: {sorted(set(value) - allowed)}")
    path = Path(value["image"]).expanduser()
    path = (base / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label}: image does not exist: {path}")
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image.load()
        original_size = image.size
    if target:
        if ("width" in value) != ("height" in value):
            raise ValueError(f"{label} must specify both width and height")
        size = (value.get("width", original_size[0]), value.get("height", original_size[1]))
        fid = value.get("fid")
        if isinstance(fid, bool) or not isinstance(fid, int) or fid < 0:
            raise ValueError(f"{label}.fid must be a nonnegative integer source-frame index")
    else:
        fid = 0
    width, height = size
    return ImageSpec(path, _dimension(width, f"{label}.width"),
                     _dimension(height, f"{label}.height"), fid)


def read_manifest(path: Path, *, width=832, height=480, num_probes=3) -> list[SampleSpec]:
    """Validate every input image before allocating the VAE or writing caches."""
    width, height = _dimension(width, "width"), _dimension(height, "height")
    if num_probes <= 0:
        raise ValueError("num_probes must be positive")
    path = path.expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {"samples"}:
        raise ValueError("Manifest must be an object containing only a samples list")
    entries = manifest["samples"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest samples must be a nonempty list")
    samples, names = [], set()
    for index, entry in enumerate(entries):
        label = f"samples[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{label} must be an object")
        allowed = {"id", "prompt", "fps", "first_frame", "targets"}
        if set(entry) - allowed:
            raise ValueError(f"{label} contains unknown fields: {sorted(set(entry) - allowed)}")
        name = entry.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"{label}.id must be a safe filename using letters, digits, _, . or -")
        if name in names:
            raise ValueError(f"Duplicate sample id: {name}")
        names.add(name)
        prompt = entry.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{label}.prompt must be a nonempty string")
        fps = entry.get("fps", 16)
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{label}.fps must be finite and positive")
        anchor = _image_spec(entry.get("first_frame"), path.parent,
                             label=f"{label}.first_frame", size=(width, height))
        targets = entry.get("targets")
        if not isinstance(targets, dict) or set(targets) != {"person", "head"}:
            raise ValueError(f"{label}.targets must contain person and head lists")
        parsed, seen = {}, set()
        for region in ("person", "head"):
            candidates = targets[region]
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"{label}.targets.{region} must be a nonempty list")
            parsed[region] = tuple(
                _image_spec(item, path.parent, label=f"{label}.targets.{region}[{i}]", target=True)
                for i, item in enumerate(candidates)
            )
            for candidate in parsed[region]:
                identity = (region, candidate.path, candidate.fid)
                if identity in seen:
                    raise ValueError(f"{label}: duplicate {region} image/frame candidate")
                seen.add(identity)
        if len(seen) < num_probes:
            raise ValueError(f"{label} has {len(seen)} candidates; at least {num_probes} are required")
        samples.append(SampleSpec(name, prompt.strip(), float(fps), anchor, parsed))
    return samples


def encode_image(spec: ImageSpec, vae, *, device, dtype):
    import numpy as np
    import torch

    pixels = np.asarray(prepare_image(spec), dtype=np.float32).copy()
    pixels = torch.from_numpy(pixels).permute(2, 0, 1).div_(127.5).sub_(1.0)
    pixels = pixels.unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype)
    # Wrapper input [B,C,F,H,W], output [B,F,C,H/8,W/8].
    with torch.inference_mode():
        encoded = vae.encode_to_latent(pixels)
    expected = (1, 1, 16, spec.height // 8, spec.width // 8)
    if tuple(encoded.shape) != expected or not bool(torch.isfinite(encoded).all()):
        raise ValueError(f"VAE returned invalid latents: expected {expected}, got {tuple(encoded.shape)}")
    return encoded[0].permute(1, 0, 2, 3).float().cpu().contiguous()


def encode_sample(sample: SampleSpec, vae, *, device, dtype) -> dict:
    return {
        **SCHEMA,
        "prompt": sample.prompt,
        "fps": sample.fps,
        "first_frame_latent": encode_image(sample.first_frame, vae, device=device, dtype=dtype),
        "target_frame_latents": {
            region: [
                {"latent": encode_image(item, vae, device=device, dtype=dtype),
                 "fid": item.fid, "px_h": item.height, "px_w": item.width}
                for item in candidates
            ]
            for region, candidates in sample.targets.items()
        },
        "preprocessing": "user_selected_crops_exif_rgb_center_fit_v1",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/readout_cache")
    parser.add_argument("--model-root", type=Path,
                        default=Path(os.environ.get("WAN_1_3B_PATH", str(ROOT / "models/Wan2.1-T2V-1.3B"))))
    parser.add_argument("--width", type=int, default=832, help="First-frame pixel width")
    parser.add_argument("--height", type=int, default=480, help="First-frame pixel height")
    parser.add_argument("--num-probes", type=int, default=3, help="Minimum candidates per sample")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args(argv)
    samples = read_manifest(args.manifest, width=args.width, height=args.height, num_probes=args.num_probes)
    print(f"Validated {len(samples)} samples; first frames {args.width}x{args.height}; minimum probes {args.num_probes}")
    output = args.output.expanduser().resolve()
    for sample in samples:
        if (output / f"{sample.name}.pt").exists():
            raise FileExistsError(f"Refusing to overwrite {output / (sample.name + '.pt')}")
    model_root = args.model_root.expanduser().resolve()
    if not (model_root / "Wan2.1_VAE.pth").is_file():
        raise FileNotFoundError(f"Missing {model_root / 'Wan2.1_VAE.pth'}")

    import torch

    sys.path.insert(0, str(ROOT))
    from common.wan.wrappers import WanVAEWrapper

    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Supported encoding devices: cuda (including cuda:N) and cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; explicitly select --device cpu for CPU encoding")
    vae = WanVAEWrapper(str(model_root)).to(device=device, dtype=dtype).eval().requires_grad_(False)
    output.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        payload = encode_sample(sample, vae, device=device, dtype=dtype)
        destination = output / f"{sample.name}.pt"
        fd, temporary = tempfile.mkstemp(prefix=f".{sample.name}.", suffix=".tmp", dir=output)
        os.close(fd)
        try:
            torch.save(payload, temporary)
            # An atomic, non-overwriting publication on the output filesystem.
            os.link(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
        print(f"Saved {destination}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
