from common.utils.lmdb_ import get_array_shape_from_lmdb, retrieve_row_from_lmdb
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import torch
import lmdb
import json
from pathlib import Path
from PIL import Image
import os
import sys
from typing import Any, Dict, List, Sequence


WAN_VIDEO_LATENT_CHANNELS = 16
WAN_TEXT_CONTEXT_DIM = 4096
READOUT_REGIONS = frozenset({"face", "head", "person"})
WAN_READOUT_SCHEMA = "consisid_wan_v1"
WAN_READOUT_VAE_FAMILY = "Wan2.1_VAE"


class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.strip() for line in f if line.strip()]
        if not self.prompt_list:
            raise ValueError(f"Prompt file contains no non-empty lines: {prompt_path}")

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.strip() for line in f if line.strip()]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


class ODERegressionLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }





class LatentLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "clean_latent": torch.tensor(latents, dtype=torch.float32)[-1]
        }


class ShardingLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.envs = []
        self.index = []

        for fname in sorted(os.listdir(data_path)):
            path = os.path.join(data_path, fname)
            env = lmdb.open(path,
                            readonly=True,
                            lock=False,
                            readahead=False,
                            meminit=False)
            self.envs.append(env)

        self.latents_shape = [None] * len(self.envs)
        for shard_id, env in enumerate(self.envs):
            self.latents_shape[shard_id] = get_array_shape_from_lmdb(env, 'latents')
            for local_i in range(self.latents_shape[shard_id][0]):
                self.index.append((shard_id, local_i))

            # print("shard_id ", shard_id, " local_i ", local_i)

        self.max_pair = max_pair

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        """
            Outputs:
                - prompts: List of Strings
                - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        shard_id, local_idx = self.index[idx]

        latents = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "latents", np.float16, local_idx,
            shape=self.latents_shape[shard_id][1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "prompts", str, local_idx
        )

        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }



class TextImagePairDataset(Dataset):
    def __init__(
        self,
        data_dir,
        transform=None,
        eval_first_n=-1,
        pad_to_multiple_of=None
    ):
        """
        Args:
            data_dir (str): Path to the directory containing:
                - target_crop_info_*.json (metadata file)
                - */ (subdirectory containing images with matching aspect ratio)
            transform (callable, optional): Optional transform to be applied on the image
        """
        self.transform = transform
        data_dir = Path(data_dir)

        # Find the metadata JSON file
        metadata_files = list(data_dir.glob('target_crop_info_*.json'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata file found in {data_dir}")
        if len(metadata_files) > 1:
            raise ValueError(f"Multiple metadata files found in {data_dir}")

        metadata_path = metadata_files[0]
        # Extract aspect ratio from metadata filename (e.g. target_crop_info_26-15.json -> 26-15)
        aspect_ratio = metadata_path.stem.split('_')[-1]

        # Use aspect ratio subfolder for images
        self.image_dir = data_dir / aspect_ratio
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        eval_first_n = eval_first_n if eval_first_n != -1 else len(self.metadata)
        self.metadata = self.metadata[:eval_first_n]

        # Verify all images exist
        for item in self.metadata:
            image_path = self.image_dir / item['file_name']
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

        self.dummy_prompt = "DUMMY PROMPT"
        self.pre_pad_len = len(self.metadata)
        if pad_to_multiple_of is not None and len(self.metadata) % pad_to_multiple_of != 0:
            # Duplicate the last entry
            self.metadata += [self.metadata[-1]] * (
                pad_to_multiple_of - len(self.metadata) % pad_to_multiple_of
            )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Returns:
            dict: A dictionary containing:
                - image: PIL Image
                - caption: str
                - target_bbox: list of int [x1, y1, x2, y2]
                - target_ratio: str
                - type: str
                - origin_size: tuple of int (width, height)
        """
        item = self.metadata[idx]

        # Load image
        image_path = self.image_dir / item['file_name']
        image = Image.open(image_path).convert('RGB')

        # Apply transform if specified
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'prompts': item['caption'],
            'target_bbox': item['target_crop']['target_bbox'],
            'target_ratio': item['target_crop']['target_ratio'],
            'type': item['type'],
            'origin_size': (item['origin_width'], item['origin_height']),
            'idx': idx
        }


class ReadoutPtFeatureDataset(Dataset):
    """Load optional Wan-VAE latent caches for readout supervision.

    The on-disk schema intentionally mirrors the LTX readout cache schema, but
    the latent tensors are *not* interchangeable: Wan2.1 uses 16 VAE channels
    while LTX uses 128.  Each visit samples ``num_probes`` distinct candidates
    from the union of the requested regions.
    """

    def __init__(
        self,
        data_root: str | Path | Sequence[str | Path],
        target_region: str = "person",
        target_regions: Sequence[str] | str | None = None,
        num_probes: int = 1,
        max_load_attempts: int = 64,
        allow_legacy_wan_cache: bool = False,
    ) -> None:
        super().__init__()
        if target_regions is None:
            regions = [target_region]
        elif isinstance(target_regions, str):
            regions = [item.strip() for item in target_regions.split(",") if item.strip()]
        else:
            regions = list(target_regions)
        if not regions or any(region not in READOUT_REGIONS for region in regions):
            raise ValueError(
                f"target_regions must be a non-empty subset of {sorted(READOUT_REGIONS)}, "
                f"got {regions!r}"
            )
        self.target_regions = tuple(dict.fromkeys(regions))
        self.num_probes = int(num_probes)
        if self.num_probes <= 0:
            raise ValueError("num_probes must be positive")
        self.max_load_attempts = max(1, int(max_load_attempts))
        self.allow_legacy_wan_cache = bool(allow_legacy_wan_cache)
        self.files: List[Path] = []
        self._bad_indices: set[int] = set()
        self._bad_errors: Dict[int, str] = {}
        self._last_good_sample: Dict[str, Any] | None = None

        for raw_root in self._normalize_roots(data_root):
            root = Path(raw_root).expanduser().resolve()
            if not root.exists():
                raise FileNotFoundError(f"Readout data root does not exist: {root}")
            if root.is_file():
                if root.suffix != ".pt":
                    raise ValueError(f"Readout feature file must end in .pt: {root}")
                self.files.append(root)
            else:
                self.files.extend(sorted(root.glob("**/*.pt")))
        # Preserve root order while avoiding duplicate files from overlapping roots.
        self.files = list(dict.fromkeys(self.files))
        if not self.files:
            raise ValueError(f"No .pt readout feature files found under: {data_root}")

    @staticmethod
    def _normalize_roots(
        data_root: str | Path | Sequence[str | Path],
    ) -> List[str | Path]:
        if isinstance(data_root, (str, Path)):
            return [item.strip() for item in str(data_root).split(",") if item.strip()]
        return list(data_root)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if not isinstance(idx, int):
            idx = int(idx)
        n = len(self.files)
        idx %= n
        last_error: Exception | None = None
        for offset in range(min(n, self.max_load_attempts)):
            candidate_idx = (idx + offset) % n
            if candidate_idx in self._bad_indices:
                continue
            try:
                sample = self._load_sample(candidate_idx)
                self._last_good_sample = sample
                return sample
            except Exception as error:  # noqa: BLE001 - quarantine malformed cache files
                last_error = error
                self._bad_indices.add(candidate_idx)
                self._bad_errors[candidate_idx] = f"{type(error).__name__}: {error}"
                print(
                    f"[ReadoutPtFeatureDataset] WARNING: skipping "
                    f"{self.files[candidate_idx]}: {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
        if self._last_good_sample is not None:
            return self._last_good_sample
        if last_error is None and self._bad_errors:
            details = "; ".join(
                f"{self.files[position].name}: {message}"
                for position, message in sorted(self._bad_errors.items())
            )
            raise RuntimeError(f"Could not find a valid Wan readout sample. {details}")
        raise RuntimeError(
            "Could not find a valid Wan readout sample. "
            f"Last error: {type(last_error).__name__}: {last_error}"
        ) from last_error

    def _load_sample(self, idx: int) -> Dict[str, Any]:
        path = self.files[idx]
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(blob, dict):
            raise TypeError(f"{path.name}: expected a mapping, got {type(blob).__name__}")

        first_frame = blob.get("first_frame_latent")
        if first_frame is None:
            raise KeyError(f"{path.name}: missing first_frame_latent")
        self._validate_wan_latent(first_frame, path.name, "first_frame_latent")
        self._validate_wan_cache_metadata(blob, path.name)

        by_region = blob.get("target_frame_latents")
        if not isinstance(by_region, dict):
            raise KeyError(f"{path.name}: target_frame_latents must be a mapping")
        pool: List[tuple[str, Dict[str, Any]]] = []
        for region in self.target_regions:
            candidates = by_region.get(region)
            if not isinstance(candidates, list) or not candidates:
                raise KeyError(f"{path.name}: no target_frame_latents[{region!r}]")
            for item in candidates:
                if isinstance(item, torch.Tensor):
                    candidate = {"latent": item}
                elif isinstance(item, dict):
                    candidate = item
                else:
                    raise TypeError(
                        f"{path.name}: malformed {region} target candidate "
                        f"({type(item).__name__})"
                    )
                latent = candidate.get("latent")
                if latent is None:
                    raise KeyError(f"{path.name}: malformed {region} target candidate")
                self._validate_wan_latent(latent, path.name, f"{region} target latent")
                px_h, px_w = self._validate_candidate_pixels(
                    candidate,
                    latent,
                    path.name,
                    f"{region} target latent",
                )
                candidate = dict(candidate)
                candidate["px_h"] = px_h
                candidate["px_w"] = px_w
                pool.append((region, candidate))

        if len(pool) < self.num_probes:
            raise ValueError(
                f"{path.name}: requested {self.num_probes} probes without replacement "
                f"from only {len(pool)} candidates in {self.target_regions}"
            )
        permutation = torch.randperm(len(pool))[: self.num_probes].tolist()
        selected = [pool[position] for position in permutation]

        sample: Dict[str, Any] = {
            "first_frame_latent": first_frame.to(torch.float32),
            "readout_probes": [
                {
                    "target": candidate["latent"].to(torch.float32),
                    "fid": int(candidate.get("fid", 0)),
                    "px_h": int(candidate.get("px_h", candidate["latent"].shape[-2] * 8)),
                    "px_w": int(candidate.get("px_w", candidate["latent"].shape[-1] * 8)),
                    "region": region,
                }
                for region, candidate in selected
            ],
            "fps": float(blob.get("fps", blob.get("target_fps", 24.0))),
            "idx": idx,
            "path": str(path),
        }

        prompt = self._extract_prompt(blob, path.name)
        if prompt is not None:
            sample["prompts"] = prompt

        prompt_context = blob.get("video_prompt_context")
        if prompt_context is None:
            prompt_context = blob.get("video_prompt_embeds")
        if prompt_context is not None:
            if (
                not isinstance(prompt_context, torch.Tensor)
                or prompt_context.ndim != 2
                or prompt_context.shape[1] != WAN_TEXT_CONTEXT_DIM
            ):
                shape = (
                    None
                    if not isinstance(prompt_context, torch.Tensor)
                    else tuple(prompt_context.shape)
                )
                raise ValueError(
                    f"{path.name}: video prompt context must be Wan UMT5 [L,"
                    f"{WAN_TEXT_CONTEXT_DIM}], got {shape}; prefer storing a prompt "
                    "string when converting an LTX cache"
                )
            sample["video_prompt_context"] = prompt_context.to(torch.float32)

            prompt_mask = blob.get("prompt_attention_mask")
            if prompt_mask is not None:
                if (
                    not isinstance(prompt_mask, torch.Tensor)
                    or prompt_mask.ndim != 1
                    or prompt_mask.shape[0] != prompt_context.shape[0]
                ):
                    raise ValueError(f"{path.name}: invalid prompt_attention_mask")
                sample["prompt_attention_mask"] = prompt_mask.bool()

        if "prompts" not in sample and "video_prompt_context" not in sample:
            raise KeyError(
                f"{path.name}: expected prompt/prompts/caption or precomputed video prompt context"
            )
        return sample

    @staticmethod
    def _extract_prompt(blob: Dict[str, Any], filename: str) -> str | None:
        for key in ("prompts", "prompt", "caption", "text"):
            value = blob.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], str):
                return value[0]
            if value is not None:
                raise TypeError(f"{filename}: {key} must be a string")
        return None

    def _validate_wan_cache_metadata(self, blob: Dict[str, Any], filename: str) -> None:
        if self.allow_legacy_wan_cache:
            return
        expected = {
            "schema_version": WAN_READOUT_SCHEMA,
            "vae_family": WAN_READOUT_VAE_FAMILY,
            "latent_layout": "C,F,H,W",
            "vae_spatial_stride": 8,
            "transformer_patch_size": [1, 2, 2],
            "pixel_alignment": 16,
        }
        mismatches = [
            f"{key}={blob.get(key)!r} (expected {value!r})"
            for key, value in expected.items()
            if blob.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                f"{filename}: missing or incompatible Wan readout cache metadata: "
                + "; ".join(mismatches)
                + ". Rebuild with consisid_wan_preprocess.py; do not reuse an "
                "arbitrary 16-channel latent cache."
            )

    @staticmethod
    def _validate_wan_latent(latent: torch.Tensor, filename: str, field: str) -> None:
        if isinstance(latent, torch.Tensor) and latent.ndim == 4 and latent.shape[0] == 128:
            raise ValueError(
                f"{filename}: {field} has 128 channels and appears to be an LTX latent cache. "
                "Wan readout requires a Wan-VAE cache with shape [16,1,H,W]; "
                "re-encode this sample with the Wan2.1 VAE."
            )
        if (
            not isinstance(latent, torch.Tensor)
            or latent.ndim != 4
            or latent.shape[0] != WAN_VIDEO_LATENT_CHANNELS
            or latent.shape[1] != 1
        ):
            shape = None if not isinstance(latent, torch.Tensor) else tuple(latent.shape)
            raise ValueError(
                f"{filename}: {field} must be a Wan latent [16,1,H,W], got {shape}"
            )
        if latent.dtype not in {torch.bfloat16, torch.float16, torch.float32}:
            raise ValueError(
                f"{filename}: {field} must use bf16/fp16/fp32, got {latent.dtype}"
            )
        if not bool(torch.isfinite(latent.float()).all()):
            raise ValueError(f"{filename}: {field} contains NaN or Inf")
        height, width = int(latent.shape[-2]), int(latent.shape[-1])
        if height <= 0 or width <= 0 or height % 2 or width % 2:
            raise ValueError(
                f"{filename}: {field} spatial shape {(height, width)} is incompatible "
                "with Wan patch_size=(1,2,2); latent H and W must be positive even values"
            )

    @staticmethod
    def _validate_candidate_pixels(
        candidate: Dict[str, Any],
        latent: torch.Tensor,
        filename: str,
        field: str,
    ) -> tuple[int, int]:
        try:
            px_h = int(candidate.get("px_h", int(latent.shape[-2]) * 8))
            px_w = int(candidate.get("px_w", int(latent.shape[-1]) * 8))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{filename}: {field} has invalid px_h/px_w") from error
        expected = (int(latent.shape[-2]) * 8, int(latent.shape[-1]) * 8)
        if (px_h, px_w) != expected:
            raise ValueError(
                f"{filename}: {field} pixel size {(px_h, px_w)} does not match "
                f"Wan VAE latent geometry {expected}"
            )
        if px_h <= 0 or px_w <= 0 or px_h % 16 or px_w % 16:
            raise ValueError(
                f"{filename}: {field} pixel size {(px_h, px_w)} must be positive "
                "multiples of 16"
            )
        return px_h, px_w


# Explicit alias for callers that prefer naming the latent family.
WanReadoutPtDataset = ReadoutPtFeatureDataset


def readout_pt_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate Wan readout caches while keeping each probe stream separate."""

    if not batch:
        raise ValueError("Cannot collate an empty batch")
    first_frames = [item["first_frame_latent"] for item in batch]
    if len({tuple(value.shape) for value in first_frames}) != 1:
        raise ValueError("Readout first-frame shapes differ; use readout_batch_size=1")

    probe_counts = {len(item["readout_probes"]) for item in batch}
    if len(probe_counts) != 1:
        raise ValueError("Readout samples have different probe counts")
    num_probes = probe_counts.pop()
    targets: List[torch.Tensor] = []
    fids: List[torch.Tensor] = []
    regions: List[List[str]] = []
    for probe_idx in range(num_probes):
        probes = [item["readout_probes"][probe_idx] for item in batch]
        values = [probe["target"] for probe in probes]
        if len({tuple(value.shape) for value in values}) != 1:
            raise ValueError(
                "Readout target shapes differ at one probe index; use readout_batch_size=1"
            )
        # Cache files store [C,F,H,W] to match the original readout schema;
        # Wan training consumes [B,F,C,H,W].
        targets.append(torch.stack(values).permute(0, 2, 1, 3, 4).contiguous())
        fids.append(torch.tensor([probe["fid"] for probe in probes], dtype=torch.long))
        regions.append([probe["region"] for probe in probes])

    result: Dict[str, Any] = {
        "first_frame_latent": torch.stack(first_frames).permute(0, 2, 1, 3, 4).contiguous(),
        "readout_targets": targets,
        "readout_fids": fids,
        "readout_regions": regions,
        "fps": torch.tensor([item["fps"] for item in batch], dtype=torch.float32),
        "idx": torch.tensor([item["idx"] for item in batch], dtype=torch.long),
        "path": [item["path"] for item in batch],
    }
    _collate_optional_prompts(batch, result)
    _collate_optional_context(batch, result)
    return result


def _collate_optional_prompts(batch: List[Dict[str, Any]], result: Dict[str, Any]) -> None:
    present = ["prompts" in item for item in batch]
    if any(present) and not all(present):
        raise ValueError("Readout batch mixes samples with and without prompt strings")
    if all(present):
        result["prompts"] = [item["prompts"] for item in batch]


def _collate_optional_context(batch: List[Dict[str, Any]], result: Dict[str, Any]) -> None:
    present = ["video_prompt_context" in item for item in batch]
    if any(present) and not all(present):
        raise ValueError("Readout batch mixes samples with and without prompt context")
    if not all(present):
        return
    contexts = [item["video_prompt_context"] for item in batch]
    result["video_prompt_context"] = _stack_or_pad(contexts, 0.0)
    masks_present = ["prompt_attention_mask" in item for item in batch]
    if any(masks_present) and not all(masks_present):
        raise ValueError("Readout batch mixes prompt contexts with and without masks")
    if all(masks_present):
        masks = [item["prompt_attention_mask"] for item in batch]
        result["prompt_attention_mask"] = _stack_or_pad(masks, False)


def _stack_or_pad(tensors: List[torch.Tensor], padding_value) -> torch.Tensor:
    if len({tuple(value.shape) for value in tensors}) == 1:
        return torch.stack(tensors)
    return pad_sequence(tensors, batch_first=True, padding_value=padding_value)



def cycle(dl):
    while True:
        for data in dl:
            yield data
