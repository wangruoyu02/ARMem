"""Checkpoint compatibility helpers for the causal-Wan readout experiment.

The parent Self-Forcing and Causal-Forcing repositories did not settle on one
outer checkpoint key: released files may be a raw state dict or place the
generator below ``generator``, ``model`` or ``generator_ema``.  This module
keeps that compatibility policy in one place and, importantly, lets callers
distinguish a parent Wan checkpoint from a checkpoint produced after the
readout memory modules have been attached.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Literal, Mapping, overload

import torch


CheckpointKind = Literal["parent", "memory"]
GeneratorWeights = Literal["auto", "online", "ema", "generator", "generator_ema", "model", "raw"]

_CONTAINER_KEYS = ("generator", "model", "generator_ema")
_WRAPPER_SEGMENTS = frozenset(
    {"_fsdp_wrapped_module", "_checkpoint_wrapped_module", "_orig_mod"}
)
_MEMORY_KEY_SEGMENTS = frozenset(
    {
        "memory_interface",
        "memory_read_lora",
        "memory_write_lora",
    }
)


@dataclass(frozen=True)
class CheckpointSelection:
    """Description of the generator state selected from a checkpoint."""

    source_key: Literal["raw", "generator", "model", "generator_ema"]
    checkpoint_kind: CheckpointKind
    requested_weights: str
    contains_memory: bool


def _is_state_dict(value: Any) -> bool:
    """Return whether *value* looks like a PyTorch module state dict."""

    if not isinstance(value, Mapping) or not value:
        return False
    if not all(isinstance(key, str) for key in value):
        return False
    tensor_found = False
    for key, item in value.items():
        if isinstance(item, (torch.Tensor, torch.nn.Parameter)):
            tensor_found = True
        elif isinstance(item, Mapping) and not key.endswith("_extra_state"):
            # Outer checkpoints frequently contain an optimizer/RNG tensor in
            # addition to nested generator weights. Do not mistake them for a
            # raw module state dict.
            return False
    return tensor_found


def resolve_checkpoint_path(path: str | PathLike[str]) -> Path:
    """Resolve a checkpoint file, accepting a directory containing ``model.pt``."""

    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")
    return checkpoint_path


def load_checkpoint(path: str | PathLike[str], *, mmap: bool = True) -> Any:
    """Load a tensor-only checkpoint on CPU.

    ``weights_only=True`` is intentional: all supported formats are mappings of
    tensors plus primitive metadata, and loading arbitrary pickle payloads is
    unnecessary here.  ``mmap`` is retried without memory mapping for filesystems
    or torch versions that do not support it.
    """

    checkpoint_path = resolve_checkpoint_path(path)
    kwargs = {"map_location": "cpu", "weights_only": True}
    if mmap:
        try:
            return torch.load(checkpoint_path, mmap=True, **kwargs)
        except (OSError, RuntimeError, ValueError):
            pass
    return torch.load(checkpoint_path, **kwargs)


def normalize_state_dict_key(name: str) -> str:
    """Remove wrapper-only FSDP/checkpoint/compile path components from a key."""

    if not isinstance(name, str):
        raise TypeError(f"state-dict keys must be strings, got {type(name).__name__}")
    parts = name.split(".")
    # DDP contributes a leading ``module.``; unlike the FSDP implementation
    # details below, an interior child legitimately named ``module`` is kept.
    while parts and parts[0] == "module":
        parts.pop(0)
    parts = [part for part in parts if part not in _WRAPPER_SEGMENTS]
    normalized = ".".join(parts)
    if not normalized:
        raise ValueError(f"state-dict key contains only wrapper components: {name!r}")
    return normalized


def _normalize_metadata_key(name: str) -> str:
    """Normalize module metadata paths, allowing wrapper-only root entries."""
    if not isinstance(name, str):
        raise TypeError(f"state-dict metadata keys must be strings, got {type(name).__name__}")
    parts = name.split(".") if name else []
    while parts and parts[0] == "module":
        parts.pop(0)
    parts = [part for part in parts if part not in _WRAPPER_SEGMENTS]
    return ".".join(parts)


def normalize_state_dict_keys(state_dict: Mapping[str, Any]) -> "OrderedDict[str, Any]":
    """Return a state dict with canonical wrapper-free keys.

    A collision is an error rather than silently choosing one tensor.  Such a
    collision usually means a malformed checkpoint containing both wrapped and
    unwrapped copies of the same parameter.
    """

    if not _is_state_dict(state_dict):
        raise TypeError("Expected a non-empty tensor state dict")
    normalized: "OrderedDict[str, Any]" = OrderedDict()
    original_names: dict[str, str] = {}
    for name, value in state_dict.items():
        key = normalize_state_dict_key(name)
        if key in normalized:
            raise ValueError(
                "State-dict key collision after wrapper normalization: "
                f"{original_names[key]!r} and {name!r} both map to {key!r}"
            )
        normalized[key] = value
        original_names[key] = name

    # PyTorch state dicts may carry module-version metadata outside their items.
    metadata = getattr(state_dict, "_metadata", None)
    if isinstance(metadata, Mapping):
        normalized_metadata = {}
        priorities = {}
        for name, value in metadata.items():
            key = _normalize_metadata_key(name)
            # Prefer an already-canonical entry over wrapper bookkeeping when
            # both collapse to the same module path (especially root "").
            priority = 1 if name == key else 0
            if key not in normalized_metadata or priority > priorities[key]:
                normalized_metadata[key] = value
                priorities[key] = priority
        normalized._metadata = normalized_metadata  # type: ignore[attr-defined]
    return normalized


# Backwards-friendly spelling used in several Wan baselines.
clean_fsdp_state_dict_keys = normalize_state_dict_keys


def has_memory_parameters(state_dict: Mapping[str, Any]) -> bool:
    """Detect parameters introduced by this experiment's memory topology."""

    if not _is_state_dict(state_dict):
        return False
    for raw_name in state_dict:
        name = normalize_state_dict_key(raw_name)
        parts = set(name.split("."))
        if parts & _MEMORY_KEY_SEGMENTS:
            return True
    return False


def classify_state_dict(state_dict: Mapping[str, Any]) -> CheckpointKind:
    """Classify one generator state dict as parent-Wan or memory-aware."""

    if not _is_state_dict(state_dict):
        raise TypeError("Expected a non-empty tensor state dict")
    return "memory" if has_memory_parameters(state_dict) else "parent"


def _candidate_state_dicts(checkpoint: Any) -> dict[str, Mapping[str, Any]]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            "Checkpoint must be a raw state dict or a mapping containing one of "
            f"{_CONTAINER_KEYS}, got {type(checkpoint).__name__}"
        )
    candidates: dict[str, Mapping[str, Any]] = {
        key: checkpoint[key]
        for key in _CONTAINER_KEYS
        if key in checkpoint and _is_state_dict(checkpoint[key])
    }
    if not candidates and _is_state_dict(checkpoint):
        return {"raw": checkpoint}
    if not candidates:
        present = sorted(str(key) for key in checkpoint.keys())
        raise ValueError(
            "No generator state dict found. Expected raw tensor weights or one of "
            f"{_CONTAINER_KEYS}; top-level keys are {present[:16]}"
        )
    return candidates


def classify_checkpoint(checkpoint: Any) -> CheckpointKind:
    """Classify an outer checkpoint, considering every generator weight variant."""

    candidates = _candidate_state_dicts(checkpoint)
    return (
        "memory"
        if any(has_memory_parameters(state_dict) for state_dict in candidates.values())
        else "parent"
    )


def _select_source(
    checkpoint: Any,
    candidates: Mapping[str, Mapping[str, Any]],
    generator_weights: str,
) -> str:
    requested = str(generator_weights).strip().lower()
    aliases = {
        "ema": "generator_ema",
        "generator_ema": "generator_ema",
        "model": "model",
        "raw": "raw",
    }
    if requested == "auto":
        generator_source = ""
        if isinstance(checkpoint, Mapping):
            generator_source = str(checkpoint.get("generator_source", "")).strip().lower()
        if generator_source in {"ema", "generator_ema"} and "generator_ema" in candidates:
            return "generator_ema"
        # Online weights are the least surprising default when both online and
        # EMA copies exist. Parent causal checkpoints sometimes use `model`.
        for key in ("generator", "model", "generator_ema", "raw"):
            if key in candidates:
                return key
        raise AssertionError("candidate selection became empty")
    if requested in {"online", "generator"}:
        # `model` and raw are the online-weight spellings used by some parent
        # releases, so they are valid fallbacks for an explicit online request.
        for key in ("generator", "model", "raw"):
            if key in candidates:
                return key
        raise ValueError(
            f"generator_weights={generator_weights!r} requested online weights, but "
            f"the checkpoint only provides {sorted(candidates)}"
        )
    if requested not in aliases:
        raise ValueError(
            "generator_weights must be one of auto, online/generator, "
            f"ema/generator_ema, model, raw; got {generator_weights!r}"
        )
    source = aliases[requested]
    if source not in candidates:
        raise ValueError(
            f"generator_weights={generator_weights!r} requested {source!r}, but the "
            f"checkpoint only provides {sorted(candidates)}"
        )
    return source


@overload
def extract_generator_state_dict(
    checkpoint: Any,
    generator_weights: str = "auto",
    *,
    expected_kind: Literal["parent", "memory", "any"] | None = None,
    return_info: Literal[False] = False,
) -> "OrderedDict[str, Any]": ...


@overload
def extract_generator_state_dict(
    checkpoint: Any,
    generator_weights: str = "auto",
    *,
    expected_kind: Literal["parent", "memory", "any"] | None = None,
    return_info: Literal[True],
) -> tuple["OrderedDict[str, Any]", CheckpointSelection]: ...


def extract_generator_state_dict(
    checkpoint: Any,
    generator_weights: str = "auto",
    *,
    expected_kind: Literal["parent", "memory", "any"] | None = None,
    return_info: bool = False,
):
    """Select and canonicalize generator weights from any supported wrapper.

    Args:
        checkpoint: Object returned by :func:`load_checkpoint` (or ``torch.load``).
        generator_weights: ``auto`` (default), online/generator, ema, model or raw.
        expected_kind: Optionally reject a parent checkpoint where a memory-aware
            experiment checkpoint is required, or vice versa.
        return_info: Also return :class:`CheckpointSelection`.
    """

    candidates = _candidate_state_dicts(checkpoint)
    source = _select_source(checkpoint, candidates, generator_weights)
    state_dict = normalize_state_dict_keys(candidates[source])
    kind = classify_state_dict(state_dict)
    if expected_kind not in (None, "any", "parent", "memory"):
        raise ValueError(
            f"expected_kind must be parent, memory, any or None; got {expected_kind!r}"
        )
    if expected_kind not in (None, "any") and kind != expected_kind:
        if expected_kind == "memory":
            detail = (
                "This looks like a parent Self-Forcing/Causal-Forcing checkpoint; "
                "it has no readout memory parameters and cannot resume this experiment."
            )
        else:
            detail = (
                "This checkpoint already contains readout memory parameters; use it "
                "as an experiment checkpoint rather than parent initialization."
            )
        raise ValueError(
            f"Expected a {expected_kind} checkpoint, selected {kind} weights from "
            f"{source!r}. {detail}"
        )
    info = CheckpointSelection(
        source_key=source,  # type: ignore[arg-type]
        checkpoint_kind=kind,
        requested_weights=str(generator_weights),
        contains_memory=(kind == "memory"),
    )
    return (state_dict, info) if return_info else state_dict


def load_generator_state_dict(
    path: str | PathLike[str],
    generator_weights: str = "auto",
    *,
    expected_kind: Literal["parent", "memory", "any"] | None = None,
    mmap: bool = True,
    return_info: bool = False,
):
    """Convenience wrapper combining safe load and generator extraction."""

    checkpoint = load_checkpoint(path, mmap=mmap)
    return extract_generator_state_dict(
        checkpoint,
        generator_weights,
        expected_kind=expected_kind,
        return_info=return_info,
    )
