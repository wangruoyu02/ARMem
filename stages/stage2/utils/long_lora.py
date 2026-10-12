"""Broad transformer LoRA used by the Wan long-horizon stage.

LongLive and Echo-Infinity adapt every ``nn.Linear`` inside the generator's
``CausalWanAttentionBlock`` and the fake-score critic's
``WanAttentionBlock``.  The recurrent-memory experiment already has separate
READ/WRITE LoRA branches; those branches (and the small memory interface) must
not be wrapped a second time.

This module deliberately does not depend on PEFT.  ``LongLoRALinear`` is a
subclass of :class:`torch.nn.Linear` whose base ``weight`` and ``bias`` remain
at exactly the original module path.  A pre-LoRA checkpoint can therefore
still populate all backbone keys (with the new LoRA keys reported as missing
when ``strict=False``), while a long-stage checkpoint stores the adapters next
to those unchanged backbone keys.

Call :func:`inject_long_lora` *after* loading the short-stage generator and
critic checkpoint, and *before* optimizer creation or FSDP wrapping.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Iterator, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_EXCLUDED_PATH_COMPONENTS = frozenset(
    {
        "memory_read_lora",
        "memory_write_lora",
        "memory_interface",
        # Makes repeated discovery safe after adapters have been injected.
        "long_lora_A",
        "long_lora_B",
        "long_lora_dropout",
    }
)


class LongLoRALinear(nn.Linear):
    """An ``nn.Linear`` with a zero-output-initialized low-rank residual.

    The original ``weight`` and ``bias`` Parameter objects are reused rather
    than copied.  This both avoids a large transient allocation for Wan FFN
    matrices and preserves their ``requires_grad`` flags and state-dict keys.
    """

    rank: int
    alpha: float
    scaling: float

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        rank: int,
        alpha: float | None = None,
        dropout: float = 0.0,
        device=None,
        dtype=None,
    ) -> None:
        _validate_lora_config(rank=rank, alpha=alpha, dropout=dropout)
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self._initialize_adapter(
            rank=rank,
            alpha=float(rank if alpha is None else alpha),
            dropout=dropout,
            device=device,
            dtype=dtype,
        )

    def _initialize_adapter(
        self,
        *,
        rank: int,
        alpha: float,
        dropout: float,
        device,
        dtype,
    ) -> None:
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.long_lora_dropout = (
            nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        )
        self.long_lora_A = nn.Linear(
            self.in_features,
            self.rank,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.long_lora_B = nn.Linear(
            self.rank,
            self.out_features,
            bias=False,
            device=device,
            dtype=dtype,
        )
        nn.init.kaiming_uniform_(self.long_lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.long_lora_B.weight)

    @classmethod
    def from_linear(
        cls,
        source: nn.Linear,
        *,
        rank: int,
        alpha: float | None = None,
        dropout: float = 0.0,
    ) -> "LongLoRALinear":
        """Wrap ``source`` without allocating or copying its base matrix."""
        if isinstance(source, cls):
            expected_alpha = float(rank if alpha is None else alpha)
            if (
                source.rank != int(rank)
                or source.alpha != expected_alpha
                or _dropout_probability(source.long_lora_dropout) != float(dropout)
            ):
                raise ValueError(
                    "LongLoRALinear already exists with a different rank/alpha/dropout"
                )
            return source

        _validate_lora_config(rank=rank, alpha=alpha, dropout=dropout)
        # Bypass nn.Linear.__init__: constructing a temporary Wan FFN matrix can
        # cost tens of MB per layer and cause an avoidable host/GPU memory spike.
        wrapped = cls.__new__(cls)
        nn.Module.__init__(wrapped)
        wrapped.in_features = int(source.in_features)
        wrapped.out_features = int(source.out_features)
        wrapped.weight = source.weight
        wrapped.bias = source.bias
        wrapped._initialize_adapter(
            rank=int(rank),
            alpha=float(rank if alpha is None else alpha),
            dropout=float(dropout),
            device=source.weight.device,
            dtype=source.weight.dtype,
        )
        wrapped.train(source.training)
        return wrapped

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        base = F.linear(input, self.weight, self.bias)
        residual = self.long_lora_B(
            self.long_lora_A(self.long_lora_dropout(input))
        )
        return base + residual * self.scaling


class LongLoRANamedParameter(NamedTuple):
    name: str
    parameter: nn.Parameter


@dataclass(frozen=True)
class LongLoRAStats:
    """Deterministic injection/inspection summary for logging and tests."""

    block_class_names: tuple[str, ...]
    target_block_count: int
    target_linear_count: int
    injected_linear_count: int
    existing_linear_count: int
    lora_tensor_count: int
    lora_parameter_count: int
    target_paths: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "block_class_names": self.block_class_names,
            "target_block_count": self.target_block_count,
            "target_linear_count": self.target_linear_count,
            "injected_linear_count": self.injected_linear_count,
            "existing_linear_count": self.existing_linear_count,
            "lora_tensor_count": self.lora_tensor_count,
            "lora_parameter_count": self.lora_parameter_count,
            "target_paths": self.target_paths,
        }


def is_long_lora_parameter_name(name: str) -> bool:
    """Return whether a fully-qualified parameter name belongs to long LoRA."""
    components = name.split(".")
    return "long_lora_A" in components or "long_lora_B" in components


def is_long_lora_parameter(name: str) -> bool:
    """Stable trainer/checkpoint API for identifying long-LoRA parameters."""
    return is_long_lora_parameter_name(name)


def iter_long_lora_named_parameters(
    module: nn.Module,
) -> Iterator[LongLoRANamedParameter]:
    """Yield long-LoRA parameters only, preserving model traversal order."""
    for name, parameter in module.named_parameters():
        if is_long_lora_parameter_name(name):
            yield LongLoRANamedParameter(name, parameter)


def iter_long_lora_parameters(module: nn.Module) -> Iterator[nn.Parameter]:
    for _, parameter in iter_long_lora_named_parameters(module):
        yield parameter


def summarize_long_lora(
    module: nn.Module,
    *,
    block_class_names: str | Iterable[str] = (),
) -> LongLoRAStats:
    """Inspect adapters without mutating ``module``."""
    paths = tuple(
        sorted(name for name, child in module.named_modules() if isinstance(child, LongLoRALinear))
    )
    named_parameters = tuple(iter_long_lora_named_parameters(module))
    return LongLoRAStats(
        block_class_names=_normalize_block_class_names(
            block_class_names, allow_empty=True
        ),
        target_block_count=0,
        target_linear_count=len(paths),
        injected_linear_count=0,
        existing_linear_count=len(paths),
        lora_tensor_count=len(named_parameters),
        lora_parameter_count=sum(item.parameter.numel() for item in named_parameters),
        target_paths=paths,
    )


def inject_long_lora(
    transformer: nn.Module,
    *,
    block_class_names: str | Iterable[str],
    rank: int = 256,
    alpha: float | None = None,
    dropout: float = 0.0,
) -> LongLoRAStats:
    """Inject broad LoRA into the selected Wan transformer block type.

    ``block_class_names=('CausalWanAttentionBlock',)`` selects the generator;
    ``('WanAttentionBlock',)`` selects the fake-score critic. Class-name
    matching mirrors the official LongLive/Echo code and remains robust when
    local Wan modules are imported through different package roots.
    """
    normalized_block_names = _normalize_block_class_names(block_class_names)
    _validate_lora_config(rank=rank, alpha=alpha, dropout=dropout)
    target_blocks = tuple(
        (name, child)
        for name, child in transformer.named_modules()
        if child.__class__.__name__ in normalized_block_names
    )
    if not target_blocks:
        raise ValueError(
            "no target transformer blocks found for class name(s) "
            f"{normalized_block_names}"
        )

    targets: list[tuple[str, nn.Module, str, nn.Linear]] = []
    seen_paths: set[str] = set()
    for block_path, block in target_blocks:
        for relative_path, child in _named_modules_with_aliases(block):
            if not relative_path or not isinstance(child, nn.Linear):
                continue
            if _is_excluded_path(relative_path):
                continue
            full_path = _join_path(block_path, relative_path)
            if full_path in seen_paths:
                continue
            seen_paths.add(full_path)
            parent_path, _, leaf_name = relative_path.rpartition(".")
            parent = block.get_submodule(parent_path) if parent_path else block
            targets.append((full_path, parent, leaf_name, child))

    # Multiple attributes can intentionally alias the same Linear. Reuse one
    # wrapper for every alias so the original parameter sharing is preserved.
    wrapped_by_source_id: dict[int, LongLoRALinear] = {}
    injected_count = 0
    existing_count = 0
    for _, parent, leaf_name, source in targets:
        if isinstance(source, LongLoRALinear):
            wrapped = LongLoRALinear.from_linear(
                source, rank=rank, alpha=alpha, dropout=dropout
            )
            existing_count += 1
        else:
            wrapped = wrapped_by_source_id.get(id(source))
            if wrapped is None:
                wrapped = LongLoRALinear.from_linear(
                    source, rank=rank, alpha=alpha, dropout=dropout
                )
                wrapped_by_source_id[id(source)] = wrapped
                injected_count += 1
        parent._modules[leaf_name] = wrapped

    named_parameters = tuple(iter_long_lora_named_parameters(transformer))
    return LongLoRAStats(
        block_class_names=normalized_block_names,
        target_block_count=len(target_blocks),
        target_linear_count=len(targets),
        injected_linear_count=injected_count,
        existing_linear_count=existing_count,
        lora_tensor_count=len(named_parameters),
        lora_parameter_count=sum(item.parameter.numel() for item in named_parameters),
        target_paths=tuple(sorted(path for path, *_ in targets)),
    )


def _validate_lora_config(
    *, rank: int, alpha: float | None, dropout: float
) -> None:
    if int(rank) <= 0:
        raise ValueError(f"long LoRA rank must be positive, got {rank}")
    effective_alpha = float(rank if alpha is None else alpha)
    if not math.isfinite(effective_alpha) or effective_alpha <= 0:
        raise ValueError(f"long LoRA alpha must be positive and finite, got {alpha}")
    if not math.isfinite(float(dropout)) or not 0.0 <= float(dropout) < 1.0:
        raise ValueError(f"long LoRA dropout must be in [0, 1), got {dropout}")


def _normalize_block_class_names(
    names: str | Iterable[str], *, allow_empty: bool = False
) -> tuple[str, ...]:
    if isinstance(names, str):
        names = (names,)
    normalized = tuple(dict.fromkeys(str(name).strip() for name in names))
    if not allow_empty and (not normalized or any(not name for name in normalized)):
        raise ValueError("block_class_names must contain at least one non-empty name")
    if any(not name for name in normalized):
        raise ValueError("block_class_names cannot contain an empty name")
    return normalized


def _dropout_probability(module: nn.Module) -> float:
    return float(module.p) if isinstance(module, nn.Dropout) else 0.0


def _is_excluded_path(path: str) -> bool:
    return any(part in _EXCLUDED_PATH_COMPONENTS for part in path.split("."))


def _join_path(prefix: str, suffix: str) -> str:
    return f"{prefix}.{suffix}" if prefix else suffix


def _named_modules_with_aliases(
    module: nn.Module,
) -> Iterable[tuple[str, nn.Module]]:
    try:
        return module.named_modules(remove_duplicate=False)
    except TypeError:  # pragma: no cover - compatibility with old PyTorch.
        return module.named_modules()


__all__ = [
    "LongLoRALinear",
    "LongLoRANamedParameter",
    "LongLoRAStats",
    "inject_long_lora",
    "is_long_lora_parameter",
    "is_long_lora_parameter_name",
    "iter_long_lora_named_parameters",
    "iter_long_lora_parameters",
    "summarize_long_lora",
]
