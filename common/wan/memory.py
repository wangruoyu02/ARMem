"""Abstract recurrent memory used by the Wan readout-v011 experiment.

The video backbone keeps Wan's native latent grid and parameter names.  Memory
is a small, non-spatial modality that is projected into the transformer width
and exposed to every self-attention layer as a dynamic KV prefix.  A second
WRITE projection branch updates noisy live memory tokens; video and probe
queries use the READ branch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch
import torch.nn as nn


@dataclass(frozen=True)
class MemoryConfig:
    num_tokens: int = 16
    dim: int = 512
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0

    def validate(self) -> None:
        if self.num_tokens <= 0:
            raise ValueError("memory.num_tokens must be positive")
        if self.dim <= 0:
            raise ValueError("memory.dim must be positive")
        if self.lora_rank <= 0:
            raise ValueError("memory.lora_rank must be positive")


class LoRAAdapter(nn.Module):
    """Zero-output initialized low-rank residual for one linear projection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        dropout: float,
        *,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.scaling = float(alpha) / float(rank)
        factory = {"device": device, "dtype": dtype}
        self.a = nn.Linear(in_features, rank, bias=False, **factory)
        self.b = nn.Linear(rank, out_features, bias=False, **factory)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(self.dropout(x))) * self.scaling


class BranchLoRA(nn.Module):
    """Independent Q/K/V/O residuals for one READ or WRITE branch."""

    def __init__(self, width: int, cfg: MemoryConfig, *, device=None, dtype=None) -> None:
        super().__init__()
        kwargs = dict(
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            dropout=cfg.lora_dropout,
            device=device,
            dtype=dtype,
        )
        self.q = LoRAAdapter(width, width, **kwargs)
        self.k = LoRAAdapter(width, width, **kwargs)
        self.v = LoRAAdapter(width, width, **kwargs)
        self.o = LoRAAdapter(width, width, **kwargs)


class WanMemoryInterface(nn.Module):
    """Learned memory state and the modality-specific input/output heads."""

    def __init__(self, model_width: int, cfg: MemoryConfig, *, device=None, dtype=None) -> None:
        super().__init__()
        cfg.validate()
        self.config = cfg
        factory = {"device": device, "dtype": dtype}
        self.memory_init = nn.Parameter(torch.empty(cfg.num_tokens, cfg.dim, **factory))
        self.slot_embedding = nn.Parameter(torch.empty(cfg.num_tokens, model_width, **factory))
        self.in_proj = nn.Linear(cfg.dim, model_width, **factory)
        self.norm = nn.LayerNorm(model_width, elementwise_affine=False, eps=1e-6, **factory)
        self.out_proj = nn.Linear(model_width, cfg.dim, **factory)
        self.head_modulation = nn.Parameter(torch.empty(1, 2, model_width, **factory))

        nn.init.normal_(self.memory_init, std=0.02)
        nn.init.normal_(self.slot_embedding, std=0.02)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.zeros_(self.in_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.head_modulation, std=model_width ** -0.5)

    @property
    def num_tokens(self) -> int:
        return self.config.num_tokens

    @property
    def memory_dim(self) -> int:
        return self.config.dim

    def initial(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        return self.memory_init.unsqueeze(0).expand(batch_size, -1, -1).to(
            device=device, dtype=dtype
        ).clone()

    def embed(self, memory: torch.Tensor) -> torch.Tensor:
        expected = (self.num_tokens, self.memory_dim)
        if tuple(memory.shape[-2:]) != expected:
            raise ValueError(
                f"memory must end in {expected}, got {tuple(memory.shape)}"
            )
        return self.in_proj(memory) + self.slot_embedding.unsqueeze(0)

    def velocity(self, hidden: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        """Decode a memory flow/velocity prediction.

        ``time_embedding`` is Wan's pre-projection embedding [B, D] (or
        [B,1,D]).  The small modality head mirrors Wan's video head without
        pretending the 16 slots form a spatial frame.
        """
        if time_embedding.ndim == 2:
            time_embedding = time_embedding[:, None]
        scale_shift = self.head_modulation + time_embedding[:, :, None, :]
        shift, scale = scale_shift.chunk(2, dim=2)
        shift = shift.squeeze(2)
        scale = scale.squeeze(2)
        x = self.norm(hidden)
        x = x * (1 + scale) + shift
        return self.out_proj(x)


def iter_branch_lora_parameters(module: nn.Module) -> Iterable[nn.Parameter]:
    for child in module.modules():
        if isinstance(child, LoRAAdapter):
            yield from child.parameters()


def is_write_parameter_name(name: str) -> bool:
    return ".memory_write_lora." in name


def is_read_parameter_name(name: str) -> bool:
    return ".memory_read_lora." in name


def is_memory_structure_name(name: str) -> bool:
    return ".memory_interface." in name or name.startswith("memory_interface.")
