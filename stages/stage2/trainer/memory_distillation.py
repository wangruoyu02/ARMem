"""Serialized long-horizon DMD for the causal-Wan recurrent-memory model."""

from __future__ import annotations

import gc
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

from model import DMD
from common.utils.checkpoint import (
    extract_generator_state_dict,
    load_checkpoint,
    normalize_state_dict_keys,
)
from utils.dataset import TextDataset
from common.utils.distributed import EMA_FSDP, fsdp_state_dict, fsdp_wrap, launch_distributed_job
from utils.long_lora import inject_long_lora, is_long_lora_parameter
from common.utils.misc import set_seed
from wan.modules.causal_model import CausalWanAttentionBlock
from common.wan.memory import (
    is_memory_structure_name,
    is_read_parameter_name,
    is_write_parameter_name,
)
from common.wan.model import WanAttentionBlock


def _cycle(loader: DataLoader):
    epoch = 0
    while True:
        sampler = getattr(loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def _is_memory_key(name: str) -> bool:
    return (
        "memory_interface" in name
        or "memory_read_lora" in name
        or "memory_write_lora" in name
    )


def _align_wrapper_prefix(state: Mapping[str, torch.Tensor], target_keys: Iterable[str]):
    target = set(target_keys)
    source = dict(state)
    if target.intersection(source):
        return source
    added = {f"model.{key}": value for key, value in source.items()}
    if target.intersection(added):
        return added
    stripped = {
        key[len("model."):] if key.startswith("model.") else key: value
        for key, value in source.items()
    }
    if target.intersection(stripped):
        return stripped
    return source


def _can_partition_frames(total: int, choices: Iterable[int]) -> bool:
    """Whether ``total`` can be completed using the supplied segment sizes."""

    total = int(total)
    if total < 0:
        return False
    reachable = {0}
    for value in range(1, total + 1):
        if any(value - int(choice) in reachable for choice in choices):
            reachable.add(value)
    return total in reachable


class Trainer:
    """One shared 60-second timeline, advanced once per global step."""

    def __init__(self, config) -> None:
        self.config = config
        self._validate_config(config)
        if bool(getattr(config, "i2v", False)):
            raise NotImplementedError(
                "Wan readout_long_v008_v916 intentionally follows the chunk-wise "
                "Self-Forcing T2V topology; I2V is not silently emulated."
            )
        if not bool(getattr(config, "memory_enabled", True)):
            raise ValueError("readout_long_v008_v916 requires memory_enabled=true")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        launch_distributed_job()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.device = torch.device("cuda", self.local_rank)
        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.is_main_process = self.rank == 0
        self.step = 0

        seed = int(getattr(config, "seed", 42))
        if seed == 0:
            value = torch.randint(1, 10_000_000, (1,), device=self.device)
            dist.broadcast(value, src=0)
            seed = int(value.item())
            config.seed = seed

        # Newly injected memory/LoRA tensors must be identical before FSDP shards
        # them.  Upstream trainers used seed+rank too early while sync states was
        # disabled, producing a different global parameter on every run.
        model_init_seed = int(getattr(config, "model_init_seed", seed))
        set_seed(model_init_seed)
        self.model = DMD(config, device=self.device)
        # The paired short-stage payload has no long-stage adapter keys.  Load
        # it first, then inject fresh broad adapters without perturbing the
        # inherited function, and only then select trainable parameters.
        self._load_initial_weights()
        self._inject_long_lora()
        self._configure_trainability()
        self._configure_long_rope()

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            transformer_module={CausalWanAttentionBlock},
            cpu_offload=False,
        )
        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            transformer_module={WanAttentionBlock},
            cpu_offload=False,
        )
        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy,
            transformer_module={WanAttentionBlock},
            cpu_offload=False,
        )
        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=bool(getattr(config, "text_encoder_cpu_offload", False)),
        )
        if self.model.vae is None:
            raise RuntimeError(
                "serialized interior score windows require load_vae=true"
            )
        # Move the unsharded VAE only after the three diffusion models have
        # been sharded, avoiding a needless initialization-memory peak.
        self.model.vae.to(device=self.device, dtype=self.dtype)
        self.model.vae.eval().requires_grad_(False)
        self.model.real_score.eval()
        self.model.generator.eval()
        self.model.fake_score.eval()

        # Keep an optional EMA over the complete deployable generator.  It
        # ticks only when the generator optimizer steps; critic-only global
        # steps do not age it.
        self.generator_ema = None
        self.ema_weight = float(getattr(config, "ema_weight", 0.0))
        self.ema_start_step = int(getattr(config, "ema_start_step", 0))
        self._maybe_initialize_generator_ema()

        # Rank-specific randomness starts only after the shared module has been
        # initialized and sharded.
        set_seed(seed + self.rank)
        self._build_optimizers()
        self._build_dataloaders()
        self._unconditional_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._stream_episode_state: Optional[Dict[str, object]] = None
        self._stream_episode_count = 0

        self.output_path = Path(str(config.output_path)).expanduser()
        if self.is_main_process:
            self.output_path.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(config, self.output_path / "config.yaml")
        dist.barrier()

    @staticmethod
    def _validate_config(config) -> None:
        shape = list(config.image_or_video_shape)
        if len(shape) != 5 or int(shape[2]) != 16:
            raise ValueError(
                "image_or_video_shape must be Wan-native [B,F,16,H,W]"
            )
        if int(shape[3]) <= 0 or int(shape[4]) <= 0 or int(shape[3]) % 2 or int(shape[4]) % 2:
            raise ValueError(
                "image_or_video_shape latent H/W must be positive even values for "
                "Wan patch_size=(1,2,2)"
            )
        frames = int(shape[1])
        block = int(config.num_frame_per_block)
        sink = int(config.model_kwargs.sink_size)
        local = int(config.model_kwargs.local_attn_size)
        if frames % block:
            raise ValueError(
                "image_or_video_shape[1] must be divisible by num_frame_per_block"
            )
        total_frames = int(getattr(config, "stream_total_latent_frames", 240))
        teacher_max = int(getattr(config, "stream_teacher_max_latent_frames", 21))
        first_frames = int(
            getattr(config, "stream_first_segment_latent_frames", teacher_max)
        )
        new_choices = tuple(
            int(value)
            for value in getattr(config, "stream_new_latent_choices", [18, 21])
        )
        new_weights = tuple(
            float(value)
            for value in getattr(
                config, "stream_new_latent_weights", [1.0] * len(new_choices)
            )
        )
        min_new = int(getattr(config, "stream_min_new_latent_frames", 18))
        overlap = int(getattr(config, "stream_score_overlap_frames", 3))
        supervised_new = int(
            getattr(config, "stream_supervised_new_latent_frames", 18)
        )
        if str(getattr(config, "long_training_mode", "")) != (
            "serialized_stateful_episode_sgf_dmd"
        ):
            raise ValueError("invalid long_training_mode for readout_long_v008_v916")
        if str(getattr(config, "stream_state_ownership", "")) != "shared_same_segment":
            raise ValueError("stream_state_ownership must be shared_same_segment")
        if str(getattr(config, "stream_cache_state", "")) != "detached_boundary_sgf_replay_kv":
            raise ValueError("stream_cache_state must be detached_boundary_sgf_replay_kv")
        if not bool(getattr(config, "clean_first_block_memory_bootstrap", False)):
            raise ValueError("v916 requires clean_first_block_memory_bootstrap=true")
        if not bool(getattr(config, "stream_state_cpu_offload", False)):
            raise ValueError(
                "readout_long_v008_v916 requires stream_state_cpu_offload=true; "
                "the outgoing Pass1 dual K/V cache must not occupy CUDA during backward"
            )
        if not bool(getattr(config, "gradient_checkpointing", False)):
            raise ValueError(
                "readout_long_v008_v916 requires gradient_checkpointing=true; "
                "the 18/21-frame serial replay graph needs activation checkpointing"
            )
        if total_frames <= 0 or total_frames % block:
            raise ValueError(
                "stream_total_latent_frames must be a positive multiple of the Wan chunk"
            )
        if teacher_max != 21:
            raise ValueError(
                "readout_long_v008_v916 fixes the bidirectional score window to 21 "
                "latent frames, matching the inherited short-stage critic"
            )
        if frames != teacher_max or first_frames != teacher_max:
            raise ValueError(
                "image_or_video_shape[1] and the first segment must both be the "
                "fixed 21-latent score horizon"
            )
        if not new_choices or len(new_choices) != len(new_weights):
            raise ValueError("stream_new_latent_choices/weights must be non-empty and aligned")
        if any(value <= 0 or value % block for value in new_choices):
            raise ValueError("every stream_new_latent_choice must be a positive whole-chunk size")
        if any(value < min_new or value > teacher_max for value in new_choices):
            raise ValueError("stream new-frame choices must stay inside [min_new, 21]")
        if any(weight < 0 for weight in new_weights) or not any(
            weight > 0 for weight in new_weights
        ):
            raise ValueError("stream_new_latent_weights must be non-negative with positive mass")
        if min_new != 18 or overlap != 3 or 18 not in new_choices:
            raise ValueError(
                "LongLive-style training requires min_new=18, overlap=3, and an "
                "18-frame mature advance"
            )
        if supervised_new != 18:
            raise ValueError(
                "mature serialized segments must supervise exactly 18 new latent frames"
            )
        if total_frames < first_frames or not _can_partition_frames(
            total_frames - first_frames, new_choices
        ):
            raise ValueError(
                "the configured 60-second episode cannot terminate exactly with "
                f"first={first_frames}, choices={new_choices}, total={total_frames}"
            )
        if int(getattr(config, "num_training_frames", teacher_max)) != teacher_max:
            raise ValueError(
                "num_training_frames must equal stream_teacher_max_latent_frames; "
                "it describes the score-model horizon, not the 60-second episode"
            )
        # Preserve the short-v2 sink/recent topology in training and inference.
        if (block, sink, local) != (3, 3, 9):
            raise ValueError(
                "readout_long_v008_v916 requires num_frame_per_block=3, "
                "sink_size=3, local_attn_size=9 (unchanged v2 topology)"
            )
        if bool(getattr(config, "independent_first_frame", False)):
            raise ValueError("the released Wan chunk-wise topology has no independent first frame")
        if not bool(getattr(config, "same_step_across_blocks", True)):
            raise ValueError(
                "readout_long_v008_v916 requires one shared SGF exit timestep across blocks"
            )
        if str(getattr(config, "grad_mode", "")) != "self_gradient_forcing":
            raise ValueError("v916 requires grad_mode=self_gradient_forcing")
        if not bool(getattr(config, "self_gradient_forcing_match_context", True)):
            raise ValueError(
                "single-pass exit sampling requires matching the deployed cache exit"
            )
        if str(getattr(config, "self_gradient_forcing_cache_mode", "exit")) != "exit":
            raise ValueError(
                "readout_long_v008_v916 requires self_gradient_forcing_cache_mode=exit"
            )
        if str(getattr(config, "sgf_replay_mode", "")) not in {"full", "detached"}:
            raise ValueError("v916 requires full or detached SGF replay")
        if bool(getattr(config, "per_rank_exit_step", False)):
            raise ValueError("v916 requires synchronized exit steps for FSDP collectives")
        if not bool(getattr(config, "warp_denoising_step", False)):
            raise ValueError(
                "warp_denoising_step must be true for ode_init/causal_ode/causal_cd "
                "four-step checkpoints"
            )
        if int(getattr(config, "num_train_timestep", 0)) != 1000:
            raise ValueError(
                "readout_long_v008_v916 requires num_train_timestep=1000"
            )
        top_shift = float(getattr(config, "timestep_shift", 0.0))
        model_shift = float(getattr(config.model_kwargs, "timestep_shift", 0.0))
        score_shift = float(getattr(config, "score_timestep_shift", 8.0))
        if top_shift != 5.0 or model_shift != 5.0:
            raise ValueError(
                "the causal student and DMD noise scheduler must use Wan shift=5: "
                f"timestep_shift={top_shift}, model_kwargs.timestep_shift={model_shift}"
            )
        if score_shift != 8.0:
            raise ValueError(
                "paired short-stage real/fake wrappers use shift=8; "
                f"got score_timestep_shift={score_shift}"
            )
        if str(getattr(config, "denoising_loss_type", "")) != "flow":
            raise ValueError(
                "readout_long_v008_v916 requires denoising_loss_type=flow"
            )
        if getattr(config, "denoising_step_list_first_chunk", None) is not None:
            raise ValueError(
                "denoising_step_list_first_chunk is not implemented by the memory "
                "pipeline; leave it null"
            )
        if bool(getattr(config, "ts_schedule", False)) or bool(
            getattr(config, "ts_schedule_max", False)
        ):
            raise ValueError(
                "serialized generator/critic use the full score-timestep range; "
                "set ts_schedule=false and ts_schedule_max=false"
            )
        ema_weight = float(getattr(config, "ema_weight", 0.0))
        if ema_weight < 0.0 or ema_weight >= 1.0:
            raise ValueError("ema_weight must be 0 (disabled) or lie in (0,1)")
        if int(getattr(config, "ema_start_step", 0)) < 0:
            raise ValueError("ema_start_step must be non-negative")
        if int(getattr(config, "gradient_accumulation_steps", 1)) <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if int(getattr(config, "gradient_accumulation_steps", 1)) != 1:
            raise ValueError(
                "serialized shared-timeline training requires gradient_accumulation_steps=1"
            )
        if int(getattr(config, "dfake_gen_update_ratio", 5)) <= 0:
            raise ValueError("dfake_gen_update_ratio must be positive")
        if int(getattr(config, "long_critic_warmup_steps", 0)) < 0:
            raise ValueError("long_critic_warmup_steps must be non-negative")
        warmup_lr = float(getattr(config, "long_critic_warmup_lr", 0.0))
        if not math.isfinite(warmup_lr) or warmup_lr < 0:
            raise ValueError("long_critic_warmup_lr must be finite and non-negative (0=inherit)")
        if not 0 <= int(getattr(config, "context_noise", 0)) <= 1000:
            raise ValueError("context_noise must be an integer in [0,1000]")
        for name in ("log_iters", "save_iters", "gc_interval"):
            if int(getattr(config, name, 0)) <= 0:
                raise ValueError(f"{name} must be positive")
        if int(getattr(config, "save_iters", 0)) != 100:
            raise ValueError(
                "readout_long_v008_v916 fixes generator checkpoint cadence at "
                "100 global steps"
            )
        if bool(getattr(config, "readout_enabled", False)) or float(
            getattr(config, "readout_update_probability", 0.0)
        ) != 0.0:
            raise ValueError("the long stage disables the independent identity readout update")
        if bool(getattr(config, "save_critic", False)):
            raise ValueError("long checkpoints are generator-only; set save_critic=false")
        if int(getattr(config, "context_noise", 0)) != 0:
            raise ValueError("serialized raw context must remain clean; set context_noise=0")
        rope_horizon = int(getattr(config, "relative_rope_horizon_frames", frames))
        if rope_horizon != 21:
            raise ValueError(
                "relative_rope_horizon_frames must stay at the inherited 21-frame "
                "Wan training horizon"
            )
        score_tokens = teacher_max * (int(shape[3]) // 2) * (int(shape[4]) // 2)
        if score_tokens > 32760:
            raise ValueError(
                "bidirectional score window exceeds Wan's 32760-token limit: "
                f"got {score_tokens} tokens"
            )
        Trainer._critic_init_mode(config)
        if not bool(getattr(config, "load_vae", False)):
            raise ValueError("serialized non-origin score windows require load_vae=true")
        long_lora = getattr(config, "long_lora", None)
        mode = str(getattr(config, "train_mode", "long_lora")).lower()
        if mode not in {"long_lora", "memory_lora", "lora", "full"}:
            raise ValueError("train_mode must be long_lora, memory_lora, lora, or full")
        if mode == "long_lora" and not bool(getattr(long_lora, "enabled", False)):
            raise ValueError("train_mode=long_lora requires long_lora.enabled=true")
        if bool(getattr(long_lora, "enabled", False)):
            if int(getattr(long_lora, "rank", 0)) <= 0:
                raise ValueError("long_lora.rank must be positive")
            if float(getattr(long_lora, "alpha", 0.0)) <= 0:
                raise ValueError("long_lora.alpha must be positive")

    def _inject_long_lora(self) -> None:
        """Add fresh LongLive/Echo-style adapters after loading short weights."""

        lora = getattr(self.config, "long_lora", None)
        self.generator_long_lora_stats = None
        self.critic_long_lora_stats = None
        if not bool(getattr(lora, "enabled", False)):
            return
        kwargs = {
            "rank": int(lora.rank),
            "alpha": float(lora.alpha),
            "dropout": float(getattr(lora, "dropout", 0.0)),
        }
        self.generator_long_lora_stats = inject_long_lora(
            self.model.generator.model,
            block_class_names=("CausalWanAttentionBlock",),
            **kwargs,
        )
        self.critic_long_lora_stats = inject_long_lora(
            self.model.fake_score.model,
            block_class_names=("WanAttentionBlock",),
            **kwargs,
        )
        if self.is_main_process:
            print(
                "[long LoRA] "
                f"generator={self.generator_long_lora_stats.target_linear_count} Linear/"
                f"{self.generator_long_lora_stats.lora_parameter_count / 1e6:.2f}M, "
                f"critic={self.critic_long_lora_stats.target_linear_count} Linear/"
                f"{self.critic_long_lora_stats.lora_parameter_count / 1e6:.2f}M, "
                f"rank={kwargs['rank']} alpha={kwargs['alpha']}",
                flush=True,
            )

    def _configure_long_rope(self) -> None:
        """Enable top-aligned relative RoPE before FSDP wrapping.

        For positions 0..20 this is identical to the short stage. Beyond frame
        20, sink positions remain fixed and recent/current positions are mapped
        to the top of the trained 21-latent range, matching sweep inference.
        """

        horizon = int(getattr(self.config, "relative_rope_horizon_frames", 21))
        sink = int(self.config.model_kwargs.sink_size)
        for block in self.model.generator.model.blocks:
            attention = block.self_attn
            attention.kv_rope_relative = True
            attention.kv_cache_train_frames = horizon
            attention.kv_cache_max_frames = horizon
            attention.kv_cache_sink = sink
            attention.kv_cache_position_mode = "top_aligned"

    def _configure_trainability(self) -> None:
        """Freeze backbones for the default broad-LoRA long-stage update."""

        mode = str(getattr(self.config, "train_mode", "long_lora")).lower()
        memory_only = mode in {"memory_lora", "lora"}
        for name, parameter in self.model.generator.named_parameters():
            train = (
                mode == "full"
                or _is_memory_key(name)
                or (mode == "long_lora" and is_long_lora_parameter(name))
            )
            parameter.requires_grad_(train)
        for name, parameter in self.model.fake_score.named_parameters():
            train = (
                mode == "full"
                or memory_only
                or (mode == "long_lora" and is_long_lora_parameter(name))
            )
            parameter.requires_grad_(train)
        self.model.real_score.requires_grad_(False)
        self.model.text_encoder.requires_grad_(False)

    def _load_module_state(
        self,
        module: torch.nn.Module,
        state: Mapping[str, torch.Tensor],
        *,
        allow_parent_memory_missing: bool,
        label: str,
    ) -> None:
        aligned = _align_wrapper_prefix(state, module.state_dict().keys())
        incompatible = module.load_state_dict(aligned, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if allow_parent_memory_missing:
            bad_missing = [key for key in missing if not _is_memory_key(key)]
        else:
            bad_missing = missing
        if bad_missing or unexpected:
            raise RuntimeError(
                f"{label} checkpoint is incompatible: missing={bad_missing[:20]} "
                f"unexpected={unexpected[:20]}"
            )
        if self.is_main_process:
            print(
                f"[checkpoint] loaded {label}; parent_missing_memory={len(missing) if allow_parent_memory_missing else 0}",
                flush=True,
            )

    @staticmethod
    def _critic_init_mode(config) -> str:
        mode = str(getattr(config, "critic_init", "paired")).strip().lower()
        if mode not in {"paired", "base"}:
            raise ValueError("critic_init must be paired or base")
        if mode == "paired":
            if not bool(getattr(config, "require_critic_ckpt", False)):
                raise ValueError("critic_init=paired requires require_critic_ckpt=true")
        else:
            if bool(getattr(config, "require_critic_ckpt", False)) or getattr(config, "critic_ckpt", None):
                raise ValueError("critic_init=base requires empty critic_ckpt and require_critic_ckpt=false")
            if not getattr(config, "fake_model_path", None):
                raise ValueError("critic_init=base requires an explicit pretrained fake_model_path")
        return mode

    def _load_initial_weights(self) -> None:
        requested = str(self.config.generator_weights).strip().lower()
        if requested not in {"online", "generator", "ema", "generator_ema"}:
            raise ValueError("long continuation requires explicit online or ema generator weights (not auto)")
        critic_mode = self._critic_init_mode(self.config)
        path = str(getattr(self.config, "generator_ckpt", "") or "")
        if not path:
            raise ValueError("generator_ckpt is required and must contain paired v011 weights")
        outer = load_checkpoint(path)
        state, info = extract_generator_state_dict(
            outer,
            str(getattr(self.config, "generator_weights", "auto")),
            expected_kind="memory",
            return_info=True,
        )
        self.source_generator_weight_key = info.source_key
        generator_label = "ema" if requested in {"ema", "generator_ema"} else "online"
        self.source_generator_critic_pairing = f"{generator_label}_generator_with_{'base' if critic_mode == 'base' else 'online'}_critic"
        if self.is_main_process:
            critic_label = (f"pretrained bidirectional Wan 1.3B at {self.config.fake_model_path}"
                            if critic_mode == "base" else "the same file's online critic")
            print(
                f"[checkpoint] initializing generator from {info.source_key} and critic from {critic_label}. "
                "This does not guarantee a distribution-matched pair; "
                f"critic-only warm-up={int(getattr(self.config, 'long_critic_warmup_steps', 0))} steps. "
                "No short-stage optimizer or EMA update history is resumed.",
                flush=True,
            )
        self._load_module_state(
            self.model.generator,
            state,
            allow_parent_memory_missing=False,
            label=f"generator/{info.source_key}/{info.checkpoint_kind}",
        )

        critic_path = str(getattr(self.config, "critic_ckpt", "") or "")
        if critic_mode == "paired":
            if not critic_path:
                raise ValueError("critic_ckpt is required for paired long-stage initialization")
            if Path(path).expanduser().resolve() != Path(critic_path).expanduser().resolve():
                raise ValueError("generator_ckpt and critic_ckpt must point to the same paired short-stage model.pt")
            # Reuse the same mmap payload; never silently replace a missing critic with a base model.
            raw_critic = outer.get("critic") if isinstance(outer, Mapping) else None
            if not isinstance(raw_critic, Mapping) or not raw_critic:
                raise RuntimeError("requested paired critic initialization, but no critic state was found")
            self._load_module_state(
                self.model.fake_score,
                normalize_state_dict_keys(raw_critic),
                allow_parent_memory_missing=False,
                label="fake-score critic",
            )
        # base: BaseModel already loaded fake_score with WanModel.from_pretrained(fake_model_path).
        # Deliberately do not touch it, even when the source generator file contains a critic.
        self.source_critic_init = critic_mode
        self.source_critic_model_path = str(getattr(self.config, "fake_model_path", ""))

        generation_config = outer.get("generation_config") if isinstance(outer, Mapping) else None
        parent_sink = int(getattr(self.config, "parent_sink_size", 3))
        parent_local = int(getattr(self.config, "parent_local_attn_size", 9))
        expected = {
            "num_frame_per_block": int(self.config.num_frame_per_block),
            "sink_size": parent_sink,
            "local_attn_size": parent_local,
            "num_memory_tokens": int(self.config.num_memory_tokens),
            "memory_dim": int(self.config.memory_dim),
            "first_write_block": 0,
            "clean_first_block_memory_bootstrap": True,
            "memory_write_policy": "bootstrap_after_clean_first_block",
            "current_reads_noisy_memory": False,
        }
        if not isinstance(generation_config, Mapping):
            raise RuntimeError(
                "paired short-stage checkpoint is missing generation_config; "
                "its memory/cache topology cannot be verified"
            )
        self.source_memory_policy_migration = "none"
        # v1 and v2 have identical parameter layouts, but a different first-write
        # schedule. Accept only the known v1 contract under an explicit opt-in;
        # never silently relax the dimensions/cache/noisy-memory checks below.
        if (
            bool(getattr(self.config, "allow_v1_bootstrap_migration", False))
            and generation_config.get("first_write_block") == 1
            and generation_config.get("clean_first_block_memory_bootstrap", False) is False
            and "memory_write_policy" not in generation_config
        ):
            expected["first_write_block"] = 1
            expected.pop("clean_first_block_memory_bootstrap")
            expected.pop("memory_write_policy")
            self.source_memory_policy_migration = "delayed_first_write_to_clean_first_block_bootstrap"
            if self.is_main_process:
                print(
                    "[checkpoint] explicit v1 -> v2 bootstrap migration: loaded "
                    f"{info.source_key}, critic_init={critic_mode}; runtime bootstraps memory after clean block 0",
                    flush=True,
                )
        missing_contract = [key for key in expected if key not in generation_config]
        if missing_contract:
            raise RuntimeError(
                "paired checkpoint generation_config is incomplete: "
                f"missing={missing_contract}"
            )
        mismatch = {
            key: (generation_config.get(key), value)
            for key, value in expected.items()
            if generation_config.get(key) != value
        }
        if mismatch:
            raise RuntimeError(f"paired checkpoint memory topology mismatch: {mismatch}")
        runtime_sink = int(self.config.model_kwargs.sink_size)
        runtime_local = int(self.config.model_kwargs.local_attn_size)
        if (parent_sink, parent_local) != (runtime_sink, runtime_local):
            raise RuntimeError(
                "v916 preserves short-v2 cache topology: "
                f"parent={(parent_sink, parent_local)} runtime={(runtime_sink, runtime_local)}"
            )
        self.source_generator_checkpoint = path
        self.source_critic_checkpoint = critic_path or None

    def _build_optimizers(self) -> None:
        base_lr = float(getattr(self.config, "base_lr", getattr(self.config, "lr", 2e-6)))
        memory_branch_lr = float(getattr(self.config, "lora_lr", 1e-5))
        memory_lr = float(getattr(self.config, "memory_lr", memory_branch_lr))
        long_lora_cfg = getattr(self.config, "long_lora", None)
        long_lora_lr = float(getattr(long_lora_cfg, "generator_lr", 1e-5))
        groups = {"base": [], "long_lora": [], "memory_lora": [], "memory": []}
        self._generator_named_parameters = list(self.model.generator.named_parameters())
        for name, parameter in self._generator_named_parameters:
            if not parameter.requires_grad:
                continue
            if is_memory_structure_name(name):
                groups["memory"].append(parameter)
            elif is_read_parameter_name(name) or is_write_parameter_name(name):
                groups["memory_lora"].append(parameter)
            elif is_long_lora_parameter(name):
                groups["long_lora"].append(parameter)
            else:
                groups["base"].append(parameter)
        if not groups["memory"] or not groups["memory_lora"]:
            raise RuntimeError("memory interface or READ/WRITE LoRA parameters were not found")
        mode = str(self.config.train_mode).lower()
        if mode == "full" and not groups["base"]:
            raise RuntimeError("train_mode=full exposed no backbone parameters")
        if mode == "long_lora" and not groups["long_lora"]:
            raise RuntimeError("train_mode=long_lora exposed no broad generator LoRA")
        param_groups = [
            {"params": values, "lr": lr, "name": name}
            for name, values, lr in (
                ("base", groups["base"], base_lr),
                ("long_lora", groups["long_lora"], long_lora_lr),
                ("memory_lora", groups["memory_lora"], memory_branch_lr),
                ("memory", groups["memory"], memory_lr),
            )
            if values
        ]
        self.generator_optimizer = torch.optim.AdamW(
            param_groups,
            betas=(float(self.config.beta1), float(self.config.beta2)),
            weight_decay=float(self.config.weight_decay),
        )
        critic_parameters = [
            (name, parameter)
            for name, parameter in self.model.fake_score.named_parameters()
            if parameter.requires_grad
        ]
        if not critic_parameters:
            raise RuntimeError("fake-score critic exposes no trainable parameters")
        if mode == "long_lora" and any(
            not is_long_lora_parameter(name) for name, _ in critic_parameters
        ):
            raise RuntimeError("train_mode=long_lora unexpectedly unfroze critic backbone")
        critic_lr = float(
            getattr(
                long_lora_cfg,
                "critic_lr",
                getattr(self.config, "critic_lr", getattr(self.config, "lr_critic", base_lr)),
            )
            if mode == "long_lora"
            else getattr(self.config, "critic_lr", getattr(self.config, "lr_critic", base_lr))
        )
        self.critic_optimizer = torch.optim.AdamW(
            [parameter for _, parameter in critic_parameters],
            lr=critic_lr,
            betas=(float(self.config.beta1_critic), float(self.config.beta2_critic)),
            weight_decay=float(self.config.weight_decay),
        )
        active_critic_lr = self._set_critic_learning_rate()
        if self.is_main_process:
            counts = {key: sum(p.numel() for p in value) / 1e6 for key, value in groups.items()}
            print(
                "[optimizer] "
                + " ".join(f"{key}={value:.2f}M" for key, value in counts.items())
                + f" critic={sum(p.numel() for _, p in critic_parameters) / 1e6:.2f}M"
                + f" critic_lr={active_critic_lr:.2e} main_critic_lr={critic_lr:.2e}",
                flush=True,
            )

    def _set_critic_learning_rate(self) -> float:
        warmup = int(getattr(self.config, "long_critic_warmup_steps", 0))
        warmup_lr = float(getattr(self.config, "long_critic_warmup_lr", 0.0))
        for group in self.critic_optimizer.param_groups:
            # Keep the selected full/LoRA main LR, not the temporary warm-up value.
            main_lr = group.setdefault("long_main_lr", group["lr"])
            group["lr"] = warmup_lr if self.step < warmup and warmup_lr > 0 else main_lr
        return float(self.critic_optimizer.param_groups[0]["lr"])

    def _build_dataloaders(self) -> None:
        dataset = TextDataset(str(self.config.data_path))
        if len(dataset) < self.world_size:
            raise ValueError(
                f"prompt dataset has {len(dataset)} rows, smaller than world size {self.world_size}"
            )
        sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
        loader = DataLoader(
            dataset,
            batch_size=int(self.config.batch_size),
            sampler=sampler,
            num_workers=int(getattr(self.config, "num_workers", 4)),
            pin_memory=True,
            persistent_workers=int(getattr(self.config, "num_workers", 4)) > 0,
        )
        self.dataloader = _cycle(loader)

    def _maybe_initialize_generator_ema(self) -> bool:
        """Create a hard snapshot once the configured global step is reached."""

        if (
            self.generator_ema is None
            and self.ema_weight > 0.0
            and self.step >= self.ema_start_step
        ):
            self.generator_ema = EMA_FSDP(
                self.model.generator,
                decay=self.ema_weight,
            )
            if self.is_main_process:
                print(
                    f"[EMA] initialized at global_step={self.step} "
                    f"decay={self.ema_weight}",
                    flush=True,
                )
            return True
        return False

    def _update_generator_ema(self) -> None:
        """Tick EMA after a generator update, never on critic-only steps."""

        if self.generator_ema is not None:
            self.generator_ema.update(self.model.generator)

    def _encode(self, prompts) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self.model.text_encoder(text_prompts=list(prompts))

    def _unconditional(self, batch: int) -> Dict[str, torch.Tensor]:
        if batch not in self._unconditional_cache:
            self._unconditional_cache[batch] = {
                key: value.detach()
                for key, value in self._encode([str(self.config.negative_prompt)] * batch).items()
            }
        return self._unconditional_cache[batch]

    def _shape(self, batch: int):
        shape = list(self.config.image_or_video_shape)
        shape[0] = batch
        return shape

    def _start_stream_episode(self) -> Dict[str, object]:
        """Allocate one prompt-conditioned, rank-local 60-second timeline."""

        batch = next(self.dataloader)
        prompts = list(batch["prompts"])
        conditional = {
            key: value.detach() for key, value in self._encode(prompts).items()
        }
        episode = {
            "episode_index": self._stream_episode_count,
            "prompts": prompts,
            "conditional_dict": conditional,
            "rollout_state": None,
        }
        self._stream_episode_count += 1
        self._stream_episode_state = episode
        return episode

    def _stream_episode(self) -> Dict[str, object]:
        episode = self._stream_episode_state
        state = None if episode is None else episode.get("rollout_state")
        if episode is None or (
            isinstance(state, Mapping) and bool(state.get("complete", False))
        ):
            episode = self._start_stream_episode()
        return episode

    def _choose_segment_frames(self, episode_state: Optional[Mapping[str, object]]) -> int:
        """Choose a rank-synchronized, end-aware 18/21-frame advance."""

        total = int(self.config.stream_total_latent_frames)
        block = int(self.config.num_frame_per_block)
        generated = (
            0
            if episode_state is None
            else int(episode_state["next_block"]) * block
        )
        remaining = total - generated
        if remaining <= 0:
            raise ValueError("cannot select a segment for a completed episode")
        if generated == 0:
            selected = int(self.config.stream_first_segment_latent_frames)
            if selected > remaining:
                raise ValueError("first stream segment overruns the episode")
            return selected

        choices = tuple(int(v) for v in self.config.stream_new_latent_choices)
        weights = tuple(float(v) for v in self.config.stream_new_latent_weights)
        candidates = [
            (choice, weight)
            for choice, weight in zip(choices, weights)
            if choice <= remaining
            and _can_partition_frames(remaining - choice, choices)
        ]
        if not candidates:
            raise RuntimeError(
                f"no reachable stream advance from generated={generated}, remaining={remaining}"
            )
        if len(candidates) == 1:
            selected = candidates[0][0]
        else:
            if not dist.is_initialized() or dist.get_rank() == 0:
                probability = torch.tensor(
                    [weight for _, weight in candidates],
                    device=self.device,
                    dtype=torch.float32,
                )
                if not bool((probability > 0).any()):
                    probability.fill_(1.0)
                index = int(torch.multinomial(probability, 1).item())
                selected = int(candidates[index][0])
            else:
                selected = 0
        if dist.is_initialized():
            value = torch.tensor(selected, device=self.device, dtype=torch.int64)
            dist.broadcast(value, src=0)
            selected = int(value.item())
        return selected

    def _rollout_stream_segment(
        self,
        episode: Mapping[str, object],
        *,
        with_grad: bool,
    ):
        shape = self._shape(len(episode["prompts"]))
        segment_frames = self._choose_segment_frames(episode["rollout_state"])
        score_context_frames = int(self.config.stream_teacher_max_latent_frames) - segment_frames
        return self.model.serialized_rollout(
            batch_size=int(shape[0]),
            latent_height=int(shape[3]),
            latent_width=int(shape[4]),
            segment_frames=segment_frames,
            total_frames=int(self.config.stream_total_latent_frames),
            conditional_dict=episode["conditional_dict"],
            episode_state=episode["rollout_state"],
            score_context_frames=score_context_frames,
            with_grad=with_grad,
        )

    def train_one_step(self) -> Dict[str, float]:
        """Advance exactly one shared segment and update critic once.

        Generator DMD and critic regression consume the same Pass1 exit
        sample.  Both backward passes finish before either optimizer mutates
        weights, and the episode cursor is committed exactly once.
        """

        ratio = int(getattr(self.config, "dfake_gen_update_ratio", 5))
        warmup = int(getattr(self.config, "long_critic_warmup_steps", 0))
        critic_lr = self._set_critic_learning_rate()
        if warmup > 0 and self.step == warmup:
            self._stream_episode_state = None
            if self.is_main_process:
                print("[long] critic warm-up complete; reset shared episode", flush=True)
        generator_step = self.step >= warmup and (self.step - warmup) % ratio == 0
        episode = self._stream_episode()
        incoming = episode["rollout_state"]
        start_block = 0 if incoming is None else int(incoming["next_block"])
        conditional = episode["conditional_dict"]
        batch = len(episode["prompts"])

        # Clear both sets every global step; otherwise a critic-only step could
        # leave stale generator gradients resident until the next cadence point.
        self.generator_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)

        self.model.generator.eval()
        self.model.fake_score.train()
        rollout = self._rollout_stream_segment(episode, with_grad=generator_step)
        metrics: Dict[str, float] = {
            "episode": float(episode["episode_index"]),
            "start_block": float(start_block),
            "next_block": float(rollout.next_state["next_block"]),
            "score_frames": float(rollout.score_video.shape[1]),
            "score_context": float(rollout.context_frames),
            "new_frames": float(rollout.new_frames),
            "supervised_frames": float(rollout.supervised_frames),
            "score_start": float(rollout.score_start_frame),
            "critic_lr": critic_lr,
        }

        generator_loss = None
        generator_metrics = None
        if generator_step:
            generator_loss, generator_metrics = self.model.serialized_generator_loss(
                rollout,
                conditional_dict=conditional,
                unconditional_dict=self._unconditional(batch),
            )
            generator_loss.backward()

        critic_loss, critic_metrics = self.model.serialized_critic_loss(
            rollout,
            conditional_dict=conditional,
        )
        critic_loss.backward()

        # Both losses were evaluated with pre-update parameters. Only now step.
        if generator_step:
            generator_grad = self.model.generator.clip_grad_norm_(
                float(getattr(self.config, "max_grad_norm_generator", 1.0))
            )
            self.generator_optimizer.step()
            self._update_generator_ema()
            metrics.update(
                {
                    "generator_loss": float(generator_loss.detach()),
                    "generator_grad_norm": float(generator_grad),
                    "dmd_gradient": float(
                        generator_metrics["dmdtrain_gradient_norm"].float().mean()
                    ),
                }
            )
        critic_grad = self.model.fake_score.clip_grad_norm_(
            float(getattr(self.config, "max_grad_norm_critic", 1.0))
        )
        self.critic_optimizer.step()
        metrics.update(
            {
                "critic_loss": float(critic_loss.detach()),
                "critic_grad_norm": float(critic_grad),
                "critic_t": float(critic_metrics["critic_timestep"].float().mean()),
            }
        )

        # The single rollout owns the deployed timeline. Never advance again
        # for the critic on a generator step.
        episode["rollout_state"] = rollout.next_state
        return metrics

    def save(self) -> None:
        generator = fsdp_state_dict(self.model.generator)
        generator_ema = (
            self.generator_ema.full_state_dict(self.model.generator)
            if self.generator_ema is not None
            else None
        )
        if self.is_main_process:
            folder = self.output_path / f"checkpoint_{self.step:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            payload = {
                "generator": generator,
                "generator_ema": generator_ema,
                "critic_included": False,
                "ema_included": generator_ema is not None,
                "ema_weight": self.ema_weight,
                "ema_start_step": self.ema_start_step,
                "ema_num_updates": (
                    int(self.generator_ema.num_updates)
                    if self.generator_ema is not None
                    else 0
                ),
                "ema_parameter_scope": "complete_generator",
                "step": self.step,
                "train_mode": str(self.config.train_mode),
                "generator_source": "online",
                "experiment": "causalwan/readout_long_v008_v916",
                "parent_generator_checkpoint": self.source_generator_checkpoint,
                "parent_generator_weights": str(self.config.generator_weights),
                "parent_generator_weight_key": getattr(
                    self, "source_generator_weight_key", str(self.config.generator_weights)
                ),
                "parent_generator_critic_pairing": getattr(
                    self, "source_generator_critic_pairing", "unknown"
                ),
                "parent_critic_checkpoint": self.source_critic_checkpoint,
                "parent_critic_weights": "pretrained_base" if getattr(self, "source_critic_init", "paired") == "base" else "critic",
                "critic_init": getattr(self, "source_critic_init", "paired"),
                "critic_pretrained_model_path": getattr(self, "source_critic_model_path", None),
                "long_critic_warmup_steps": int(
                    getattr(self.config, "long_critic_warmup_steps", 0)
                ),
                "long_critic_warmup_lr": float(getattr(self.config, "long_critic_warmup_lr", 0.0)),
                "long_training_mode": str(self.config.long_training_mode),
                "generation_config": {
                    "num_frame_per_block": int(self.config.num_frame_per_block),
                    "sink_size": int(self.config.model_kwargs.sink_size),
                    "local_attn_size": int(self.config.model_kwargs.local_attn_size),
                    "num_memory_tokens": int(self.config.num_memory_tokens),
                    "memory_dim": int(self.config.memory_dim),
                    "first_write_block": 0,
                    "clean_first_block_memory_bootstrap": True,
                    "memory_write_policy": "bootstrap_after_clean_first_block",
                    "current_reads_noisy_memory": False,
                    "relative_rope_horizon_frames": int(
                        self.config.relative_rope_horizon_frames
                    ),
                    "stream_total_latent_frames": int(
                        self.config.stream_total_latent_frames
                    ),
                    "stream_first_segment_latent_frames": int(
                        self.config.stream_first_segment_latent_frames
                    ),
                    "stream_new_latent_choices": [
                        int(value) for value in self.config.stream_new_latent_choices
                    ],
                    "stream_new_latent_weights": [
                        float(value) for value in self.config.stream_new_latent_weights
                    ],
                    "stream_min_new_latent_frames": int(
                        self.config.stream_min_new_latent_frames
                    ),
                    "stream_score_overlap_frames": int(
                        self.config.stream_score_overlap_frames
                    ),
                    "stream_supervised_new_latent_frames": int(
                        self.config.stream_supervised_new_latent_frames
                    ),
                    "stream_teacher_max_latent_frames": int(
                        self.config.stream_teacher_max_latent_frames
                    ),
                    "stream_state_ownership": "shared_same_segment",
                    "stream_cache_state": "detached_boundary_sgf_replay_kv",
                    "stream_boundary_gradient": (
                        "detached_kv_video_and_memory_between_segments_"
                        "memory_bptt_and_reencoded_context_kv_inside_segment"
                    ),
                    "sgf_replay_mode": str(self.config.sgf_replay_mode),
                    "origin_supervised_frames": 21,
                    "score_boundary_encoding": "wan_temporal_vae_image_latent",
                    "student_timestep_shift": float(self.config.timestep_shift),
                    "score_wrapper_timestep_shift": float(
                        self.config.score_timestep_shift
                    ),
                    "critic_flow_contract": "wrapper_x0_to_student_scheduler_flow",
                    "parent_sink_size": int(self.config.parent_sink_size),
                    "parent_local_attn_size": int(self.config.parent_local_attn_size),
                    "cache_topology_migration": "none",
                    "source_memory_policy_migration": getattr(
                        self, "source_memory_policy_migration", "none"
                    ),
                    "long_lora": {
                        "enabled": bool(self.config.long_lora.enabled),
                        "rank": int(self.config.long_lora.rank),
                        "alpha": float(self.config.long_lora.alpha),
                        "dropout": float(self.config.long_lora.dropout),
                        "generator_block": "CausalWanAttentionBlock/all_Linear",
                        "critic_block": "WanAttentionBlock/all_Linear",
                    },
                },
                "config": OmegaConf.to_container(self.config, resolve=True),
            }
            destination = folder / "model.pt"
            temporary = folder / "model.pt.tmp"
            torch.save(payload, temporary)
            os.replace(temporary, destination)
            print(
                f"[checkpoint] saved {destination} "
                f"(online=True ema={generator_ema is not None} critic=False)",
                flush=True,
            )
        dist.barrier()

    def train(self) -> None:
        max_steps = int(getattr(self.config, "max_steps", -1))
        log_iters = int(getattr(self.config, "log_iters", 20))
        save_iters = int(getattr(self.config, "save_iters", 100))
        started = time.time()
        while max_steps < 0 or self.step < max_steps:
            metrics = self.train_one_step()
            self.step += 1

            # With a delayed start, create a hard snapshot at the boundary;
            # the next generator event performs its first decayed update.
            self._maybe_initialize_generator_ema()

            if self.is_main_process and (self.step <= 10 or self.step % log_iters == 0):
                summary = " ".join(f"{key}={value:.5g}" for key, value in metrics.items())
                print(f"[Step {self.step}] {summary} elapsed={time.time() - started:.1f}s", flush=True)
            if not bool(getattr(self.config, "no_save", False)) and self.step % save_iters == 0:
                self.save()
            if self.step % int(getattr(self.config, "gc_interval", 100)) == 0:
                gc.collect()
                torch.cuda.empty_cache()
        if (
            self.step > 0
            and not bool(getattr(self.config, "no_save", False))
            and self.step % save_iters != 0
        ):
            self.save()


__all__ = ["Trainer"]
