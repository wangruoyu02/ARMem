"""Distributed DMD trainer for the causal-Wan v011 memory experiment."""

from __future__ import annotations

import contextlib
import gc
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
from utils.dataset import (
    ReadoutPtFeatureDataset,
    TextDataset,
    readout_pt_collate,
)
from common.utils.distributed import EMA_FSDP, fsdp_state_dict, fsdp_wrap, launch_distributed_job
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


class Trainer:
    """v011 cadence: generator every N steps, optional readout, critic every step."""

    def __init__(self, config) -> None:
        self.config = config
        self._validate_config(config)
        if not bool(getattr(config, "memory_enabled", True)):
            raise ValueError("readout_v011_critic_readout requires memory_enabled=true")
        self.first_frame_conditioning_p = (
            1.0
            if bool(getattr(config, "i2v", False))
            else float(getattr(config, "first_frame_conditioning_p", 0.0))
        )
        self.i2v_warmup_steps = int(getattr(config, "i2v_warmup_steps", 0))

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
        if self.is_main_process and self.first_frame_conditioning_p > 0.0:
            print(
                "[I2V score] clean frame0 is visible to the bidirectional T2V "
                "real/fake score; their global AdaLN uses the generated-frame "
                "timestep, and frame0 is excluded from normalization/loss. This "
                "is a documented T2V-score approximation, not a native Wan-I2V score.",
                flush=True,
            )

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
        self._configure_generator_trainability()
        self._load_initial_weights()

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
        self.model.real_score.eval()
        self.model.generator.eval()
        self.model.fake_score.eval()

        # One EMA covers the complete inference generator: shared DiT,
        # READ/WRITE LoRA, and the memory interface.  It is created lazily at
        # the configured global step and ticks only after a complete generator
        # event (DMD plus the optional isolated readout update).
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
        self._empty_cache: Dict[int, Dict[str, torch.Tensor]] = {}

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
        frames = int(config.num_training_frames)
        block = int(config.num_frame_per_block)
        sink = int(config.model_kwargs.sink_size)
        local = int(config.model_kwargs.local_attn_size)
        if int(shape[1]) != frames or frames % block:
            raise ValueError(
                "num_training_frames must match image_or_video_shape[1] and be "
                "divisible by num_frame_per_block"
            )
        if frames != 21:
            raise ValueError(
                "readout_v011_critic_readout is the official 21-latent-frame short stage; "
                "long-horizon training requires a separate replay design"
            )
        # This experiment deliberately fixes the released chunk-wise Wan
        # topology instead of silently inventing a new cache geometry.
        if (block, sink, local) != (3, 3, 9):
            raise ValueError(
                "readout_v011_critic_readout requires Self-Forcing geometry: "
                "num_frame_per_block=3, sink_size=3, local_attn_size=9"
            )
        if bool(getattr(config, "independent_first_frame", False)):
            raise ValueError(
                "independent_first_frame is the unsupported legacy in-block layout; "
                "paired I2V replaces frame0 within chunk 0 through an isolated clean cache"
            )
        if not bool(getattr(config, "same_step_across_blocks", True)):
            raise ValueError(
                "readout_v011_critic_readout requires one shared SGF exit timestep across blocks"
            )
        if str(getattr(config, "grad_mode", "self_gradient_forcing")) != "self_gradient_forcing":
            raise ValueError("readout_v011_critic_readout only supports grad_mode=self_gradient_forcing")
        if not bool(getattr(config, "self_gradient_forcing_match_context", True)):
            raise ValueError(
                "self_gradient_forcing_match_context=false is not implemented by the "
                "memory replay; keep it true"
            )
        if str(getattr(config, "self_gradient_forcing_cache_mode", "exit")) != "exit":
            raise ValueError(
                "readout_v011_critic_readout requires self_gradient_forcing_cache_mode=exit "
                "so Pass1 context and Pass2 replay use the same state"
            )
        if not bool(getattr(config, "warp_denoising_step", False)):
            raise ValueError(
                "warp_denoising_step must be true for ode_init/causal_ode/causal_cd "
                "four-step checkpoints"
            )
        if getattr(config, "denoising_step_list_first_chunk", None) is not None:
            raise ValueError(
                "denoising_step_list_first_chunk is not implemented by the memory SGF "
                "pipeline; leave it null"
            )
        ema_weight = float(getattr(config, "ema_weight", 0.0))
        if ema_weight < 0.0 or ema_weight >= 1.0:
            raise ValueError("ema_weight must satisfy 0 <= ema_weight < 1")
        if int(getattr(config, "ema_start_step", 0)) < 0:
            raise ValueError("ema_start_step must be non-negative")
        if int(getattr(config, "gradient_accumulation_steps", 1)) <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if int(getattr(config, "dfake_gen_update_ratio", 5)) <= 0:
            raise ValueError("dfake_gen_update_ratio must be positive")
        if int(getattr(config, "critic_warmup_steps", 0)) < 0:
            raise ValueError("critic_warmup_steps must be non-negative")
        first_frame_p = float(getattr(config, "first_frame_conditioning_p", 0.0))
        if not 0.0 <= first_frame_p <= 1.0:
            raise ValueError("first_frame_conditioning_p must be in [0,1]")
        if int(getattr(config, "i2v_warmup_steps", 0)) < 0:
            raise ValueError("i2v_warmup_steps must be non-negative")
        score_mode = str(
            getattr(config, "i2v_score_mode", "clean_anchor_global_t")
        )
        if score_mode != "clean_anchor_global_t":
            raise ValueError(
                "i2v_score_mode must be clean_anchor_global_t for the available "
                "Wan T2V real/fake score models"
            )
        if not 0 <= int(getattr(config, "context_noise", 0)) <= 1000:
            raise ValueError("context_noise must be an integer in [0,1000]")
        for name in ("log_iters", "save_iters", "gc_interval"):
            if int(getattr(config, name, 0)) <= 0:
                raise ValueError(f"{name} must be positive")
        readout_probability = float(getattr(config, "readout_update_probability", 0.0))
        if not 0.0 <= readout_probability <= 1.0:
            raise ValueError("readout_update_probability must be in [0,1]")
        rope_horizon = int(getattr(config, "relative_rope_horizon_frames", frames))
        if rope_horizon < local + sink:
            raise ValueError(
                "relative_rope_horizon_frames must fit sink plus the rolling "
                f"attention window ({sink + local})"
            )
        if bool(getattr(config, "readout_enabled", False)):
            probes = int(getattr(config, "readout_num_probes", 1))
            capacity = frames // block - 2
            if probes <= 0 or probes > capacity:
                raise ValueError(
                    f"readout_num_probes must be in [1,{capacity}] for this delayed-write horizon"
                )
            sigma_min = float(config.readout_min_sigma)
            sigma_max = float(config.readout_max_sigma)
            if not 0.0 <= sigma_min <= sigma_max <= 1.0:
                raise ValueError("readout sigma range must satisfy 0 <= min <= max <= 1")

    def _configure_generator_trainability(self) -> None:
        mode = str(getattr(self.config, "train_mode", "full")).lower()
        if mode not in {"full", "lora"}:
            raise ValueError("train_mode must be full or lora")
        for name, parameter in self.model.generator.named_parameters():
            parameter.requires_grad_(mode == "full" or _is_memory_key(name))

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

    def _load_initial_weights(self) -> None:
        path = str(getattr(self.config, "generator_ckpt", "") or "")
        if not path:
            raise ValueError("generator_ckpt is required (ode_init, causal_ode, or causal_cd)")
        outer = load_checkpoint(path)
        state, info = extract_generator_state_dict(
            outer,
            str(getattr(self.config, "generator_weights", "auto")),
            expected_kind="any",
            return_info=True,
        )
        self._load_module_state(
            self.model.generator,
            state,
            allow_parent_memory_missing=(info.checkpoint_kind == "parent"),
            label=f"generator/{info.source_key}/{info.checkpoint_kind}",
        )

        critic_path = str(getattr(self.config, "critic_ckpt", "") or "")
        critic_outer = load_checkpoint(critic_path) if critic_path else outer
        critic_state = None
        if isinstance(critic_outer, Mapping) and isinstance(critic_outer.get("critic"), Mapping):
            critic_state = normalize_state_dict_keys(critic_outer["critic"])
        elif critic_path:
            # Explicit critic paths may point to a raw bidirectional state dict.
            try:
                critic_state = extract_generator_state_dict(
                    critic_outer, "auto", expected_kind="parent"
                )
            except (TypeError, ValueError):
                critic_state = None
        if critic_state is not None:
            self._load_module_state(
                self.model.fake_score,
                critic_state,
                allow_parent_memory_missing=False,
                label="fake-score critic",
            )
        elif bool(getattr(self.config, "require_critic_ckpt", False)):
            raise RuntimeError("requested paired critic initialization, but no critic state was found")
        elif self.is_main_process:
            print("[checkpoint] fake-score critic starts from Wan 1.3B base", flush=True)

    def _build_optimizers(self) -> None:
        base_lr = float(getattr(self.config, "base_lr", getattr(self.config, "lr", 2e-6)))
        lora_lr = float(getattr(self.config, "lora_lr", 1e-5))
        memory_lr = float(getattr(self.config, "memory_lr", lora_lr))
        groups = {"base": [], "lora": [], "memory": []}
        self._generator_named_parameters = list(self.model.generator.named_parameters())
        for name, parameter in self._generator_named_parameters:
            if not parameter.requires_grad:
                continue
            if is_memory_structure_name(name):
                groups["memory"].append(parameter)
            elif is_read_parameter_name(name) or is_write_parameter_name(name):
                groups["lora"].append(parameter)
            else:
                groups["base"].append(parameter)
        if not groups["memory"] or not groups["lora"]:
            raise RuntimeError("memory interface or READ/WRITE LoRA parameters were not found")
        if str(self.config.train_mode).lower() == "full" and not groups["base"]:
            raise RuntimeError("train_mode=full exposed no backbone parameters")
        param_groups = [
            {"params": values, "lr": lr, "name": name}
            for name, values, lr in (
                ("base", groups["base"], base_lr),
                ("lora", groups["lora"], lora_lr),
                ("memory", groups["memory"], memory_lr),
            )
            if values
        ]
        self.generator_optimizer = torch.optim.AdamW(
            param_groups,
            betas=(float(self.config.beta1), float(self.config.beta2)),
            weight_decay=float(self.config.weight_decay),
        )
        self.critic_optimizer = torch.optim.AdamW(
            [p for p in self.model.fake_score.parameters() if p.requires_grad],
            lr=float(getattr(self.config, "critic_lr", getattr(self.config, "lr_critic", base_lr))),
            betas=(float(self.config.beta1_critic), float(self.config.beta2_critic)),
            weight_decay=float(self.config.weight_decay),
        )
        readout_write_params = [
            p
            for name, p in self._generator_named_parameters
            if p.requires_grad and is_write_parameter_name(name)
        ]
        readout_memory_params = [
            p
            for name, p in self._generator_named_parameters
            if p.requires_grad and is_memory_structure_name(name)
        ]
        readout_params = readout_write_params + readout_memory_params
        self._readout_parameter_ids = {id(p) for p in readout_params}
        self.readout_optimizer = torch.optim.AdamW(
            [
                {"params": readout_write_params, "lr": lora_lr, "name": "readout_write_lora"},
                {"params": readout_memory_params, "lr": memory_lr, "name": "readout_memory"},
            ],
            lr=lora_lr,
            betas=(float(self.config.beta1), float(self.config.beta2)),
            weight_decay=float(getattr(self.config, "readout_weight_decay", 0.0)),
        )
        if self.is_main_process:
            counts = {key: sum(p.numel() for p in value) / 1e6 for key, value in groups.items()}
            print(
                "[optimizer] " + " ".join(f"{key}={value:.2f}M" for key, value in counts.items()),
                flush=True,
            )

    def _maybe_initialize_generator_ema(self) -> bool:
        """Create a hard EMA snapshot once its global start step is reached."""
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
        """Tick EMA once after all generator-side optimizers have stepped."""
        if self.generator_ema is not None:
            self.generator_ema.update(self.model.generator)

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

        probability = float(getattr(self.config, "readout_update_probability", 0.0))
        readout_enabled = (
            bool(getattr(self.config, "readout_enabled", False)) and probability > 0
        )
        i2v_enabled = self.first_frame_conditioning_p > 0.0
        self.readout_dataloader = None
        self.i2v_dataloader = None
        if not (readout_enabled or i2v_enabled):
            return

        def build_paired_loader(root: str, label: str):
            if not root:
                raise ValueError(f"{label} is enabled but its data path is empty")
            paired_dataset = ReadoutPtFeatureDataset(
                root,
                target_regions=list(
                    getattr(self.config, "readout_target_regions", ["person", "head"])
                ),
                num_probes=int(getattr(self.config, "readout_num_probes", 3)),
                allow_legacy_wan_cache=bool(
                    getattr(self.config, "allow_legacy_wan_readout_cache", False)
                ),
            )
            if len(paired_dataset) < self.world_size:
                raise ValueError(
                    f"{label} dataset has {len(paired_dataset)} samples, smaller "
                    f"than world size {self.world_size}"
                )
            paired_sampler = DistributedSampler(
                paired_dataset, shuffle=True, drop_last=True
            )
            paired_loader = DataLoader(
                paired_dataset,
                batch_size=int(getattr(self.config, "readout_batch_size", 1)),
                sampler=paired_sampler,
                num_workers=int(getattr(self.config, "readout_num_workers", 2)),
                pin_memory=True,
                persistent_workers=int(
                    getattr(self.config, "readout_num_workers", 2)
                ) > 0,
                collate_fn=readout_pt_collate,
            )
            return _cycle(paired_loader)

        readout_root = str(getattr(self.config, "readout_data_path", "") or "")
        if readout_enabled:
            self.readout_dataloader = build_paired_loader(
                readout_root, "readout"
            )
        if i2v_enabled:
            i2v_root = str(
                getattr(self.config, "i2v_data_path", "") or readout_root
            )
            # Keep an independent iterator/sampler even when paths match, so an
            # auxiliary probe update cannot change ordinary I2V batch ordering.
            self.i2v_dataloader = build_paired_loader(i2v_root, "ordinary I2V")

        if self.is_main_process:
            print(
                "[data] paired single-frame I2V enabled: "
                f"p={self.first_frame_conditioning_p:.3f} "
                f"warmup={self.i2v_warmup_steps}; "
                "layout=[clean frame0+2 targets]+6x3 targets",
                flush=True,
            )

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

    def _empty(self, batch: int) -> Dict[str, torch.Tensor]:
        if batch not in self._empty_cache:
            self._empty_cache[batch] = {
                key: value.detach() for key, value in self._encode([""] * batch).items()
            }
        return self._empty_cache[batch]

    def _shape(self, batch: int):
        shape = list(self.config.image_or_video_shape)
        shape[0] = batch
        return shape

    def _distributed_bernoulli(self, probability: float) -> bool:
        sample = torch.rand((), device=self.device)
        dist.broadcast(sample, src=0)
        return float(sample) < probability

    def _choose_base_task(self) -> str:
        probability = (
            0.0
            if self.step < self.i2v_warmup_steps
            else self.first_frame_conditioning_p
        )
        return "i2v" if self._distributed_bernoulli(probability) else "t2v"

    def _readout_condition(self, batch) -> Dict[str, torch.Tensor]:
        if "video_prompt_context" in batch:
            prompt_context = batch["video_prompt_context"].to(
                self.device, self.dtype
            )
            if "prompt_attention_mask" in batch:
                prompt_context = prompt_context * batch["prompt_attention_mask"].to(
                    self.device, dtype=prompt_context.dtype
                ).unsqueeze(-1)
            return {"prompt_embeds": prompt_context}
        return self._encode(batch["prompts"])

    def _next_base_batch(self, task: str):
        if task == "t2v":
            batch = next(self.dataloader)
            prompts = batch["prompts"]
            return self._encode(prompts), None, len(prompts)
        if task != "i2v":
            raise ValueError(f"unknown base task: {task}")
        if self.i2v_dataloader is None:
            raise RuntimeError("I2V task selected without a paired I2V dataloader")
        batch = next(self.i2v_dataloader)
        initial = batch["first_frame_latent"].to(self.device, self.dtype)
        return self._readout_condition(batch), initial, initial.shape[0]

    def _no_sync(self, module, final_microstep: bool):
        return contextlib.nullcontext() if final_microstep else module.no_sync()

    def _generator_update(self) -> Dict[str, float]:
        self.generator_optimizer.zero_grad(set_to_none=True)
        accumulation = int(getattr(self.config, "gradient_accumulation_steps", 1))
        loss_total = 0.0
        grad_metric = 0.0
        task = self._choose_base_task()
        for micro in range(accumulation):
            conditional, initial_latent, batch_size = self._next_base_batch(task)
            final = micro + 1 == accumulation
            with self._no_sync(self.model.generator, final):
                loss, metrics = self.model.generator_loss(
                    image_or_video_shape=self._shape(batch_size),
                    conditional_dict=conditional,
                    unconditional_dict=self._unconditional(batch_size),
                    clean_latent=None,
                    initial_latent=initial_latent,
                )
                (loss / accumulation).backward()
            loss_total += float(loss.detach()) / accumulation
            grad_metric += float(metrics["dmdtrain_gradient_norm"].float().mean()) / accumulation
        grad_norm = self.model.generator.clip_grad_norm_(
            float(getattr(self.config, "max_grad_norm_generator", 1.0))
        )
        self.generator_optimizer.step()
        return {
            "generator_loss": loss_total,
            "dmd_gradient": grad_metric,
            "generator_grad_norm": float(grad_norm),
            "generator_task_i2v": float(task == "i2v"),
        }

    def _critic_update(self) -> Dict[str, float]:
        self.critic_optimizer.zero_grad(set_to_none=True)
        accumulation = int(getattr(self.config, "gradient_accumulation_steps", 1))
        loss_total = 0.0
        task = self._choose_base_task()
        for micro in range(accumulation):
            conditional, initial_latent, batch_size = self._next_base_batch(task)
            final = micro + 1 == accumulation
            with self._no_sync(self.model.fake_score, final):
                loss, _ = self.model.critic_loss(
                    image_or_video_shape=self._shape(batch_size),
                    conditional_dict=conditional,
                    unconditional_dict=self._unconditional(batch_size),
                    clean_latent=None,
                    initial_latent=initial_latent,
                )
                (loss / accumulation).backward()
            loss_total += float(loss.detach()) / accumulation
        grad_norm = self.model.fake_score.clip_grad_norm_(
            float(getattr(self.config, "max_grad_norm_critic", 1.0))
        )
        self.critic_optimizer.step()
        return {
            "critic_loss": loss_total,
            "critic_grad_norm": float(grad_norm),
            "critic_task_i2v": float(task == "i2v"),
        }

    def _sample_readout_update(self) -> bool:
        if self.readout_dataloader is None:
            return False
        sample = torch.rand((), device=self.device)
        dist.broadcast(sample, src=0)
        return float(sample) < float(self.config.readout_update_probability)

    def _clip_isolated_readout_grad_norm(self) -> torch.Tensor:
        """Clip the allow-listed sharded gradients with one collective.

        After readout isolation, an original parameter can have a zero-sized
        local shard on some ranks.  ``FSDP.clip_grad_norm_`` may then take an
        empty-rank fast path on only those ranks while peers enter a collective.
        Computing the norm explicitly keeps every rank in identical control
        flow and mirrors the hardened LTX v011 implementation.
        """
        local_sq = torch.zeros((), device=self.device, dtype=torch.float32)
        kept_grads = []
        for _, parameter in self._generator_named_parameters:
            if id(parameter) not in self._readout_parameter_ids or parameter.grad is None:
                continue
            grad = parameter.grad.detach()
            kept_grads.append(grad)
            local_sq.add_(grad.float().square().sum())
        sharding_strategy = str(
            getattr(self.config, "sharding_strategy", "full")
        ).lower()
        if dist.is_initialized() and sharding_strategy != "no_shard":
            # FSDP HYBRID_SHARD replicates each sharded model across nodes.
            # Reducing across WORLD would count every replicated gradient once
            # per replica and overestimate the norm (sqrt(2) on 2 x 8).  The
            # FSDP process group is the sharding group for both FULL_SHARD and
            # HYBRID_SHARD, so summing there reconstructs exactly one model.
            shard_group = getattr(self.model.generator, "process_group", None)
            if isinstance(shard_group, tuple):
                shard_group = shard_group[0]
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=shard_group)
        # NO_SHARD parameters and their gradients are already fully replicated
        # on every rank, so a distributed sum would inflate the norm by
        # sqrt(world_size).  The identical local norm is the global norm there.
        total_norm = local_sq.sqrt()
        max_norm = float(getattr(self.config, "max_grad_norm_generator", 1.0))
        clip_coef = (max_norm / (total_norm + 1.0e-6)).clamp(max=1.0)
        for grad in kept_grads:
            grad.mul_(clip_coef.to(device=grad.device, dtype=grad.dtype))
        return total_norm

    def _readout_update(self) -> Dict[str, float]:
        batch = next(self.readout_dataloader)
        conditional = self._readout_condition(batch)
        initial_latent = batch["first_frame_latent"].to(self.device, self.dtype)
        targets = [target.to(self.device, self.dtype) for target in batch["readout_targets"]]
        batch_size = targets[0].shape[0]
        sigma = torch.empty(batch_size, device=self.device).uniform_(
            float(self.config.readout_min_sigma), float(self.config.readout_max_sigma)
        )
        # All ranks follow an identical control flow and difficulty distribution.
        dist.broadcast(sigma, src=0)
        # The auxiliary and ordinary optimizers intentionally share WRITE and
        # memory parameters. Clear every generator leaf first so gradients from
        # the preceding DMD step cannot survive into this independent update.
        self.generator_optimizer.zero_grad(set_to_none=True)
        self.readout_optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.model.readout_loss(
            image_or_video_shape=self._shape(batch_size),
            conditional_dict=conditional,
            empty_conditional_dict=self._empty(batch_size),
            targets=targets,
            sigma=sigma,
            initial_latent=initial_latent,
        )
        weighted = loss * float(self.config.readout_loss_weight)
        weighted.backward()
        # Decoder READ/base tensors remain differentiable so signal reaches the
        # writer, but the auxiliary optimizer must never update them (including
        # via AdamW weight decay).
        for _, parameter in self._generator_named_parameters:
            if id(parameter) not in self._readout_parameter_ids:
                parameter.grad = None
        grad_norm = self._clip_isolated_readout_grad_norm()
        self.readout_optimizer.step()
        return {
            "readout_loss": float(loss.detach()),
            "readout_weighted_loss": float(weighted.detach()),
            "readout_x0_mse": float(metrics["readout_x0_mse"]),
            "readout_t": float(metrics["readout_t"]),
            "readout_grad_norm": float(grad_norm),
        }

    def save(self) -> None:
        generator = fsdp_state_dict(self.model.generator)
        generator_ema = (
            self.generator_ema.full_state_dict(self.model.generator)
            if self.generator_ema is not None
            else None
        )
        include_critic = bool(getattr(self.config, "save_critic", True)) and self.step >= int(
            getattr(self.config, "critic_save_start_step", 0)
        )
        critic = fsdp_state_dict(self.model.fake_score) if include_critic else None
        if self.is_main_process:
            folder = self.output_path / f"checkpoint_{self.step:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            payload = {
                "generator": generator,
                "generator_ema": generator_ema,
                "critic": critic,
                "critic_included": include_critic,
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
                "generator_source": "online",
                "experiment": "causalwan/readout_v011_critic_readout",
                "generation_config": {
                    "num_frame_per_block": int(self.config.num_frame_per_block),
                    "sink_size": int(self.config.model_kwargs.sink_size),
                    "local_attn_size": int(self.config.model_kwargs.local_attn_size),
                    "num_memory_tokens": int(self.config.num_memory_tokens),
                    "memory_dim": int(self.config.memory_dim),
                    "first_write_block": 1,
                    "current_reads_noisy_memory": False,
                    "i2v_layout": "replace_frame0_in_chunk0",
                    "i2v_frame0_loss": False,
                    "i2v_frame0_cache_only": True,
                    "i2v_score_mode": str(self.config.i2v_score_mode),
                },
                "config": OmegaConf.to_container(self.config, resolve=True),
            }
            destination = folder / "model.pt"
            temporary = folder / "model.pt.tmp"
            torch.save(payload, temporary)
            os.replace(temporary, destination)
            print(
                f"[checkpoint] saved {destination} "
                f"(online=True ema={generator_ema is not None} "
                f"critic={include_critic})",
                flush=True,
            )
        dist.barrier()

    def train(self) -> None:
        max_steps = int(getattr(self.config, "max_steps", -1))
        ratio = int(getattr(self.config, "dfake_gen_update_ratio", 5))
        critic_warmup = int(getattr(self.config, "critic_warmup_steps", 0))
        log_iters = int(getattr(self.config, "log_iters", 20))
        save_iters = int(getattr(self.config, "save_iters", 100))
        started = time.time()
        while max_steps < 0 or self.step < max_steps:
            metrics: Dict[str, float] = {}
            # Match LTX readout_v011 exactly by default: generator updates at
            # global steps 0, ratio, 2*ratio, ... and critic updates every
            # step.  A Wan-style critic-only prefix is available explicitly;
            # after it, the cadence is relative to the end of the warm-up.
            generator_step = (
                self.step >= critic_warmup
                and (self.step - critic_warmup) % ratio == 0
            )
            if generator_step:
                metrics.update(self._generator_update())
                if self._sample_readout_update():
                    metrics.update(self._readout_update())
                # A macro-step may contain two generator-side optimizer steps,
                # but it advances the common EMA clock exactly once.
                self._update_generator_ema()
            metrics.update(self._critic_update())
            self.step += 1

            # Match Self-Forcing's global-step start convention: at step 200
            # this creates a hard snapshot, and the next generator event makes
            # the first decayed update.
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
