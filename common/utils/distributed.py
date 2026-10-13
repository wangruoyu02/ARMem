from datetime import timedelta
from functools import partial
import os
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy


def fsdp_state_dict(model):
    fsdp_fullstate_save_policy = FullStateDictConfig(
        offload_to_cpu=True, rank0_only=True
    )
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, fsdp_fullstate_save_policy
    ):
        checkpoint = model.state_dict()

    return checkpoint


def fsdp_wrap(module, sharding_strategy="full", mixed_precision=False, wrap_strategy="size", min_num_params=int(5e7), transformer_module=None, cpu_offload=False):
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_forward_inputs=False
        )
    else:
        mixed_precision_policy = None

    if wrap_strategy == "transformer":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_module
        )
    elif wrap_strategy == "size":
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=min_num_params
        )
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"

    sharding_strategy = {
        "full": ShardingStrategy.FULL_SHARD,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }[sharding_strategy]

    module = FSDP(
        module,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False  # Load ckpt on rank 0 and sync to other ranks
    )
    return module


def barrier():
    if dist.is_initialized():
        dist.barrier()


def launch_distributed_job(backend: str = "nccl"):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])

    if ":" in host:  # IPv6
        init_method = f"tcp://[{host}]:{port}"
    else:  # IPv4
        init_method = f"tcp://{host}:{port}"
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend,
                            init_method=init_method, timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)


class EMA_FSDP:
    def __init__(self, fsdp_module: torch.nn.Module, decay: float = 0.999):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"EMA decay must be in (0,1), got {decay}")
        self.decay = decay
        self.shadow = {}
        self.num_updates = 0
        self._init_shadow(fsdp_module)

    @staticmethod
    def _named_parameters(fsdp_module):
        return dict(fsdp_module.module.named_parameters())

    def _validate_parameters(self, fsdp_module):
        parameters = self._named_parameters(fsdp_module)
        missing = sorted(set(parameters) - set(self.shadow))
        unexpected = sorted(set(self.shadow) - set(parameters))
        if missing or unexpected:
            raise RuntimeError(
                "EMA parameter topology changed after initialization: "
                f"missing_shadow={missing[:20]} unexpected_shadow={unexpected[:20]}"
            )
        return parameters

    @torch.no_grad()
    def _init_shadow(self, fsdp_module):
        for n, p in self._named_parameters(fsdp_module).items():
            self.shadow[n] = p.detach().float().cpu().clone()

    @torch.no_grad()
    def update(self, fsdp_module):
        d = self.decay
        for n, p in self._validate_parameters(fsdp_module).items():
            current = p.detach().float().cpu()
            self.shadow[n].mul_(d).add_(current, alpha=1. - d)
        self.num_updates += 1

    # Optional helpers ---------------------------------------------------
    def state_dict(self):
        return self.shadow            # picklable

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}

    def copy_to(self, fsdp_module):
        for n, p in self._validate_parameters(fsdp_module).items():
            p.data.copy_(self.shadow[n].to(dtype=p.dtype, device=p.device))

    @torch.no_grad()
    def full_state_dict(self, fsdp_module):
        """Collect complete EMA weights and always restore online parameters.

        The shadow follows each rank's local FSDP original-parameter shards.
        Export is collective: all ranks temporarily swap their local shards,
        gather the normal rank-0 full state dict (including immutable buffers),
        and restore the live online values even if gathering raises.
        """

        parameters = self._validate_parameters(fsdp_module)
        live_state = {
            name: parameter.detach().cpu().clone()
            for name, parameter in parameters.items()
        }
        try:
            for name, parameter in parameters.items():
                parameter.copy_(
                    self.shadow[name].to(
                        dtype=parameter.dtype,
                        device=parameter.device,
                    )
                )
            return fsdp_state_dict(fsdp_module)
        finally:
            for name, parameter in parameters.items():
                parameter.copy_(
                    live_state[name].to(
                        dtype=parameter.dtype,
                        device=parameter.device,
                    )
                )
