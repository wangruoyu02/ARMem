"""Shared training worker; launched in an isolated stage process by armem.py."""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import OmegaConf

from runtime import common_parser, inspect_checkpoint, load_config, preflight


def main() -> None:
    parser = common_parser(__doc__)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    config = load_config(args)
    config.no_save = bool(config.get("no_save", False) or args.no_save)
    preflight(config, require_cuda=not args.check_only)
    if args.inspect_checkpoint:
        inspect_checkpoint(config)
    if args.check_only:
        return

    import torch.distributed as dist
    import wandb
    from trainer.memory_distillation import Trainer

    if int(os.environ.get("RANK", "0")) == 0:
        output = Path(config.output_path)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "run_config.yaml").open("x", encoding="utf-8") as handle:
            handle.write(OmegaConf.to_yaml(config, resolve=True))
    try:
        Trainer(config).train()
    finally:
        wandb.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
