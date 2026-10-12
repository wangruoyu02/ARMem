"""Process-isolated launchers for the two ARMem training stages and inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PATH_KEYS = {
    "WAN_1_3B_PATH", "TEACHER_MODEL_PATH", "ODE_INIT_CKPT", "STAGE1_CKPT",
    "STAGE2_CKPT", "TRAIN_PROMPTS", "TEST_PROMPTS", "READOUT_DATA_PATH",
}


def absolute_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def output_path(value: str | Path) -> Path:
    path = absolute_path(value)
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f"Outputs must be inside this repository: {path}")
    return path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for command in ("train", "infer"):
        sub = commands.add_parser(command)
        if command == "train":
            sub.add_argument("--stage", choices=("stage1", "stage2"), required=True)
            sub.add_argument("--max-steps", type=int)
            sub.add_argument("--no-save", action="store_true")
        else:
            sub.set_defaults(stage="stage2")
            sub.add_argument("--num-latent-frames", type=int, default=240,
                             help="Multiple of 3; 21 / 120 / 240 = about 5 / 30 / 60 seconds")
            sub.add_argument("--num-prompts", type=int, default=1,
                             help="Number of prompts, 0 means all remaining prompts")
            sub.add_argument("--start-index", type=int, default=0)
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument("--vae-decode-chunk-size", type=int, default=6)
            sub.add_argument("--skip-existing", action="store_true")
        sub.add_argument("--paths", help="JSON resource profile; defaults to .local/paths.json if present")
        sub.add_argument("--config", help="Override the stage YAML")
        sub.add_argument("--checkpoint")
        sub.add_argument("--prompts")
        sub.add_argument("--output")
        sub.add_argument("--generator-weights", choices=("auto", "online", "ema"))
        sub.add_argument("--nproc-per-node", type=int,
                         default=os.environ.get("GPUS_PER_NODE", "8" if command == "train" else "1"))
        sub.add_argument("--nnodes", type=int, default=os.environ.get("NNODES", "1"))
        sub.add_argument("--node-rank", type=int, default=os.environ.get("NODE_RANK", "0"))
        sub.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR"))
        sub.add_argument("--master-port", type=int, default=os.environ.get("MASTER_PORT", "29500"))
        sub.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        sub.add_argument("--check-only", action="store_true",
                         help="Check resources, config and imports on CPU; do not train or generate")
        sub.add_argument("--inspect-checkpoint", action="store_true",
                         help="Additionally validate checkpoint keys and metadata with safe CPU loading")
        sub.add_argument("--dry-run", action="store_true", help="Print launch plan without loading dependencies")
    return result


def build_launch(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    profile_path = absolute_path(args.paths) if args.paths else ROOT / ".local/paths.json"
    profile = {}
    if args.paths or profile_path.exists():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        if not isinstance(profile, dict) or set(profile) - PATH_KEYS:
            raise ValueError(f"Resource profile must be a mapping with keys in {sorted(PATH_KEYS)}")
        if any(not isinstance(value, str) or not value for value in profile.values()):
            raise ValueError("Resource paths must be nonempty strings")
    env = os.environ.copy()
    for key, value in profile.items():
        env.setdefault(key, str(absolute_path(value)))
    defaults = json.loads((ROOT / "configs/paths.example.json").read_text(encoding="utf-8"))
    for key, value in defaults.items():
        env[key] = str(absolute_path(env.get(key, value)))

    checkpoint_key = "STAGE2_CKPT" if args.command == "infer" else (
        "ODE_INIT_CKPT" if args.stage == "stage1" else "STAGE1_CKPT")
    checkpoint = absolute_path(args.checkpoint or env.get("GENERATOR_CKPT") or env[checkpoint_key])
    prompts = absolute_path(args.prompts or env.get("DATA_PATH") or env[
        "TEST_PROMPTS" if args.command == "infer" else "TRAIN_PROMPTS"])
    weights = args.generator_weights or env.get("GENERATOR_WEIGHTS") or (
        "auto" if args.command == "train" and args.stage == "stage1" else "ema")
    output = output_path(args.output or (
        f"outputs/{args.stage}" if args.command == "train" else
        f"outputs/inference/{args.num_latent_frames}latents_{weights}"))
    env.update(GENERATOR_CKPT=str(checkpoint), GENERATOR_WEIGHTS=weights,
               DATA_PATH=str(prompts), LOGDIR=str(output), ARMEM_STAGE=args.stage)
    if args.stage == "stage2" and args.command == "train":
        mode = env.get("CRITIC_INIT", "paired")
        if mode not in ("paired", "base"):
            raise ValueError("CRITIC_INIT must be paired or base")
        if mode == "paired":
            critic = absolute_path(env.get("CRITIC_CKPT") or checkpoint)
            if critic != checkpoint:
                raise ValueError("Paired generator and critic must come from the same checkpoint")
            env.update(CRITIC_CKPT=str(critic), REQUIRE_CRITIC_CKPT="true")
        else:
            if env.get("CRITIC_CKPT"):
                raise ValueError("CRITIC_INIT=base requires empty CRITIC_CKPT")
            env.update(CRITIC_CKPT="", REQUIRE_CRITIC_CKPT="false")
    elif args.stage == "stage1":
        env.setdefault("CRITIC_CKPT", "")
    if args.command == "train" and args.max_steps is not None:
        if args.max_steps <= 0:
            raise ValueError("--max-steps must be positive")
        env["MAX_STEPS"] = str(args.max_steps)
    if args.nnodes <= 0 or args.nproc_per_node <= 0 or not 0 <= args.node_rank < args.nnodes:
        raise ValueError("Invalid distributed node count, GPU count or node rank")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("Invalid master port")
    if args.nnodes > 1 and not args.master_addr:
        raise ValueError("Multi-node launch requires --master-addr / MASTER_ADDR")
    if args.command == "infer":
        if args.num_latent_frames <= 0 or args.num_latent_frames % 3:
            raise ValueError("--num-latent-frames must be a positive multiple of 3")
        if args.start_index < 0 or args.num_prompts < 0 or args.vae_decode_chunk_size <= 0:
            raise ValueError("Invalid prompt range or VAE decode chunk size")

    stage_root = ROOT / "stages" / args.stage
    env["PYTHONPATH"] = str(stage_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cache = ROOT / ".cache"
    for key, directory in {
        "XDG_CACHE_HOME": cache, "HF_HOME": cache / "huggingface",
        "TORCH_HOME": cache / "torch", "TORCHINDUCTOR_CACHE_DIR": cache / "inductor",
        "TRITON_CACHE_DIR": cache / "triton", "TMPDIR": cache / "tmp",
        "WANDB_DIR": output / "wandb", "WANDB_CACHE_DIR": cache / "wandb",
        "WANDB_CONFIG_DIR": cache / "wandb-config", "MPLCONFIGDIR": cache / "matplotlib",
    }.items():
        env[key] = str(directory)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "GROUP_RANK", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)

    worker = ROOT / ("train.py" if args.command == "train" else "inference.py")
    arguments = [str(worker), "--config", str(absolute_path(args.config or f"configs/{args.stage}.yaml"))]
    for override in args.set:
        arguments.extend(["--set", override])
    for flag in ("check_only", "inspect_checkpoint"):
        if getattr(args, flag):
            arguments.append("--" + flag.replace("_", "-"))
    if args.command == "train":
        if args.no_save:
            arguments.append("--no-save")
    else:
        for flag in ("num_latent_frames", "num_prompts", "start_index", "seed", "vae_decode_chunk_size"):
            arguments.extend(["--" + flag.replace("_", "-"), str(getattr(args, flag))])
        if args.skip_existing:
            arguments.append("--skip-existing")
    command = [sys.executable]
    if not args.check_only:
        command += ["-m", "torch.distributed.run", f"--nnodes={args.nnodes}",
                    f"--nproc_per_node={args.nproc_per_node}"]
        if args.nnodes == 1:
            command.append("--standalone")
        else:
            command += [f"--node_rank={args.node_rank}", f"--master_addr={args.master_addr}",
                        f"--master_port={args.master_port}"]
    return command + arguments, env


def main() -> int:
    args = parser().parse_args()
    try:
        command, env = build_launch(args)
        print(f"ARMem {args.command} ({args.stage})", flush=True)
        for key in ("GENERATOR_CKPT", "GENERATOR_WEIGHTS", "DATA_PATH", "LOGDIR"):
            print(f"  {key}: {env[key]}", flush=True)
        print("  command: " + shlex.join(command), flush=True)
        if args.dry_run:
            return 0
        (ROOT / ".cache/tmp").mkdir(parents=True, exist_ok=True)
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
