# ARMem Wan

Two-stage recurrent-memory autoregressive video diffusion training and inference with Wan2.1.

- **Stage 1:** short-horizon SGF-DMD plus independent paired memory readout, initialized from `ode_init.pt`.
- **Stage 2:** serialized long-horizon SGF-DMD, initialized from a Stage 1 checkpoint. The default recipe loads the EMA generator and the **online critic from the same file**, then warms up the critic for 100 steps.
- **Inference:** Stage 2 clean-first-block memory bootstrap, four denoising steps, cached VAE decoding and deterministic prompt sharding.

The two implementations remain isolated under `stages/stage1` and `stages/stage2`. Their memory bootstrap and rollout semantics differ; they must not be imported together in one Python process. `armem.py` starts a fresh process with the appropriate stage on `PYTHONPATH`. No original causalwan checkout is required at runtime.

## Environment

Python 3.10+ and Linux are required. Training and generation require CUDA, NCCL, BF16-capable GPUs and compatible FlashAttention. CPU checks are not GPU training/inference validation.

The local environment used for CPU verification has Python 3.10.21, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, Triton 3.4.0 and flash-attn 2.8.2. This is a reference binary stack, not a claim of successful GPU execution on this host.

Example for a CUDA 12.8 environment, after selecting the correct GPU driver/toolkit:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-dev.txt
python -m pip install ninja psutil setuptools wheel
python -m pip install flash-attn==2.8.2 --no-build-isolation
export PYTHON_BIN="$PWD/.venv/bin/python"
```

Alternatively set `PYTHON_BIN` to an existing compatible environment. Scripts default to `python3`. No installation script modifies an existing shared environment automatically.

## Resource paths

Copy `configs/paths.example.json` to `.local/paths.json` and fill in your paths. Relative paths resolve against this repository, not the current shell directory. On the original machine `.local/paths.json` is already populated with the requested resources:

| Resource | Local selection |
| --- | --- |
| Stage 1 initialization | Self-Forcing `ode_init.pt` |
| Stage 2 initialization | `stage1/wan_readout_ode_2k_exp02/checkpoint_000600.pt` |
| Final inference | `stage2/wan_v916_online1000_2k_exp03/checkpoint_001000.pt` |
| Evaluation prompts | `MovieGenVideoBench_extended.txt` (1003 nonempty lines) |

The profile also supplies Wan1.3B, Wan14B, training prompts and the existing readout cache. Explicit CLI paths override environment values; environment values override the profile. `--paths configs/paths.example.json` ignores the local profile. `--set KEY=VALUE` applies final YAML overrides.

The Wan1.3B directory must include diffusion weights and `config.json`, `models_t5_umt5-xxl-enc-bf16.pth`, `Wan2.1_VAE.pth`, and `google/umt5-xxl/`. Training also needs the Wan14B teacher. Inference does not load the teacher or critic.

Model weights, data and profiles are not published by this repository. `.local/`, `.cache/`, `outputs/`, `data/`, `models/` and `checkpoints/` are ignored by Git. Resource files are read-only inputs. All run outputs and caches are rooted inside this repository.

## Check before running

```bash
bash scripts/check.sh
bash scripts/test.sh
bash scripts/train_stage1.sh --dry-run
bash scripts/train_stage2.sh --dry-run
bash scripts/test_moviegen.sh --dry-run
```

`check.sh` checks imports, resources, configuration, one real readout-cache sample, checkpoint key selection and the final generation contract. It uses safe CPU checkpoint loading and does not allocate a full Wan model. `test.sh` runs the two stage suites in separate processes and then the launcher suite.

## Train

Single node, eight GPUs (the launcher default):

```bash
bash scripts/train_stage1.sh --output outputs/stage1_run01
bash scripts/train_stage2.sh --output outputs/stage2_run01
```

Stage 2 uses the **specified downloaded 600-step checkpoint by default**; it does not silently switch to the latest Stage 1 training output. To use a newly trained checkpoint:

```bash
bash scripts/train_stage2.sh --checkpoint outputs/stage1_run01/checkpoint_000600/model.pt --output outputs/stage2_from_local
```

For two nodes with eight GPUs each, run the same command on both nodes with a different `NODE_RANK`. Use the same output path, config, weights and rendezvous settings. The master address must be reachable between those nodes:

```bash
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node-0-address> MASTER_PORT=29500 bash scripts/train_stage1.sh --output outputs/stage1_2x8_run01
NNODES=2 NODE_RANK=1 MASTER_ADDR=<node-0-address> MASTER_PORT=29500 bash scripts/train_stage1.sh --output outputs/stage1_2x8_run01
```

Replace `train_stage1.sh` with `train_stage2.sh` for the long stage. Fabric-specific variables such as `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME` and `NCCL_IB_GID_INDEX` are deliberately not hardcoded. Set them for your cluster if needed.

A one-update GPU smoke test (still loads the full 14B teacher and both 1.3B models):

```bash
bash scripts/train_stage1.sh --max-steps 1 --no-save --output outputs/smoke_stage1
bash scripts/train_stage2.sh --max-steps 1 --no-save --set long_critic_warmup_steps=0 --output outputs/smoke_stage2
```

Reducing the number of processes does not make the models small. No single-GPU training memory guarantee is provided. Stage 1 readout remains enabled by default; do not disable it when claiming to reproduce that recipe. Both stages normally run 2000 steps and save every 100. Stage 2 uses a 240-latent episode, fixed 21-latent score windows, gradient accumulation 1 and no additional wide long-LoRA by default.

Stage 1 saves online generator, EMA and critic. Stage 2 saves online generator and EMA but **not a complete optimizer/critic/stream-state resume checkpoint**. The launcher refuses to reuse a training directory containing `run_config.yaml`; choose a new output directory. WandB is disabled by default; if enabled, provide credentials through the environment only.

## Inference / MovieGen test

First test one short video:

```bash
bash scripts/test_moviegen.sh --num-latent-frames 21 --num-prompts 1 --output outputs/moviegen_smoke
```

Then test the actual long-video setting (one prompt by default):

```bash
bash scripts/test_moviegen.sh --output outputs/moviegen_60s
```

Evaluate all prompts with eight independent GPU workers:

```bash
bash scripts/test_moviegen.sh --num-prompts 0 --nproc-per-node 8 --output outputs/moviegen_all_60s
```

Useful options:

- `--start-index 8 --num-prompts 4`: evaluate filtered prompt indices 8–11.
- `--generator-weights online`: test the online generator instead of the default EMA. Select a separate output directory for comparison. Missing EMA is an error, never an implicit fallback.
- `--checkpoint PATH --prompts PATH`: select another checkpoint or UTF-8 prompt list.
- `--skip-existing`: skip completed nonempty MP4 files from the same run. A stale `.lock` after a force-killed process needs manual inspection before retrying.
- `--seed 0`: sample index `i` uses seed `seed+i`, independent of rank count.
- `--vae-decode-chunk-size 6`: controls cached decoding memory; it does not change the video length.

Outputs are `sample_00000.mp4`, etc., with `run.json` and `inference_config.yaml`. A mismatched run or existing video is rejected rather than silently overwritten. Each distributed worker holds a complete inference model; inference is prompt parallelism, not model sharding.

| Latent frames | Pixel frames | Duration at 16 fps |
| ---: | ---: | ---: |
| 21 | 81 | 5.06 s |
| 120 | 477 | 29.81 s |
| 240 | 957 | 59.81 s |

Latent frame counts must be positive multiples of 3. Resolution is 832×480. Prompts are one per nonempty line; there is no automatic prompt expansion.

## Readout data and release scope

Stage 1 consumes existing Wan-VAE readout `.pt` caches, not raw videos. `first_frame_latent` and target latents have layout `[16,1,H,W]`; required metadata includes the Wan schema/vae family, `latent_layout=C,F,H,W`, spatial stride 8, patch size `[1,2,2]` and pixel alignment 16. Target regions are `person` and `head`, with three probes by default. LTX 128-channel caches are incompatible. The exact executable schema is in `stages/stage1/utils/dataset.py` and its tests.

The external ConsisID raw-video preprocessing pipeline is **not included or claimed as independently reproducible**. Supply a compatible existing cache for the full Stage 1 recipe. Dataset, benchmark and model redistribution rights must be reviewed separately before publication.

## Validation status

On the preparation host: 41 Stage 1 CPU tests, 52 Stage 2 CPU tests and 22 launcher/video-output tests passed (115 distinct tests). The MP4 test checks a tiny synthetic frame sequence with real FFmpeg encoding and readback; it is not Wan generation. All three checkpoint preflights and the readout sample check passed. The final EMA contains 1312 generator tensors; the Stage 1 handoff includes a critic. PyTorch's asynchronous compiler emitted an exit-time worker timeout during one CPU test run, despite a successful test exit. After limiting test compiler workers, the final 26-test targeted run (22 root tests plus four cached-VAE tests) passed without that warning.

**No GPU is visible on this host (`torch.cuda.is_available() == False`). Actual GPU training, video generation, peak memory and visual quality are not validated.** Run the smoke commands above on a GPU node before a full benchmark.

## License / attribution

See `LICENSE` and `NOTICE`. Source-package Apache-2.0 licensing and original copyright comments are retained. The implementation builds on Self Forcing, Wan2.1 and CausVid. Historical checkpoint experiment identifiers remain unchanged to preserve compatibility. No weights, prompts, videos or caches are bundled.
