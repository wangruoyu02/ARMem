<h1 align="center">ARMem</h1>

<p align="center">Official repository for <em>"ARMem: Autoregressive Latent Memory for Streaming Video Generation"</em>.</p>

<p align="center">
  <a href="#paper" id="paper"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg?style=for-the-badge" alt="Paper"></a>
  <a href="https://huggingface.co/wry43/ARMem"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Model-yellow.svg?style=for-the-badge" alt="Hugging Face Model"></a>
</p>

<p align="center">
  <img src="assets/armem_figure1.png" alt="Figure 1: ARMem video generation examples, including a 240-second autoregressive rollout and 5- and 30-second text-to-video and image-to-video results" width="100%">
</p>

ARMem enables short- and long-horizon text-to-video and image-to-video generation through:

- **Recurrent memory across chunks** — a compact latent state is updated as video is generated and passed forward to condition future chunks, supporting long-horizon generation.

- **Specialized write and read pathways** — dual LoRA adapters specialize how the model writes information into memory and reads it back, separating memory updates from memory use.

- **Readout task supervision** — paired memory readout trains the memory to preserve information that can be decoded into the corresponding video content, giving the recurrent state a direct, task-oriented learning signal.

  

## Installation

```bash
conda create -n armem python=3.10 -y
conda activate armem
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install ninja psutil
pip install flash-attn==2.8.3 --no-build-isolation
```

The commands above use CUDA 12.8. Run the following commands from the repository root.

## Inference

Download the Wan base model and ARMem checkpoint:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir models/Wan2.1-T2V-1.3B
hf download wry43/ARMem armem_stage2.pt --local-dir checkpoints

bash scripts/infer.sh \
  --checkpoint checkpoints/armem_stage2.pt \
  --prompts prompts/MovieGenVideoBench_extended.txt \
  --num-latent-frames 240 --num-prompts 1 \
  --output outputs/demo
```

Inference uses **EMA weights by default**. Use 21 / 120 / 240 latent frames for approximately 5 / 30 / 60 seconds at 832×480 and 16 fps. Set `--num-prompts 0` to process all prompts, or `--nproc-per-node 8` to distribute prompts across eight GPUs.

Each video includes a `.timings.json` file with text encoding, generation, VAE decoding, saving time, and GPU memory usage.

The MovieGen prompt lists in `prompts/` are copied from [Self Forcing](https://github.com/guandeh17/Self-Forcing/tree/main/prompts).

## Training

Download the 14B teacher, SF ODE initialization, and SF's [filtered, extended VidProM prompts](https://huggingface.co/gdhe17/Self-Forcing/blob/main/vidprom_filtered_extended.txt):

```bash
hf download Wan-AI/Wan2.1-T2V-14B --local-dir models/Wan2.1-T2V-14B
hf download gdhe17/Self-Forcing checkpoints/ode_init.pt --local-dir .
hf download gdhe17/Self-Forcing vidprom_filtered_extended.txt --local-dir prompts
```

Stage 1 also accepts compatible **chunk-wise** [Causal Forcing ODE/CD checkpoints](https://huggingface.co/zhuhz22/Causal-Forcing/tree/main/chunkwise) (`causal_ode.pt` / `causal_cd.pt`) through `--checkpoint`. The recipe below uses **SF ODE** initialization.

Prepare the Stage 1 Wan-VAE readout cache in `data/readout_cache/`; see [data preparation](docs/readout_preparation.md). The Wan 1.3B base model from the inference section is also required for training.

The training recipe uses **2 nodes × 8 GPUs (16 GPUs total)**. Run each stage on both nodes with the same `MASTER_ADDR` and `MASTER_PORT`, setting `NODE_RANK` to 0 and 1 respectively. Make the model and data paths available on both nodes.

```bash
export MASTER_ADDR="<node-0-ip>"
export MASTER_PORT=29500
export NODE_RANK=0  # Use 1 on the second node.

# Stage 1: short-horizon training with paired memory readout.
bash scripts/train_stage1.sh \
  --checkpoint checkpoints/ode_init.pt \
  --prompts prompts/vidprom_filtered_extended.txt \
  --output outputs/stage1

# Stage 2: long-horizon training from a Stage 1 checkpoint.
bash scripts/train_stage2.sh \
  --checkpoint outputs/stage1/checkpoint_000600/model.pt \
  --prompts prompts/vidprom_filtered_extended.txt \
  --output outputs/stage2
```

The launchers default to `--nnodes 2 --nproc-per-node 8`. Stage 2 loads the Stage 1 EMA generator and online critic from the same file. Shared settings are in `configs/default.yaml`; stage overrides are in `configs/stage1.yaml` and `configs/stage2.yaml`. Use `--set KEY=VALUE` to override a setting.

## Acknowledgements

This codebase is built on top of the open-source implementation of [Self Forcing](https://github.com/guandeh17/Self-Forcing), [Causal Forcing](https://github.com/thu-ml/Causal-Forcing), and [Self Gradient Forcing](https://github.com/zhuang2002/Self_Gradient_Forcing). We thank the authors for sharing their code and models.

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [prompt sources](prompts/SOURCES.md).
