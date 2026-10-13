# Preparing Stage 1 readout data

`scripts/prepare_readout_cache.py` turns a prompt, an initial image, and user-selected person/head crop images into the Wan-VAE cache consumed by Stage 1. It uses the same Wan2.1 VAE normalization as training. Only `Wan2.1_VAE.pth` is loaded; the teacher, diffusion model and text encoder are not allocated.

The images within each sample must show the same subject. Select crop images from the corresponding source video and record their frame indices. The tool does not detect people, crop raw video automatically, establish identity matches, or reproduce the original private ConsisID selection pipeline. Different source data and crop selection can change training results.

## Manifest

Create a UTF-8 JSON manifest. Image paths are relative to the manifest file (absolute paths also work). CLI paths are relative to the current working directory; default model/cache locations are relative to the repository.

```json
{
  "samples": [
    {
      "id": "subject_0001",
      "prompt": "A person in a blue jacket walks through a garden.",
      "fps": 16,
      "first_frame": "images/subject_0001_first.png",
      "targets": {
        "person": [
          {"image": "images/subject_0001_person_016.png", "fid": 16, "width": 320, "height": 480},
          {"image": "images/subject_0001_person_032.png", "fid": 32, "width": 320, "height": 480}
        ],
        "head": [
          {"image": "images/subject_0001_head_032.png", "fid": 32, "width": 256, "height": 256}
        ]
      }
    }
  ]
}
```

Each sample needs a unique safe `id`, a nonempty prompt, and nonempty `person` and `head` lists. The default Stage 1 recipe samples three probes without replacement from their union, so provide at least three candidates. `fid` is a nonnegative source-frame index; a person crop and head crop may come from the same frame. Duplicate region/image/frame entries are rejected. `fps` describes the source frame-index timeline and defaults to 16.

The first frame is resized with an aspect-preserving center crop to 832×480 by default. `--width` and `--height` change this size; match the Stage 1 training latent geometry (pixel size divided by 8). Target crops keep their input geometry unless both `width` and `height` are provided, in which case the same center-fit transform is applied. All target sizes must be positive multiples of 16. EXIF orientation is applied and images are converted to RGB. Choose crops with the whole intended region visible after this transform. Different target sizes are supported with the default `readout_batch_size=1`.

## Encode

From the repository root:

```bash
# Encode one image at a time with the pretrained Wan2.1 VAE.
python scripts/prepare_readout_cache.py data/readout_manifest.json \
  --model-root models/Wan2.1-T2V-1.3B \
  --output data/readout_cache --device cuda

# On both training nodes, after setting MASTER_ADDR / NODE_RANK as in README.
READOUT_DATA_PATH=data/readout_cache bash scripts/train_stage1.sh
```

Encoding defaults to float32 for the VAE and stores float32 CPU latents. `--dtype bfloat16` is an explicit alternative on supported hardware. `--device cpu` is supported but can be slow; `--device cuda:1` selects a particular GPU. Existing output files are rejected. For large datasets, divide the manifest into disjoint sample IDs and run separate processes on different GPUs; each process writes one `<id>.pt` file at a time. If a run stops, remove completed IDs from the manifest before continuing. Full dataset size must be at least the training world size.

## Cache contract

Each `.pt` payload contains primitive metadata and tensors compatible with `torch.load(..., weights_only=True)`:

| Field | Value / shape |
| --- | --- |
| `schema_version` | `consisid_wan_v1` |
| `vae_family` | `Wan2.1_VAE` |
| `latent_layout` | `C,F,H,W` |
| `vae_spatial_stride` | `8` |
| `transformer_patch_size` | `[1,2,2]` |
| `pixel_alignment` | `16` |
| `prompt`, `fps` | Text prompt and source frame rate |
| `first_frame_latent` | `[16,1,H/8,W/8]`, normalized Wan latent |
| `target_frame_latents.person/head` | Lists of `{latent, fid, px_h, px_w}` |

Every target is encoded as an independent single-frame image. Its latent is `[16,1,px_h/8,px_w/8]` with positive even spatial dimensions. The loader converts cached `C,F,H,W` to the training `B,F,C,H,W` layout. An LTX 128-channel cache or an arbitrary 16-channel tensor cannot substitute for these Wan-VAE latents.

The preparation tests check manifest failures, image transforms, RGB normalization, and round-trip compatibility with the actual Stage 1 loader using a small fake encoder. They do not validate real Wan-VAE encoding or downstream training quality on a GPU.
