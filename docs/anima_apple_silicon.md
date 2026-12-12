# Anima LoRA training on Apple Silicon

Anima's PyTorch training path can use the Mac GPU through MPS. This checkout
already selects MPS through Accelerate; CUDA is not required for ordinary LoRA
training. Use native arm64 Python, not an Intel Python running under Rosetta.

## Install

From the repository root, using Python 3.12:

```sh
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__); print("MPS:", torch.backends.mps.is_available())'
```

The last line must print `MPS: True`. macOS skips the optional bitsandbytes
package; the example below uses PyTorch AdamW.

## Weights

Use original, unquantized safetensors, not Draw Things converted checkpoints,
GGUF, or FP8 files. This loader currently constructs the 28-block Anima model;
40-block / 2.9B variants require a separate model-loader change.

These files are available in the [official Anima repository](https://huggingface.co/circlestone-labs/Anima/tree/main/split_files):

- `split_files/diffusion_models/anima-base-v1.0.safetensors`
- `split_files/text_encoders/qwen_3_06b_base.safetensors`
- `split_files/vae/qwen_image_vae.safetensors`

Download only those three files (about 5.6 GB together), for example:

```sh
hf download circlestone-labs/Anima \
  split_files/diffusion_models/anima-base-v1.0.safetensors \
  split_files/text_encoders/qwen_3_06b_base.safetensors \
  split_files/vae/qwen_image_vae.safetensors \
  --local-dir models/anima
```

The base checkpoint includes the LLM adapter. Bundled tokenizer files are used
by default. Use the same base model when applying your resulting LoRA.

## First training run

Copy [the example dataset config](../configs/anima_dataset.example.toml) to
your own TOML file and set `image_dir` to your captioned training image folder.
See the [dataset guide](config_README-en.md) for additional options. Start with
batch size 1 and 256 or 512 pixel resolution in that file. The model weights,
activations, cached data and macOS all share unified memory; CPU offloading
also consumes that memory. A successful small test does not establish that a
full model fits on every Mac.

Run directly with Python to avoid inheriting a CUDA-specific Accelerate launch
configuration. Replace the dataset path below with your own file:

```sh
python anima_train_network.py \
  --pretrained_model_name_or_path=models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors \
  --qwen3=models/anima/split_files/text_encoders/qwen_3_06b_base.safetensors \
  --vae=models/anima/split_files/vae/qwen_image_vae.safetensors \
  --dataset_config=/absolute/path/to/dataset.toml \
  --output_dir=output/anima-mac \
  --output_name=anima-mac-test \
  --save_model_as=safetensors \
  --network_module=networks.lora_anima \
  --network_train_unet_only \
  --network_dim=4 --network_alpha=4 \
  --optimizer_type=AdamW --learning_rate=1e-4 \
  --mixed_precision=no \
  --gradient_checkpointing \
  --cache_latents_to_disk \
  --cache_text_encoder_outputs_to_disk \
  --max_data_loader_n_workers=0 \
  --max_train_steps=2 --seed=42
```

Check that startup prints `accelerator device: mps` and the final LoRA file is
saved. Rank 4 is deliberately small for this two-step compatibility check;
it is not a quality-training recommendation. Passing this check says nothing
about whether rank 4 has enough capacity for your subject or style.

For a real run, choose the rank and duration for your dataset and objective.
For example, rank 32 with alpha 16 is a higher-capacity configuration to evaluate,
not a validated Anima optimum. Higher rank increases trainable parameters,
optimizer memory, and output file size; it does not guarantee better results.
The main Anima guide uses rank 8 with the default alpha of 1, whereas the
advanced guide's rank 32/64 discussion is specifically about SDXL. Neither
establishes the best rank for an Anima dataset. Changing alpha also changes
LoRA scaling, so reassess the learning rate when changing it.

Both disk-cache options above automatically enable their corresponding cache
options in this checkout: `--cache_latents_to_disk` enables `--cache_latents`
in `library/args.py`, and `--cache_text_encoder_outputs_to_disk` enables
`--cache_text_encoder_outputs` in `anima_train_network.py`. The latter flags
enable caching; they do not force an additional in-memory copy when disk
caching is selected. To make that relationship explicit, the equivalent spelling is:

```sh
--cache_latents --cache_latents_to_disk \
--cache_text_encoder_outputs --cache_text_encoder_outputs_to_disk
```

Caching requires compatible dataset settings (no color
augmentation/random crop for latent caching, and no caption shuffling/token
warmup/tag dropout for text caching; see the main Anima guide).

Start with FP32 (`--mixed_precision=no`) for compatibility. It uses more memory
than BF16. Mixed precision depends on the installed PyTorch, Accelerate and
macOS versions and has not been validated by the FP32 smoke tests.

Use the default PyTorch attention. Avoid xformers, FlashAttention, SageAttention,
bitsandbytes optimizers, FP8, CUDA-specific H2D streaming
(`--block_swap_h2d_only`), and Unsloth offloaded checkpointing. Start without
`torch.compile`. Ordinary `--blocks_to_swap` has a non-CUDA implementation but
is not covered by the small training test.

## Validation scope

### Black preview images on PyTorch 2.6 MPS

An empty negative prompt gives Qwen3 an entirely masked source sequence.
PyTorch 2.6 MPS scaled dot-product attention can return NaNs for that mask,
where CPU attention returns zero. This can turn otherwise valid guided samples
into all-black PNGs, even before training starts. The LLM adapter now safely
handles fully masked rows, and the sampler reports non-finite conditioning,
latents, or decoded pixels instead of saving invalid previews. Restart an
already-running Python process to pick up this fix; changing the files does
not update code already loaded by that process. Black previews alone do not
establish that the trained checkpoint is damaged.

`python -m pytest tests/library/test_anima_mps.py -v` exercises small Anima
models using the real LoRA network, two AdamW updates, with and without gradient
checkpointing, finite gradients, frozen base parameters, safetensors saving,
MPS random-state restoration, and empty-source adapter attention against CPU
results. GPU tests skip when MPS is unavailable.
These tests do not load pretrained weights, run Qwen3/VAE caching, measure full
model memory or speed, or establish compatibility of the saved LoRA with
Draw Things. Full-model training and Draw Things import need separate checks.
