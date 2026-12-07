# Models & Add-ons

{py:func}`~tinysd.pipeline.get_stable_diffusion_pipeline` and {py:class}`~tinysd.generator.SDImageGenerator` handle a wide variety of checkpoint formats and add-ons automatically.

## Base Model Loading

`base_model_id` accepts:

- **Hugging Face Hub diffusers repos**: e.g. `"stabilityai/stable-diffusion-xl-base-1.0"` or `"RunDiffusion/Juggernaut-XL-v9"`.
  - Deprecated IDs in {py:data}`~tinysd.pipeline.MODEL_ID_ALIASES` (such as `"runwayml/stable-diffusion-v1-5"`) are transparently remapped.
  - Repos that only publish `fp16` weight files automatically fall back to `variant="fp16"`.
  - Repos that contain only monolithic `.safetensors`/`.ckpt` checkpoints (no `model_index.json`, e.g. `"cyberdelia/CyberRealistic"`) are detected and loaded via `from_single_file`.
- **Hugging Face Hub file subpaths**: `"org/repo/path/to/model.safetensors"` or `"datasets/org/repo/model.safetensors"` (as well as `/blob/` URLs, which are normalized to `/resolve/`).
- **Local diffusers folders**: directories containing `model_index.json`.
- **Local single-file checkpoints & direct URLs**: `.safetensors` or `.ckpt` files (e.g. downloaded from Civitai).

### SD 1.x vs. SDXL Detection

TinySD auto-detects whether a checkpoint is SDXL or SD 1.x by inspecting `.safetensors` tensor keys, `model_index.json`, or the model name. You can always override auto-detection explicitly with `is_sdxl=True` or `is_sdxl=False`.

```{note}
For SD 1.x pipelines, the diffusers safety checker is disabled (`safety_checker=None`). For SDXL pipelines running in `float16` without a custom VAE, TinySD enables `force_upcast=True` on the built-in VAE to prevent NaN/black outputs.
```

## Custom VAE

Pass `vae_weight_path` (in `SDImageGenerator`) or `vae_input_path` (in `get_stable_diffusion_pipeline`) as a single `.safetensors`/`.pt`/`.ckpt` file, a Hub file subpath, a diffusers VAE directory, or a Hub repo ID:

```python
generator = SDImageGenerator(
    base_model_id="checkpoints/myModel_v10.safetensors",
    vae_weight_path="vae/vae-ft-mse-840000-ema-pruned.safetensors",
)
```

## LoRA Weights

Load a single LoRA or a list of LoRAs from local files, folders, Hub repo IDs, or `org/repo/file.safetensors` subpaths, and control their strength with `lora_scale`:

```python
generator = SDImageGenerator(
    base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
    lora_weight_path=[
        "loras/detail_tweaker.safetensors",
        "loras/film_grain.safetensors",
    ],
    lora_scale=[0.8, 0.5],
)
```

For a single LoRA, you can also override `lora_scale` per generation call:

```python
result = generator.generate_images(
    positive_prompt="portrait of an astronaut",
    negative_prompt="blurry",
    lora_scale=0.6,
)
```

## Textual Inversion Embeddings

Pass a single path, a list of paths, or an explicit `{token: path}` dictionary via `text_inversion_embedding_path`. By default, each embedding is registered under its filename stem (A1111 convention):

```python
generator = SDImageGenerator(
    base_model_id="checkpoints/myModel_v10.safetensors",
    text_inversion_embedding_path=[
        "embeddings/ng_deepnegative_v1_75t.pt",
        "embeddings/badhandv4.pt",
    ],
)

result = generator.generate_images(
    positive_prompt="a cozy cabin in a snowy forest",
    negative_prompt="ng_deepnegative_v1_75t, badhandv4, blurry",
)
```

- **Custom trigger tokens**: pass `text_inversion_token="my_token"` (or a matching list of tokens), or pass a `{token: path}` dict.
- **Multi-vector embeddings**: multi-vector tokens (e.g. `token`, `token_1`, `token_2`, ...) are expanded automatically in prompts before Compel encoding.
- **Dual-encoder SDXL embeddings**: `.safetensors`/`.pt` files containing both `"clip_l"` and `"clip_g"` keys are loaded into both SDXL text encoders automatically.

## Custom Text Encoder & Tokenizer

To replace the default text encoder and tokenizer, pass **both** `text_encoder_id` and `tokenizer_id`:

```python
generator = SDImageGenerator(
    base_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
    text_encoder_id="openai/clip-vit-large-patch14",
    tokenizer_id="openai/clip-vit-large-patch14",
)
```

If only one of `text_encoder_id` or `tokenizer_id` is supplied, TinySD emits a `UserWarning` and ignores both.
