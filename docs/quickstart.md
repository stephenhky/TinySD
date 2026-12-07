# Quick Start

TinySD exposes both a high-level stateful class ({py:class}`~tinysd.generator.SDImageGenerator`) and lower-level functional helpers ({py:func}`~tinysd.pipeline.get_stable_diffusion_pipeline`, {py:func}`~tinysd.schedulers.set_scheduler`, {py:func}`~tinysd.generation.generate_image`).

## High-Level API (`SDImageGenerator`)

Use {py:class}`~tinysd.generator.SDImageGenerator` to load a model once and generate multiple images or batches:

```python
from tinysd import SDImageGenerator

generator = SDImageGenerator(
    base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
    lora_weight_path=None,
    vae_weight_path=None,
    scheduler_name="DPM++ 2M Karras",
)

result = generator.generate_images(
    positive_prompt="a (fluffy cat:1.3) sitting on a windowsill, golden hour, ((highly detailed))",
    negative_prompt="blurry, [low quality], watermark",
    height=1024,
    width=1024,
    steps=30,
    guidance_scale=7.0,
    seed=42,
    nbimages=2,
)

for i, image in enumerate(result.images):
    image.save(f"cat_{i}.png")

print(result.seed, result.steps, result.device, result.base_model_id)
```

{py:meth}`~tinysd.generator.SDImageGenerator.generate_images` returns a {py:class}`~tinysd.schemas.StableDiffusionOutput` dataclass containing the generated PIL images and the metadata used to produce them (`base_model_id`, `lora_file_name`, `vae_file_name`, prompts, dimensions, `steps`, `guidance_scale`, `seed`, `device`, and optional face-adapter metadata).

When `seed` is provided, image `i` uses `seed + i`, making multi-image runs deterministic and reproducible.

## Stable Diffusion 1.5 with LoRA, VAE, and CLIP Skip

```python
from pathlib import Path
from tinysd import SDImageGenerator

generator = SDImageGenerator(
    base_model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",  # "runwayml/..." is aliased automatically
    lora_weight_path=Path("loras/my_style.safetensors"),          # file, folder, or Hub repo ID
    vae_weight_path="vae/vae-ft-mse-840000-ema-pruned.safetensors",
    scheduler_name="Euler a",
)

result = generator.generate_images(
    positive_prompt="portrait of a knight, (intricate armor:1.2), BREAK dramatic lighting, castle background",
    negative_prompt="(worst quality:1.4), lowres, bad anatomy",
    seed=1234,
    clip_skip=2,
)
result.images[0].save("knight.png")
```

## Lower-Level Functional API

If you want direct control over the underlying `diffusers` pipeline — for example, to swap schedulers between runs or generate a batch of different prompts in one pipeline call — use {py:func}`~tinysd.pipeline.get_stable_diffusion_pipeline`, {py:func}`~tinysd.schedulers.set_scheduler`, and {py:func}`~tinysd.generation.generate_image`:

```python
from tinysd import get_stable_diffusion_pipeline, generate_image, set_scheduler

pipe = get_stable_diffusion_pipeline(
    "stabilityai/stable-diffusion-xl-base-1.0",
    lora_weights_path=None,
    vae_input_path=None,
    device="auto",
)

set_scheduler(pipe, "UniPC")

images = generate_image(
    positive_prompt=["a red apple", "a green pear"],   # one image per prompt
    negative_prompt=["blurry", "blurry"],
    stable_diffusion_pipeline=pipe,
    height=1024,
    width=1024,
    steps=25,
    seed=7,                                            # prompt i uses seed + i
)
```
