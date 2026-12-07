# TinySD

TinySD is a small Python wrapper around [🤗 diffusers](https://github.com/huggingface/diffusers) for
**Stable Diffusion 1.x** and **SDXL**. It lets you generate images with a few lines of code while keeping
the conveniences of the AUTOMATIC1111 (A1111) WebUI:

- **A1111 prompt syntax**: `(word:1.3)`, `[word]`, `((word))`, `BREAK`, and `<lora:...>` tags are converted
  automatically to [Compel](https://github.com/damian0815/compel) syntax. Long prompts are not truncated.
- **A1111 sampler names**: `"Euler a"`, `"DPM++ 2M Karras"`, `"DPM++ 2M SDE Karras"`, `"UniPC"`, and others.
- **Flexible model loading**: Hugging Face Hub IDs (including `fp16`-only and single-file Hub repos, or
  `org/repo/file.safetensors` subpaths), local diffusers folders, direct URLs, or single `.safetensors` / `.ckpt`
  checkpoints (e.g. from Civitai).
- **Add-ons**: custom VAE, single or multiple LoRA weights (with adjustable `lora_scale`), single or multiple
  textual inversion embeddings (including multi-vector and dual-encoder SDXL embeddings), custom text encoder/tokenizer,
  and **face-reference IP-Adapters** (`plus-face`, `faceid`, `faceid-portrait`, `faceid-plusv2`) from 1 or multiple reference photos.
- **CLIP skip** for SD 1.x models, **CUDA / Apple Silicon (`mps`) / TPU (`tpu`)** support (`device="auto"`), and **reproducible seeds**.

## Installation

Requires Python ≥ 3.9. A CUDA GPU, Apple Silicon (`device="mps"`), or Google Cloud / Colab TPU (`device="tpu"` / `device="auto"`, via `torch_tpu` in `bfloat16`) is recommended; TinySD falls back to CPU (`float32`) otherwise.

```bash
git clone <this-repo> TinySD
cd TinySD
pip install -e .

# Optional: InsightFace + ONNX Runtime + OpenCV for FaceID adapters & automatic face cropping
pip install -e ".[face]"
```

If you need a specific CUDA build of PyTorch, install it first (see [pytorch.org](https://pytorch.org)).

### Google Colab (TPU)

On a Google Colab **TPU** runtime, replace Colab's default PyTorch build with the matching CPU PyTorch wheel and `torch_tpu`, then install TinySD:

```bash
# 1. Remove any preinstalled CUDA torch or legacy torch_xla packages
!pip uninstall -y torch torchvision torchaudio torch_xla

# 2. Install torch_tpu and TinySD against the PyTorch CPU wheel index
!pip install torch_tpu tinysd --extra-index-url https://download.pytorch.org/whl/cpu
# Optional: include InsightFace + ONNX Runtime + OpenCV for FaceID adapters
# !pip install "tinysd[face]" --extra-index-url https://download.pytorch.org/whl/cpu
```

If `torch` was already imported in the notebook before installation, click **Runtime → Restart session**, then construct `SDImageGenerator(..., device="tpu")` (or `device="auto"`). Models run natively in `bfloat16`; on TPU v5e/v6e runtimes, keep `low_memory=False` unless memory is constrained.

## Quick start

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

`generate_images` returns a `StableDiffusionOutput` dataclass that holds the generated PIL images and the
settings used to produce them (model, LoRA/VAE file names, prompts, size, steps, guidance scale, seed, device, and optional face-adapter metadata).
When `seed` is given, image `i` uses `seed + i`, so results are reproducible.

## Usage examples

### Stable Diffusion 1.5 with LoRA, VAE and CLIP skip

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

### Local single-file checkpoint and textual inversion

```python
from tinysd import SDImageGenerator

generator = SDImageGenerator(
    base_model_id="checkpoints/myModel_v10.safetensors",
    lora_weight_path=None,
    vae_weight_path=None,
    text_inversion_embedding_path=[
        "embeddings/ng_deepnegative_v1_75t.pt",
        "embeddings/badhandv4.pt",
    ],
)

result = generator.generate_images(
    positive_prompt="a cozy cabin in a snowy forest",
    negative_prompt="ng_deepnegative_v1_75t, badhandv4, blurry",  # registered by filename stem
)
```

### Photorealistic portraits from 1 or multiple reference face photos

Pass `face_adapter` when initializing `SDImageGenerator` and supply one or more reference photos via
`face_images` while keeping full A1111/Compel text-prompt control:

- `"plus-face"` (`h94/IP-Adapter`, Apache-2.0): works out of the box with no extra dependencies.
- `"faceid"`, `"faceid-portrait"`, `"faceid-plusv2"` (`h94/IP-Adapter-FaceID`): uses 512-D InsightFace
  ArcFace identity embeddings (install `pip install -e ".[face]"`). Multiple reference photos of the
  same person are automatically pooled (`combine="mean"` L2-normalized centroid, or `combine="stack"`
  for `faceid-portrait`).

| Preset | Feature Extractor | Companion LoRA? | Extra Deps (`pip install -e ".[face]"`) | Memory Footprint | Multi-Photo Default | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`plus-face`** | CLIP ViT-H vision encoder | No | No (uses OpenCV/InsightFace only if installed for cropping) | Higher (loads 632M CLIP ViT-H) | Pools all cropped faces | Zero-setup, Apache-2.0, soft likeness + style transfer |
| **`faceid`** | InsightFace (512-D ArcFace ID) | Yes | Yes | Lowest (no CLIP ViT-H) | `"mean"` (L2-normalized average) | Lightweight identity preservation with flexible prompts |
| **`faceid-portrait`** | InsightFace (512-D ArcFace ID) | No | Yes | Lowest (no CLIP ViT-H) | `"stack"` (keeps all `N` photo tokens) | 3–5+ photos of the same person; strong identity without locking pose |
| **`faceid-plusv2`** | InsightFace ID + CLIP ViT-H aligned face (`shortcut=True`) | Yes | Yes | Highest (loads both InsightFace + CLIP ViT-H) | `"mean"` | Maximum facial likeness + skin/hair/structure fidelity |

```python
from tinysd import SDImageGenerator

generator = SDImageGenerator(
    base_model_id="RunDiffusion/Juggernaut-XL-v9",
    scheduler_name="DPM++ 2M Karras",
    device="auto",               # uses CUDA, Apple Silicon MPS, TPU (torch_tpu), or CPU
    face_adapter="plus-face",    # or "faceid" / "faceid-portrait" / "faceid-plusv2"
    face_scale=0.65,
    low_memory=True,             # recommended on Google Colab T4/L4 (offloads encoders, enables VAE tiling)
)

# Pre-extract once if generating multiple scenes for the same person:
person_face = generator.prepare_face(["refs/girl_front.jpg", "refs/girl_side.jpg"])

result = generator.generate_images(
    positive_prompt=(
        "RAW photo, 1girl, young East Asian woman, sitting in a sunlit Tokyo cafe, "
        "(natural skin texture:1.2), soft bokeh, 85mm f/1.4"
    ),
    negative_prompt="(worst quality, low quality, plastic skin, cgi:1.3), blurry",
    face_images=person_face,     # accepts a path, PIL image, list of photos, or PreparedFaceConditioning
    face_scale=0.65,
    height=1024,
    width=832,
    steps=30,
    guidance_scale=5.5,
    seed=42,
    nbimages=2,
)
```

**Reference photo tips:**
- **3–5 clear photos** of the same person (front + slight three-quarter angles, even lighting, no sunglasses/masks or heavy beauty filters) produce the cleanest identity vector.
- If using `"plus-face"` **without** `.[face]` installed, pre-crop reference images to head-and-shoulders (~1:1) so clothing/backgrounds do not bleed into the prompt.
- Tune `face_scale` around `0.55–0.75` (lower for freer expressions/poses, higher for stricter facial likeness).
- **Google Colab (T4 / L4)**: Pass `low_memory=True` to load `fp16` weights with `low_cpu_mem_usage=True`, run InsightFace on CPU with immediate cache eviction, enable VAE slicing/tiling, and keep text/image encoders offloaded to CPU during UNet denoising.
- **Google Colab (TPU)**: Install `torch_tpu` with the matching PyTorch CPU wheel (`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`), restart the Colab session if `torch` was already imported, and pass `device="tpu"` (or `device="auto"`). Models run natively in `bfloat16` (keep `low_memory=False` on TPU v5e/v6e unless host/HBM memory is tight).

### Lower-level API

If you want to manage the pipeline yourself, for example to change the scheduler between runs or generate
a batch in one call:

```python
from tinysd import get_stable_diffusion_pipeline, generate_image, set_scheduler

pipe = get_stable_diffusion_pipeline(
    "stabilityai/stable-diffusion-xl-base-1.0",
    lora_weights_path=None,
    vae_input_path=None,
    cuda=True,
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

### Prompt conversion only

```python
from tinysd import convert_a1111_to_compel

convert_a1111_to_compel("a (cat:1.3) on a [mat]")
# 'a (cat)1.3 on a (mat)-'

convert_a1111_to_compel("a ((red)) car <lora:style:0.8>")
# 'a ((red)+)+ car'

convert_a1111_to_compel("a cat BREAK a dog")
# '("a cat", "a dog").and()'
```

Pass `convert_a1111_syntax=False` to `generate_image` if your prompts are already written in Compel syntax.

### Available schedulers

```python
from tinysd import SCHEDULERS
print(list(SCHEDULERS))
# ['Euler a', 'Euler', 'DPM++ 2M', 'DPM++ 2M Karras', 'DPM++ 2M SDE', 'DPM++ 2M SDE Karras',
#  'DPM++ SDE', 'DPM++ SDE Karras', 'Heun', 'KDPM2', 'KDPM2 a', 'DDIM', 'UniPC']
```

## Package layout

```
src/tinysd/
├── __init__.py     # public API
├── prompt.py       # A1111 -> Compel prompt conversion
├── schedulers.py   # SCHEDULERS registry and set_scheduler()
├── face.py         # face IP-Adapter presets & multi-photo conditioning
├── pipeline.py     # get_stable_diffusion_pipeline(): model, VAE, LoRA, embeddings, face adapters
├── generation.py   # generate_image(): Compel encoding + face/text inference
├── generator.py    # SDImageGenerator high-level class
├── schemas.py      # StableDiffusionOutput dataclass
├── utils.py        # internal helpers
└── sd.py           # backward-compatible re-exports
```

## Running tests

The unit tests mock all model loading, so they run quickly and need neither a GPU nor network access:

```bash
PYTHONPATH=src python -m unittest discover -s tests -t .
# or, with pytest installed:
pytest
```

## Notes

- The safety checker is disabled for SD 1.x pipelines.
- SD vs. SDXL is auto-detected from `.safetensors` headers, `model_index.json`, or model naming (and can be overridden with `is_sdxl=True/False`).
- Hugging Face repos with only `fp16` weights (e.g. `RunDiffusion/Juggernaut-XL-v9`) or only monolithic `.safetensors` files (e.g. `cyberdelia/CyberRealistic`) are handled automatically.
- `clip_skip` applies only to SD 1.x. SDXL always uses the penultimate hidden states.
