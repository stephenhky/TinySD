# Face-Reference IP-Adapters

TinySD supports photorealistic portrait generation conditioned on **1 or multiple reference face photos** while retaining full A1111/Compel text-prompt control.

## Available Presets

Pass `face_adapter` when initializing {py:class}`~tinysd.generator.SDImageGenerator` or {py:func}`~tinysd.pipeline.get_stable_diffusion_pipeline`:

| Preset | Feature Extractor | Companion LoRA? | Extra Deps (`pip install "tinysd[face]"`) | Memory Footprint | Multi-Photo Default | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`plus-face`** | CLIP ViT-H vision encoder | No | No (uses OpenCV/InsightFace only if installed for cropping) | Higher (loads 632M CLIP ViT-H) | Pools all cropped faces | Zero-setup, Apache-2.0, soft likeness + style transfer |
| **`ip-adapter-plus`** | CLIP ViT-H vision encoder | No | No | Higher | Pools all cropped faces | General visual reference fallback |
| **`faceid`** | InsightFace (512-D ArcFace ID) | Yes | Yes | Lowest (no CLIP ViT-H) | `"mean"` (L2-normalized average) | Lightweight identity preservation with flexible prompts |
| **`faceid-portrait`** | InsightFace (512-D ArcFace ID) | No | Yes | Lowest (no CLIP ViT-H) | `"stack"` (keeps all `N` photo tokens) | 3–5+ photos of the same person; strong identity without locking pose |
| **`faceid-plusv2`** | InsightFace ID + CLIP ViT-H aligned face (`shortcut=True`) | Yes | Yes | Highest (loads both InsightFace + CLIP ViT-H) | `"mean"` | Maximum facial likeness + skin/hair/structure fidelity |

All presets support both **SD 1.5** and **SDXL** pipelines automatically. You can also pass a local adapter weight file, a Hugging Face subpath (`org/repo/path/weight.safetensors`), or a custom {py:class}`~tinysd.face.FaceAdapterSpec`.

## Basic Workflow

```python
from tinysd import SDImageGenerator

generator = SDImageGenerator(
    base_model_id="RunDiffusion/Juggernaut-XL-v9",
    scheduler_name="DPM++ 2M Karras",
    device="auto",               # uses CUDA, Apple Silicon MPS, TPU (torch_tpu), or CPU
    face_adapter="plus-face",    # or "faceid" / "faceid-portrait" / "faceid-plusv2"
    face_scale=0.65,
    low_memory=True,             # recommended on Google Colab T4/L4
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

## Multi-Photo Pooling (`mean` vs. `stack`)

When supplying multiple photos of the same person:

- **`mode="clip"` (`plus-face`)**: all cropped faces are passed to Diffusers' IP-Adapter cross-attention so features are pooled across every angle and lighting condition.
- **`combine="mean"`** (default for `faceid` and `faceid-plusv2`): averages all 512-D ArcFace embeddings and L2-normalizes the centroid into a single stable identity vector of shape `(1, 1, 512)`.
- **`combine="stack"`** (default for `faceid-portrait`): keeps all `N` photo embeddings as separate tokens of shape `(1, N, 512)`.

You can override the default pooling strategy with `combine="mean"` or `combine="stack"` in {py:meth}`~tinysd.generator.SDImageGenerator.prepare_face` or `face_combine=...` in {py:meth}`~tinysd.generator.SDImageGenerator.generate_images`.

## Pure Text-to-Image on a Face-Adapter Pipeline

If a pipeline has a `face_adapter` loaded and you call `generate_images(..., face_images=None)`, TinySD temporarily sets the IP-Adapter scale to `0.0` and supplies zeroed fallback conditioning so pure text-to-image generation still works seamlessly on the same pipeline.

## Reference Photo Tips

- **3–5 clear photos** of the same person (front + slight three-quarter angles, even lighting, no sunglasses/masks or heavy beauty filters) produce the cleanest identity vector.
- If using `"plus-face"` **without** `.[face]` installed, pre-crop reference images to head-and-shoulders (~1:1) so clothing/backgrounds do not bleed into the prompt.
- Tune `face_scale` around `0.55–0.75` (lower for freer expressions/poses, higher for stricter facial likeness).
- Call {py:func}`~tinysd.face.clear_face_analyzer_cache` if you want to manually release the cached InsightFace ONNX model from memory (done automatically when `low_memory=True`).
