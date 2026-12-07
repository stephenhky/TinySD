# Devices & Memory Optimization

TinySD supports CUDA GPUs, Apple Silicon (`mps`), Google Cloud / Colab TPUs (`tpu`), and CPU execution, along with a dedicated `low_memory=True` mode for memory-constrained environments.

## Device Selection & Precision

Pass `device` when initializing {py:class}`~tinysd.generator.SDImageGenerator` or calling {py:func}`~tinysd.pipeline.get_stable_diffusion_pipeline`:

| `device` Value | Resolution Behavior | Model Dtype |
| :--- | :--- | :--- |
| `"auto"` | Prefers `cuda` → `mps` → `tpu` (if `torch_tpu` is available) → `cpu` | `float16` (CUDA/MPS), `bfloat16` (TPU), `float32` (CPU) |
| `"cuda"` / `"cuda:0"` | Explicit NVIDIA CUDA GPU | `float16` |
| `"mps"` | Apple Silicon Metal Performance Shaders | `float16` |
| `"tpu"` / `"tpu:0"` | Google Cloud / Colab TPU via `torch_tpu` | `bfloat16` |
| `"cpu"` | CPU execution | `float32` |
| `None` *(default)* | Legacy `cuda=True` behavior (`cuda` if available, else `cpu`) | `float16` (CUDA) / `float32` (CPU) |

You can also pass a `torch.device` object directly. When generating via {py:meth}`~tinysd.generator.SDImageGenerator.generate_images`, the resolved execution device string (e.g. `"cuda"`, `"mps"`, `"tpu"`, `"cpu"`) is recorded on the returned {py:class}`~tinysd.schemas.StableDiffusionOutput` as `result.device`.

## Low-Memory Mode (`low_memory=True`)

Designed for constrained GPUs such as **Google Colab T4 (16 GB) / L4 (24 GB)**, passing `low_memory=True` enables several optimizations automatically:

1. **Lower peak RAM during loading**: prefers `variant="fp16"` and passes `low_cpu_mem_usage=True` to `from_pretrained` / `from_single_file` / `load_ip_adapter`.
2. **VAE slicing & tiling**: calls `pipe.enable_vae_slicing()` and `pipe.enable_vae_tiling()`.
3. **Encoder CPU offloading**: keeps `text_encoder`, `text_encoder_2`, and `image_encoder` on CPU, moving them onto the accelerator only for their brief encoding pass and immediately releasing allocator cache afterward.
4. **Lightweight face extraction**: downscales oversized reference photos to 1280 px (and CLIP crops to 512 px), runs InsightFace on CPU only, caches encoded CLIP tensors on CPU inside {py:class}`~tinysd.face.PreparedFaceConditioning`, and evicts the InsightFace analyzer from memory immediately after extraction.

```python
from tinysd import SDImageGenerator

generator = SDImageGenerator(
    base_model_id="RunDiffusion/Juggernaut-XL-v9",
    device="auto",
    face_adapter="faceid-plusv2",
    low_memory=True,
)
```

## Google Colab TPU Notes

- Install `torch_tpu` against the PyTorch CPU wheel index (see {doc}`../installation`).
- Restart the Colab session if `torch` was already imported before installing `torch_tpu`.
- Pass `device="tpu"` (or `device="auto"`). Models run natively in `bfloat16`.
- On TPU v5e/v6e runtimes, keep `low_memory=False` unless host or HBM memory is tight.
