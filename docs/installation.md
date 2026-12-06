# Installation

TinySD requires **Python ≥ 3.9**. A CUDA GPU, Apple Silicon (`device="mps"`), or Google Cloud / Colab TPU (`device="tpu"` / `device="auto"`, via `torch_tpu` in `bfloat16`) is recommended; TinySD falls back to CPU (`float32`) otherwise.

## Standard Installation

Install from PyPI:

```bash
pip install tinysd
```

Or install from source in editable mode:

```bash
git clone https://github.com/stephenhky/TinySD.git
cd TinySD
pip install -e .
```

If you need a specific CUDA build of PyTorch, install PyTorch first following [pytorch.org](https://pytorch.org).

## Optional Extras

### FaceID & Automatic Face Cropping (`[face]`)

To use InsightFace-based FaceID adapters (`"faceid"`, `"faceid-portrait"`, `"faceid-plusv2"`) or automatic face cropping with `"plus-face"`, install the `face` extra (`insightface`, `onnxruntime`, `opencv-python`):

```bash
pip install "tinysd[face]"
# or from source:
pip install -e ".[face]"
```

```{note}
The `"plus-face"` preset works out of the box **without** installing `[face]`. When `[face]` is not installed, pre-crop reference images to head-and-shoulders (~1:1) so clothing and backgrounds do not bleed into generation.
```

### Testing & Documentation Extras

```bash
# Unit test runner (pytest)
pip install -e ".[test]"

# Building Sphinx documentation locally
pip install -e ".[docs]"
```

## Google Colab (TPU)

On a Google Colab **TPU** runtime, replace Colab's default PyTorch build with the matching CPU PyTorch wheel and `torch_tpu`, then install TinySD:

```bash
# 1. Remove any preinstalled CUDA torch or legacy torch_xla packages
pip uninstall -y torch torchvision torchaudio torch_xla

# 2. Install torch_tpu and TinySD against the PyTorch CPU wheel index
pip install torch_tpu tinysd --extra-index-url https://download.pytorch.org/whl/cpu

# Optional: include InsightFace + ONNX Runtime + OpenCV for FaceID adapters
# pip install "tinysd[face]" --extra-index-url https://download.pytorch.org/whl/cpu
```

If `torch` was already imported in the notebook before installation, restart the runtime (**Runtime → Restart session**), then construct `SDImageGenerator(..., device="tpu")` (or `device="auto"`). Models run natively in `bfloat16`; on TPU v5e/v6e runtimes, keep `low_memory=False` unless memory is constrained.
