"""Internal helpers shared across TinySD modules."""

from contextlib import contextmanager
import gc
import os
from typing import Iterable, List, Optional, Tuple, Union

from diffusers import StableDiffusionXLPipeline
import torch


def _is_sdxl_pipeline(pipe) -> bool:
    """Return whether ``pipe`` is a Stable Diffusion XL pipeline.

    A pipeline is considered SDXL if it is a :class:`StableDiffusionXLPipeline`
    instance, or if it has both a second tokenizer and a second text encoder.

    Args:
        pipe: A diffusers pipeline (or duck-typed equivalent).

    Returns:
        ``True`` if the pipeline is SDXL-like, ``False`` otherwise.
    """
    return (
        isinstance(pipe, StableDiffusionXLPipeline)
        or (getattr(pipe, "tokenizer_2", None) is not None and getattr(pipe, "text_encoder_2", None) is not None)
    )


def _ensure_text_model_attr(text_encoder) -> None:
    """Ensure compatibility with transformers >= 5.6 where CLIPTextModel flattened `.text_model`.

    If ``text_encoder`` lacks a ``text_model`` attribute, a property returning the
    encoder itself is added to its class, so Compel can keep accessing
    ``text_encoder.text_model``.

    Args:
        text_encoder: A text encoder module, or ``None`` (no-op).
    """
    if text_encoder is not None and not hasattr(text_encoder, "text_model"):
        setattr(type(text_encoder), "text_model", property(lambda self: self))


def _device_type(device: Optional[Union[str, torch.device]]) -> Optional[str]:
    """Return the normalized device type (e.g. ``'cuda'``, ``'mps'``, ``'xla'``, ``'cpu'``)."""
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device.type
    dev = str(device).strip().lower()
    if dev == "tpu" or dev.startswith("tpu:"):
        return "xla"
    return dev.split(":", 1)[0]


def _get_xla_device(dev_spec: Optional[str] = None) -> torch.device:
    """Return the active PyTorch/XLA TPU ``torch.device``, raising ``RuntimeError`` if unavailable."""
    try:
        import torch_xla
    except ImportError as exc:
        raise RuntimeError(
            "TPU/XLA execution requires 'torch_xla', which is not installed. "
            "On Google Colab, select a TPU runtime and ensure 'torch_xla' is installed."
        ) from exc

    idx: Optional[int] = None
    if dev_spec and ":" in dev_spec:
        idx_str = dev_spec.split(":", 1)[1].strip()
        if idx_str.isdigit():
            idx = int(idx_str)

    device_fn = getattr(torch_xla, "device", None)
    if callable(device_fn):
        return device_fn(idx) if idx is not None else device_fn()

    from torch_xla.core import xla_model as xm

    return xm.xla_device(idx) if idx is not None else xm.xla_device()


def _is_tpu_available() -> bool:
    """Return ``True`` if ``torch_xla`` is installed and a non-CPU TPU/XLA device is available."""
    if os.environ.get("PJRT_DEVICE", "").strip().upper() == "CPU":
        return False
    try:
        dev = _get_xla_device()
        return isinstance(dev, torch.device) and dev.type == "xla"
    except Exception:
        return False


def _xla_sync() -> None:
    """Flush pending lazy XLA operations (``torch_xla.sync()`` / ``xm.mark_step()``) if loaded."""
    try:
        import torch_xla
    except ImportError:
        return

    sync_fn = getattr(torch_xla, "sync", None)
    if callable(sync_fn):
        sync_fn()
        return

    try:
        from torch_xla.core import xla_model as xm

        xm.mark_step()
    except Exception:
        pass


def _inference_context(
    use_inference_mode: bool = True,
    device: Optional[Union[str, torch.device]] = None,
):
    """Return ``torch.inference_mode()`` unless targeting XLA (where ``torch.no_grad()`` is needed)."""
    if use_inference_mode and _device_type(device) != "xla":
        return torch.inference_mode()
    return torch.no_grad()


def _empty_device_cache(device: Optional[Union[str, torch.device]] = None) -> None:
    """Flush XLA lazy ops (if applicable), run GC, and release unused CUDA/MPS allocator cache."""
    dev_type = _device_type(device)
    if dev_type == "xla":
        _xla_sync()
    gc.collect()
    if dev_type in (None, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if (
        dev_type in (None, "mps")
        and hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def _offload_modules_to_cpu(holder, attr_names: Iterable[str]) -> bool:
    """Move any ``torch.nn.Module`` attributes in ``attr_names`` on ``holder`` to CPU."""
    mods_to_move: List[torch.nn.Module] = []
    needs_xla_sync = False
    for name in attr_names:
        mod = getattr(holder, name, None)
        if isinstance(mod, torch.nn.Module):
            param = next(mod.parameters(), None)
            if param is not None and param.device.type != "cpu":
                if param.device.type == "xla":
                    needs_xla_sync = True
                mods_to_move.append(mod)
    if needs_xla_sync:
        _xla_sync()
    for mod in mods_to_move:
        mod.to("cpu")
    return bool(mods_to_move)


@contextmanager
def _temporary_modules_on_device(
    holder,
    attr_names: Iterable[str],
    target_device: Union[str, torch.device],
    enabled: bool = False,
):
    """Temporarily move offloaded ``torch.nn.Module`` attributes onto ``target_device``.

    When ``enabled`` is ``True`` and ``target_device`` is non-CPU, any module in
    ``attr_names`` currently residing on CPU is moved to ``target_device`` for the
    duration of the ``with`` block and returned to CPU (with cache cleanup) on exit.
    """
    if isinstance(target_device, torch.device):
        dev = target_device
    elif _device_type(target_device) == "xla":
        dev = _get_xla_device(target_device)
    else:
        dev = torch.device(target_device)

    moved_modules: List[torch.nn.Module] = []
    if enabled and dev.type != "cpu":
        for name in attr_names:
            mod = getattr(holder, name, None)
            if isinstance(mod, torch.nn.Module):
                param = next(mod.parameters(), None)
                if param is not None and param.device.type != dev.type:
                    mod.to(dev)
                    moved_modules.append(mod)
    try:
        yield
    finally:
        if moved_modules:
            if dev.type == "xla":
                _xla_sync()
            for mod in moved_modules:
                mod.to("cpu")
            _empty_device_cache(dev)
