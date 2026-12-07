"""Internal helpers shared across TinySD modules."""

from contextlib import contextmanager
import gc
from typing import Iterable, List, Optional, Union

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
    """Ensure compatibility with transformers >= 5.6 where CLIPTextModel flattened ``.text_model``.

    If ``text_encoder`` lacks a ``text_model`` attribute, a property returning the
    encoder itself is added to its class, so Compel can keep accessing
    ``text_encoder.text_model``.

    Args:
        text_encoder: A text encoder module, or ``None`` (no-op).
    """
    if text_encoder is not None and not hasattr(text_encoder, "text_model"):
        setattr(type(text_encoder), "text_model", property(lambda self: self))


def _device_type(device: Optional[Union[str, torch.device]]) -> Optional[str]:
    """Return the normalized device type (e.g. ``'cuda'``, ``'mps'``, ``'tpu'``, ``'cpu'``)."""
    if device is None:
        return None
    if isinstance(device, torch.device) or hasattr(device, "type"):
        return str(device.type).lower()
    return str(device).strip().lower().split(":", 1)[0]


def _get_tpu_device(dev_spec: Optional[str] = None) -> torch.device:
    """Import ``torch_tpu`` and return the requested TPU ``torch.device``."""
    try:
        import torch_tpu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name == "torch_tpu" or (exc.name and exc.name.startswith("torch_tpu.")):
            raise RuntimeError(
                "TPU execution requires 'torch_tpu', which is not installed. "
                "On Google Colab, select a TPU runtime and install via: "
                "`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`"
            ) from exc
        raise RuntimeError(
            f"Failed to import 'torch_tpu' dependency ({exc}). "
            "Ensure 'torch' (CPU build) and 'torch_tpu' are installed properly."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            f"Failed to load 'torch_tpu' ({exc}). This usually means 'torch' and 'torch_tpu' "
            "versions or C++ ABIs do not match (or the runtime needs a restart after installation). "
            "Reinstall matching packages via: "
            "`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`"
        ) from exc

    spec = (dev_spec or "tpu").strip().lower()
    if not (spec == "tpu" or spec.startswith("tpu:")):
        spec = "tpu"
    return torch.device(spec)


def _is_tpu_available() -> bool:
    """Return ``True`` if ``torch_tpu`` is installed and a TPU accelerator is available."""
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        return False

    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "is_available", None)):
        try:
            if accel.is_available():
                cur_fn = getattr(accel, "current_accelerator", None)
                cur = cur_fn() if callable(cur_fn) else None
                if cur is None or _device_type(cur) == "tpu":
                    return True
        except Exception:
            pass

    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is not None and callable(getattr(tpu_mod, "is_available", None)):
        try:
            return bool(tpu_mod.is_available())
        except Exception:
            pass

    try:
        torch.empty(1, device="tpu")
        return True
    except Exception:
        return False


def _tpu_synchronize() -> None:
    """Synchronize pending TPU accelerator operations via ``torch.accelerator.synchronize()``."""
    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "synchronize", None)):
        try:
            accel.synchronize()
        except Exception:
            pass


def _empty_device_cache(device: Optional[Union[str, torch.device]] = None) -> None:
    """Synchronize/release unused CUDA, MPS, or TPU allocator cache and run Python GC."""
    dev_type = _device_type(device)
    if dev_type == "tpu":
        _tpu_synchronize()
    gc.collect()
    if dev_type == "tpu":
        accel = getattr(torch, "accelerator", None)
        if accel is not None and callable(getattr(accel, "empty_cache", None)):
            try:
                accel.empty_cache()
            except Exception:
                pass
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
    needs_tpu_sync = False
    for name in attr_names:
        mod = getattr(holder, name, None)
        if isinstance(mod, torch.nn.Module):
            param = next(mod.parameters(), None)
            if param is not None and param.device.type != "cpu":
                if param.device.type == "tpu":
                    needs_tpu_sync = True
                mods_to_move.append(mod)
    if needs_tpu_sync:
        _tpu_synchronize()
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
    if isinstance(target_device, torch.device) or hasattr(target_device, "type"):
        dev = target_device
    elif _device_type(target_device) == "tpu":
        dev = _get_tpu_device(target_device)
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
            if dev.type == "tpu":
                _tpu_synchronize()
            for mod in moved_modules:
                mod.to("cpu")
            _empty_device_cache(dev)
