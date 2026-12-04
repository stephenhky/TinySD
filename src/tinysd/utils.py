"""Internal helpers shared across TinySD modules."""

from contextlib import contextmanager
import gc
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


def _empty_device_cache(device: Optional[Union[str, torch.device]] = None) -> None:
    """Run Python garbage collection and release unused CUDA/MPS allocator cache."""
    gc.collect()
    dev_type = (
        device.type
        if isinstance(device, torch.device)
        else (str(device).split(":", 1)[0].lower() if device is not None else None)
    )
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
    moved = False
    for name in attr_names:
        mod = getattr(holder, name, None)
        if isinstance(mod, torch.nn.Module):
            param = next(mod.parameters(), None)
            if param is not None and param.device.type != "cpu":
                mod.to("cpu")
                moved = True
    return moved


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
    dev = target_device if isinstance(target_device, torch.device) else torch.device(target_device)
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
            for mod in moved_modules:
                mod.to("cpu")
            _empty_device_cache(dev)
