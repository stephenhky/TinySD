"""Construction of Stable Diffusion / SDXL pipelines with optional VAE, LoRA and embeddings."""

import json
import os
from os import PathLike
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union
import warnings

import torch
from diffusers import (
    AutoencoderKL,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
)
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, CLIPVisionModelWithProjection

from .face import FaceAdapterSpec, resolve_face_adapter_spec
from .schedulers import set_scheduler
from .utils import (
    _device_type,
    _empty_device_cache,
    _ensure_text_model_attr,
    _get_tpu_device,
    _is_sdxl_pipeline,
    _is_tpu_available,
    _offload_modules_to_cpu,
    _tpu_synchronize,
)

#: Deprecated model IDs mapped to their current Hugging Face Hub location.
MODEL_ID_ALIASES = {
    "runwayml/stable-diffusion-v1-5": "stable-diffusion-v1-5/stable-diffusion-v1-5",
}

_CHECKPOINT_EXTS = (".safetensors", ".ckpt")
_EMBEDDING_EXTS = (".pt", ".safetensors", ".bin", ".ckpt")
_WEIGHT_FILE_EXTS = (".safetensors", ".ckpt", ".pt", ".bin")


def _normalize_hf_url(spec: str) -> str:
    """Rewrite Hugging Face ``/blob/`` file URLs to direct ``/resolve/`` download URLs."""
    if spec.startswith(("http://huggingface.co/", "https://huggingface.co/")) and "/blob/" in spec:
        return spec.replace("/blob/", "/resolve/", 1)
    return spec


def _resolve_hub_file_subpath(spec: str) -> str:
    """Resolve ``org/repo/path/to/file.ext`` or ``datasets/org/repo/file.ext`` via Hugging Face Hub.

    Local paths, URLs, and standard two-part ``org/repo`` Hub IDs are returned unchanged.
    """
    spec = _normalize_hf_url(spec)
    if (
        os.path.exists(spec)
        or spec.startswith(("http://", "https://", "/", "./", "../", "~"))
        or "\\" in spec
    ):
        return spec

    clean = spec.split("?", 1)[0]
    if not clean.lower().endswith(_WEIGHT_FILE_EXTS):
        return spec

    parts = [p for p in clean.split("/") if p]
    if len(parts) >= 4 and parts[0] == "datasets":
        repo_id = f"{parts[1]}/{parts[2]}"
        filename = "/".join(parts[3:])
        return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    if len(parts) >= 3:
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:])
        return hf_hub_download(repo_id=repo_id, filename=filename)
    return spec


def _is_single_file_checkpoint(model_id: str) -> bool:
    """Return whether ``model_id`` points to a single-file ``.safetensors``/``.ckpt`` checkpoint."""
    if os.path.isfile(model_id) and model_id.lower().endswith(_CHECKPOINT_EXTS):
        return True
    if model_id.startswith(("http://", "https://")):
        url_path = model_id.split("?", 1)[0].lower()
        return url_path.endswith(_CHECKPOINT_EXTS)
    return False


def _detect_is_sdxl(model_id: str) -> bool:
    """Detect whether ``model_id`` targets SDXL rather than Stable Diffusion 1.x/2.x."""
    if os.path.isfile(model_id):
        if model_id.lower().endswith(".safetensors") and os.path.getsize(model_id) > 0:
            try:
                with safe_open(model_id, framework="pt") as f:
                    keys = list(f.keys())
                if any(k.startswith(("conditioner.embedders.1.", "text_encoder_2.")) for k in keys):
                    return True
                if any(k.startswith(("cond_stage_model.", "first_stage_model.", "text_encoder.")) for k in keys):
                    return False
            except Exception:
                pass
        name = os.path.basename(model_id).lower()
        return "xl" in name or "helloworld" in name

    if os.path.isdir(model_id):
        index_path = os.path.join(model_id, "model_index.json")
        if os.path.isfile(index_path):
            try:
                with open(index_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                cls_name = str(data.get("_class_name", ""))
                if cls_name:
                    return "xl" in cls_name.lower()
            except Exception:
                pass
        name = os.path.basename(os.path.normpath(model_id)).lower()
        return "xl" in name or "helloworld" in name

    lowered = model_id.lower()
    return "xl" in lowered or "helloworld" in lowered


def _is_missing_variant_error(exc: BaseException) -> bool:
    """Return whether ``exc`` indicates missing un-suffixed weight files (e.g. fp16-only repos)."""
    msg = str(exc).lower()
    return "no file named" in msg or ("variant" in msg and "safetensors" in msg)


def _is_sdxl_mismatch_error(exc: BaseException) -> bool:
    """Return whether ``exc`` indicates an SDXL repository was loaded with ``StableDiffusionPipeline``."""
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in ("feature_extractor", "text_encoder_2", "stablediffusionxl", "addition_embed_type")
    )


def _select_hub_checkpoint_file(files: Sequence[str], prefer_fp16: bool) -> Optional[str]:
    """Pick the best monolithic checkpoint file from a single-file Hugging Face repository."""
    candidates = [
        f for f in files
        if f.lower().endswith(_CHECKPOINT_EXTS)
        and not any(
            part in f.lower()
            for part in ("vae/", "lora/", "embeddings/", "textual_inversion", "controlnet")
        )
    ]
    if not candidates:
        return None

    non_inpaint = [f for f in candidates if "inpaint" not in f.lower()]
    pool = non_inpaint or candidates

    def _score(fname: str) -> Tuple[int, int, int, str]:
        low = fname.lower()
        is_safetensors = 1 if low.endswith(".safetensors") else 0
        is_root = 1 if "/" not in fname else 0
        fp16_match = (1 if "fp16" in low else 0) if prefer_fp16 else (1 if "fp16" not in low else 0)
        return (is_safetensors, is_root, fp16_match, fname)

    return max(pool, key=_score)


def _from_pretrained_with_variant_fallback(
    cls,
    model_id: str,
    dtype: torch.dtype,
    variant: Optional[str],
    extra_kwargs: dict,
    prefer_fp16_variant: bool = False,
):
    """Call ``cls.from_pretrained`` with automatic ``variant='fp16'`` fallback (or fp16-first)."""
    if variant is not None:
        return cls.from_pretrained(model_id, torch_dtype=dtype, variant=variant, **extra_kwargs)
    if prefer_fp16_variant and dtype in (torch.float16, torch.bfloat16):
        try:
            return cls.from_pretrained(model_id, torch_dtype=dtype, variant="fp16", **extra_kwargs)
        except (OSError, ValueError) as exc:
            if _is_missing_variant_error(exc):
                return cls.from_pretrained(model_id, torch_dtype=dtype, **extra_kwargs)
            raise
    try:
        return cls.from_pretrained(model_id, torch_dtype=dtype, **extra_kwargs)
    except (OSError, ValueError) as exc:
        if _is_missing_variant_error(exc):
            return cls.from_pretrained(model_id, torch_dtype=dtype, variant="fp16", **extra_kwargs)
        raise


def _resolve_device_and_dtype(
    cuda: bool = True,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[Union[str, torch.device], torch.dtype]:
    """Resolve target execution device (``cuda`` / ``mps`` / ``tpu`` / ``cpu``) and model dtype."""
    if isinstance(device, torch.device):
        if device.type == "tpu":
            return device, torch.bfloat16
        if device.type in ("cuda", "mps"):
            return device, torch.float16
        if device.type == "cpu":
            return "cpu", torch.float32
        return device, torch.float32

    if device is not None:
        dev = device.strip().lower()
        if dev == "auto":
            if torch.cuda.is_available():
                return "cuda", torch.float16
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps", torch.float16
            if _is_tpu_available():
                return _get_tpu_device(), torch.bfloat16
            return "cpu", torch.float32
        if dev == "tpu" or dev.startswith("tpu:"):
            return _get_tpu_device(dev), torch.bfloat16
        if dev in ("cuda", "mps", "cpu") or dev.startswith("cuda:"):
            dtype = torch.float16 if (dev.startswith("cuda") or dev == "mps") else torch.float32
            return dev, dtype
        raise ValueError(
            f"Unknown device {device!r}. Choose 'auto', 'cuda', 'mps', 'tpu', or 'cpu'."
        )

    use_cuda = bool(cuda and torch.cuda.is_available())
    return ("cuda", torch.float16) if use_cuda else ("cpu", torch.float32)


def _load_vae(
    pipe: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
    vae_input_path: Optional[Union[PathLike, str]],
    dtype: torch.dtype,
    target_device: Union[str, torch.device],
    variant: Optional[str] = None,
    low_memory: bool = False,
) -> bool:
    """Load an optional custom VAE into ``pipe``. Returns ``True`` if a custom VAE was loaded."""
    if vae_input_path is None:
        return False
    vae_path_str = vae_input_path if isinstance(vae_input_path, str) else vae_input_path.as_posix()
    vae_path_str = vae_path_str.strip()
    if not vae_path_str or vae_path_str == ".":
        return False

    vae_path_str = _resolve_hub_file_subpath(vae_path_str)
    is_single_vae = os.path.isfile(vae_path_str) or (
        vae_path_str.startswith(("http://", "https://"))
        and vae_path_str.split("?", 1)[0].lower().endswith(_WEIGHT_FILE_EXTS)
    )
    vae_extra = {"low_cpu_mem_usage": True} if low_memory else {}

    if is_single_vae:
        try:
            pipe.vae = AutoencoderKL.from_single_file(vae_path_str, torch_dtype=dtype, **vae_extra)
        except Exception:
            if not os.path.isfile(vae_path_str):
                raise
            if vae_path_str.lower().endswith(".safetensors"):
                vae_weights = load_file(vae_path_str)
            else:
                raw = torch.load(vae_path_str, map_location="cpu", weights_only=False)
                vae_weights = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
            pipe.vae.load_state_dict(vae_weights, strict=False)
    else:
        pipe.vae = _from_pretrained_with_variant_fallback(
            AutoencoderKL,
            vae_path_str,
            dtype,
            variant,
            vae_extra,
            prefer_fp16_variant=low_memory,
        )

    if _device_type(target_device) != "cpu":
        pipe.vae = pipe.vae.to(target_device, dtype=dtype)
    return True


def _load_single_lora(
    pipe: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
    lora_spec: Union[PathLike, str],
    adapter_name: Optional[str] = None,
) -> bool:
    """Load a single LoRA file, directory, or Hub repo ID into ``pipe``."""
    lora_path_str = lora_spec if isinstance(lora_spec, str) else lora_spec.as_posix()
    lora_path_str = lora_path_str.strip()
    if not lora_path_str or lora_path_str == ".":
        return False

    lora_path_str = _resolve_hub_file_subpath(lora_path_str)
    adapter_kw = {"adapter_name": adapter_name} if adapter_name is not None else {}

    if os.path.isfile(lora_path_str):
        pipe.load_lora_weights(
            os.path.dirname(lora_path_str) or ".",
            weight_name=os.path.basename(lora_path_str),
            **adapter_kw,
        )
    elif os.path.isdir(lora_path_str):
        default_file = os.path.join(lora_path_str, "pytorch_lora_weights.safetensors")
        if os.path.isfile(default_file):
            pipe.load_lora_weights(
                lora_path_str,
                weight_name="pytorch_lora_weights.safetensors",
                **adapter_kw,
            )
        else:
            safetensor_files = sorted(
                f for f in os.listdir(lora_path_str) if f.lower().endswith(".safetensors")
            )
            if len(safetensor_files) == 1:
                pipe.load_lora_weights(lora_path_str, weight_name=safetensor_files[0], **adapter_kw)
            else:
                pipe.load_lora_weights(lora_path_str, **adapter_kw)
    else:
        try:
            pipe.load_lora_weights(lora_path_str, **adapter_kw)
        except (OSError, ValueError) as exc:
            if "pytorch_lora_weights" not in str(exc) and "no file named" not in str(exc).lower():
                raise
            repo_files = [
                f for f in list_repo_files(lora_path_str)
                if f.lower().endswith(".safetensors")
            ]
            if not repo_files:
                raise
            pipe.load_lora_weights(lora_path_str, weight_name=repo_files[0], **adapter_kw)
    return True


def _load_loras(
    pipe: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
    lora_weights_path: Optional[Union[PathLike, str, Sequence[Union[PathLike, str]]]],
    lora_scale: Optional[Union[float, Sequence[float]]] = None,
    preloaded_adapters: Optional[Sequence[Tuple[str, float]]] = None,
) -> None:
    """Load one or more LoRA adapters and configure optional adapter scaling."""
    base_names = [name for name, _ in (preloaded_adapters or ())]
    base_weights = [float(weight) for _, weight in (preloaded_adapters or ())]

    if lora_weights_path is None:
        if base_names:
            pipe.set_adapters(base_names, adapter_weights=base_weights)
        return

    if isinstance(lora_weights_path, (list, tuple)) or base_names:
        raw_seq = (
            lora_weights_path
            if isinstance(lora_weights_path, (list, tuple))
            else [lora_weights_path]
        )
        items = [p for p in raw_seq if p is not None and str(p).strip()]
        if not items:
            if base_names:
                pipe.set_adapters(base_names, adapter_weights=base_weights)
            return
        adapter_names: List[str] = []
        for idx, item in enumerate(items):
            name = f"lora_{idx}"
            if _load_single_lora(pipe, item, adapter_name=name):
                adapter_names.append(name)
        if not adapter_names:
            if base_names:
                pipe.set_adapters(base_names, adapter_weights=base_weights)
            return
        if isinstance(lora_scale, (list, tuple)):
            if len(lora_scale) != len(adapter_names):
                raise ValueError(
                    f"lora_scale length ({len(lora_scale)}) must match loaded LoRAs ({len(adapter_names)})."
                )
            weights = [float(w) for w in lora_scale]
        elif lora_scale is not None:
            weights = [float(lora_scale)] * len(adapter_names)
        else:
            weights = [1.0] * len(adapter_names)
        pipe.set_adapters(base_names + adapter_names, adapter_weights=base_weights + weights)
    else:
        loaded = _load_single_lora(pipe, lora_weights_path)
        if loaded and lora_scale is not None:
            if isinstance(lora_scale, (list, tuple)):
                if len(lora_scale) != 1:
                    raise ValueError("Single LoRA expects a float lora_scale or a 1-element sequence.")
                pipe._tinysd_lora_scale = float(lora_scale[0])
            else:
                pipe._tinysd_lora_scale = float(lora_scale)


def _load_face_adapter(
    pipe: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
    face_adapter: Optional[Union[str, PathLike, FaceAdapterSpec]],
    is_sdxl: bool,
    dtype: torch.dtype,
    target_device: Union[str, torch.device],
    face_scale: float = 0.6,
    face_lora_scale: float = 1.0,
    face_image_encoder_path: Optional[Union[PathLike, str]] = None,
    low_memory: bool = False,
) -> List[Tuple[str, float]]:
    """Load an optional IP-Adapter / FaceID model into ``pipe``.

    Returns any PEFT FaceID LoRA ``(adapter_name, weight)`` pairs registered so
    subsequent user LoRA loading keeps both active simultaneously.
    """
    if face_adapter is None:
        return []
    if isinstance(face_adapter, (str, PathLike)) and not str(face_adapter).strip():
        return []

    spec = resolve_face_adapter_spec(
        face_adapter,
        is_sdxl=is_sdxl,
        image_encoder_path=face_image_encoder_path,
    )

    if spec.image_encoder_repo is not None:
        enc_kwargs = {}
        if spec.image_encoder_subfolder:
            enc_kwargs["subfolder"] = spec.image_encoder_subfolder
        if low_memory:
            enc_kwargs["low_cpu_mem_usage"] = True
        image_encoder = _from_pretrained_with_variant_fallback(
            CLIPVisionModelWithProjection,
            spec.image_encoder_repo,
            dtype,
            variant=None,
            extra_kwargs=enc_kwargs,
            prefer_fp16_variant=low_memory,
        )
        # In low_memory mode, keep image_encoder on CPU; face.py hops it briefly when encoding faces.
        if _device_type(target_device) != "cpu" and not low_memory:
            image_encoder = image_encoder.to(target_device)
        pipe.register_modules(image_encoder=image_encoder)

    ip_kwargs = {"low_cpu_mem_usage": True} if low_memory else {}
    pipe.load_ip_adapter(
        spec.repo_id,
        subfolder=spec.subfolder,
        weight_name=spec.weight_name,
        image_encoder_folder=None,
        **ip_kwargs,
    )
    if low_memory:
        _empty_device_cache(target_device)
    pipe.set_ip_adapter_scale(float(face_scale))

    if spec.shortcut:
        unet = getattr(pipe, "unet", None)
        proj_container = getattr(unet, "encoder_hid_proj", None)
        proj_layers = getattr(proj_container, "image_projection_layers", None)
        if isinstance(proj_layers, (list, tuple, torch.nn.ModuleList)) and len(proj_layers) > 0:
            proj_layers[0].shortcut = True
            proj_layers[0].shortcut_scale = 1.0

    unet = getattr(pipe, "unet", None)
    peft_cfg = getattr(unet, "peft_config", None)
    faceid_names = (
        sorted(k for k in peft_cfg.keys() if str(k).startswith("faceid_"))
        if isinstance(peft_cfg, dict)
        else []
    )
    if not faceid_names and spec.lora_repo_id and spec.lora_weight_name:
        pipe.load_lora_weights(
            spec.lora_repo_id,
            weight_name=spec.lora_weight_name,
            adapter_name="faceid_0",
        )
        faceid_names = ["faceid_0"]

    pipe._tinysd_face_adapter_spec = spec
    pipe._tinysd_face_adapter_mode = spec.mode
    pipe._tinysd_face_default_combine = spec.default_combine
    pipe._tinysd_face_scale = float(face_scale)
    return [(name, float(face_lora_scale)) for name in faceid_names]


def _infer_embedding_token(path_str: str) -> Optional[str]:
    """Infer the trigger token from an embedding filename stem (A1111 convention)."""
    clean = path_str.split("?", 1)[0].rstrip("/\\")
    basename = os.path.basename(clean)
    stem, ext = os.path.splitext(basename)
    if ext.lower() in _EMBEDDING_EXTS and stem:
        return stem
    return None


def _read_embedding_state_dict(path_str: str):
    """Load an embedding file's state dict from disk (``.safetensors`` or PyTorch ``.pt``/``.bin``)."""
    if path_str.lower().endswith(".safetensors"):
        return load_file(path_str)
    return torch.load(path_str, map_location="cpu", weights_only=False)


def _load_single_textual_inversion(
    pipe: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
    raw_path: Union[PathLike, str],
    explicit_token: Optional[str] = None,
) -> None:
    """Load one textual inversion embedding into SD 1.x or dual-encoder SDXL pipelines."""
    orig_str = raw_path if isinstance(raw_path, str) else raw_path.as_posix()
    orig_str = orig_str.strip()
    if not orig_str or orig_str == ".":
        return

    token = explicit_token if explicit_token else _infer_embedding_token(orig_str)
    resolved_path = _resolve_hub_file_subpath(orig_str)
    is_xl = _is_sdxl_pipeline(pipe)

    if is_xl and os.path.isfile(resolved_path) and os.path.getsize(resolved_path) > 0:
        state_dict = _read_embedding_state_dict(resolved_path)
        if isinstance(state_dict, dict) and "clip_l" in state_dict and "clip_g" in state_dict:
            tok = token or "textual_inversion"
            pipe.load_textual_inversion(
                state_dict["clip_l"],
                token=tok,
                text_encoder=pipe.text_encoder,
                tokenizer=pipe.tokenizer,
            )
            pipe.load_textual_inversion(
                state_dict["clip_g"],
                token=tok,
                text_encoder=pipe.text_encoder_2,
                tokenizer=pipe.tokenizer_2,
            )
            return

    token_kw = {"token": token} if token is not None else {}
    try:
        pipe.load_textual_inversion(resolved_path, **token_kw)
    except Exception:
        if not (os.path.isfile(resolved_path) and not resolved_path.lower().endswith(".safetensors")):
            raise
        state_dict = torch.load(resolved_path, map_location="cpu", weights_only=False)
        if is_xl and isinstance(state_dict, dict) and "clip_l" in state_dict and "clip_g" in state_dict:
            tok = token or "textual_inversion"
            pipe.load_textual_inversion(
                state_dict["clip_l"],
                token=tok,
                text_encoder=pipe.text_encoder,
                tokenizer=pipe.tokenizer,
            )
            pipe.load_textual_inversion(
                state_dict["clip_g"],
                token=tok,
                text_encoder=pipe.text_encoder_2,
                tokenizer=pipe.tokenizer_2,
            )
        else:
            pipe.load_textual_inversion(state_dict, **token_kw)


def _load_textual_inversions(
    pipe: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
    embedding_path: Optional[
        Union[PathLike, str, Sequence[Union[PathLike, str]], Dict[str, Union[PathLike, str]]]
    ],
    embedding_token: Optional[Union[str, Sequence[str]]] = None,
) -> None:
    """Load one or more textual inversion embeddings into ``pipe``."""
    if embedding_path is None:
        return

    if isinstance(embedding_path, dict):
        for tok, path in embedding_path.items():
            _load_single_textual_inversion(pipe, path, explicit_token=tok)
    elif isinstance(embedding_path, (list, tuple)):
        items = [p for p in embedding_path if p is not None and str(p).strip()]
        if not items:
            return
        if isinstance(embedding_token, (list, tuple)):
            if len(embedding_token) != len(items):
                raise ValueError(
                    f"text_inversion_token length ({len(embedding_token)}) must match "
                    f"text_inversion_embedding_path length ({len(items)})."
                )
            tokens: Sequence[Optional[str]] = list(embedding_token)
        elif isinstance(embedding_token, str):
            if len(items) != 1:
                raise ValueError(
                    "Provide a list of tokens when loading multiple textual inversion embeddings."
                )
            tokens = [embedding_token]
        else:
            tokens = [None] * len(items)
        for item, tok in zip(items, tokens):
            _load_single_textual_inversion(pipe, item, explicit_token=tok)
    else:
        if isinstance(embedding_token, (list, tuple)):
            if len(embedding_token) != 1:
                raise ValueError("Single textual inversion embedding expects a single token string.")
            tok = embedding_token[0]
        else:
            tok = embedding_token
        _load_single_textual_inversion(pipe, embedding_path, explicit_token=tok)


def get_stable_diffusion_pipeline(
        base_model_id: Union[Literal["runwayml/stable-diffusion-v1-5", "stable-diffusion-v1-5/stable-diffusion-v1-5", "stabilityai/stable-diffusion-xl-base-1.0"], str],
        lora_weights_path: Optional[Union[PathLike, str, Sequence[Union[PathLike, str]]]],
        vae_input_path: Optional[Union[PathLike, str]],
        cuda: bool = True,     # quite impractical without CUDA
        text_encoder_id: Optional[str] = None,
        tokenizer_id: Optional[str] = None,
        text_inversion_embedding_path: Optional[
            Union[PathLike, str, Sequence[Union[PathLike, str]], Dict[str, Union[PathLike, str]]]
        ] = None,
        scheduler_name: str = "Euler",
        variant: Optional[str] = None,
        is_sdxl: Optional[bool] = None,
        text_inversion_token: Optional[Union[str, Sequence[str]]] = None,
        lora_scale: Optional[Union[float, Sequence[float]]] = None,
        device: Optional[Union[Literal["auto", "cuda", "mps", "tpu", "cpu"], torch.device]] = None,
        face_adapter: Optional[Union[str, PathLike, FaceAdapterSpec]] = None,
        face_scale: float = 0.6,
        face_lora_scale: float = 1.0,
        face_image_encoder_path: Optional[Union[PathLike, str]] = None,
        low_memory: bool = False,
) -> Union[StableDiffusionPipeline, StableDiffusionXLPipeline]:
    """Load a Stable Diffusion (1.x) or SDXL pipeline and apply optional add-ons.

    SDXL vs. SD 1.x is detected automatically from checkpoint metadata/configs or model
    naming (unless ``is_sdxl`` is explicitly set). Single ``.safetensors``/``.ckpt``
    files and URLs are loaded with ``from_single_file``; Diffusers directories and Hub
    repositories are loaded with ``from_pretrained`` (with automatic ``variant="fp16"``
    and single-file Hub repository fallbacks). The safety checker is disabled for SD 1.x.

    Args:
        base_model_id: Hugging Face model ID, ``org/repo/file.safetensors`` subpath,
            direct checkpoint URL, local diffusers directory, or local single-file
            checkpoint. Deprecated IDs in :data:`MODEL_ID_ALIASES` are resolved
            automatically.
        lora_weights_path: Path, directory, Hub repo ID, or list of LoRA specs to load.
            ``None`` or an empty string skips LoRA loading.
        vae_input_path: Path to a single-file VAE, or a diffusers VAE directory/repo ID.
            ``None`` or an empty string keeps the built-in VAE.
        cuda: Use CUDA with float16 if available; otherwise CPU with float32 (when
            ``device`` is ``None``).
        text_encoder_id: Optional custom text encoder ID. Must be given together
            with ``tokenizer_id``.
        tokenizer_id: Optional custom tokenizer ID. Must be given together with
            ``text_encoder_id``.
        text_inversion_embedding_path: Optional textual inversion path, list of paths,
            or ``{token: path}`` mapping. By default each file is registered under its
            filename stem (e.g. ``ng_deepnegative_v1_75t.pt`` ->
            ``ng_deepnegative_v1_75t``, ``EasyNegative.safetensors`` -> ``EasyNegative``).
            Dual-encoder SDXL embeddings (``clip_l`` + ``clip_g``) are supported.
        scheduler_name: A scheduler name from :data:`tinysd.schedulers.SCHEDULERS`.
        variant: Optional weight variant (e.g. ``"fp16"``) passed to ``from_pretrained``.
            When ``None``, missing un-suffixed weights automatically fall back to ``"fp16"``.
        is_sdxl: Optional explicit override for SDXL (``True``) vs. SD 1.x (``False``).
        text_inversion_token: Optional custom trigger token(s) overriding filename stems.
        lora_scale: Optional weight scale (float or per-LoRA list of floats) for LoRAs.
        device: Explicit execution device override: ``"auto"`` (prefers CUDA, then Apple
            Silicon ``"mps"``, then Google Cloud TPU via ``torch_tpu``, then ``"cpu"``),
            ``"cuda"``, ``"mps"``, ``"tpu"`` (uses ``torch.bfloat16``), ``"cpu"``, or a
            :class:`torch.device`. When ``None``, legacy ``cuda`` flag behavior is used.
        face_adapter: Optional face-conditioning IP-Adapter preset (``"plus-face"``,
            ``"faceid"``, ``"faceid-portrait"``, ``"faceid-plusv2"``), local file path,
            Hub file subpath, or :class:`tinysd.face.FaceAdapterSpec`.
        face_scale: Default IP-Adapter conditioning strength for face likeness (``0.0``–``1.0+``).
        face_lora_scale: Weight scale for any companion FaceID LoRA adapter.
        face_image_encoder_path: Optional custom CLIP vision encoder path/repo override
            for CLIP/FaceID-Plus adapters.
        low_memory: Optimize CPU RAM and GPU VRAM for constrained environments such as
            Google Colab T4/L4 (prefers ``variant="fp16"`` and ``low_cpu_mem_usage=True``,
            enables VAE slicing/tiling, runs InsightFace on CPU with immediate eviction,
            and offloads text/image encoders to CPU except during their brief encoding pass).

    Returns:
        The configured :class:`diffusers.StableDiffusionPipeline` or
        :class:`diffusers.StableDiffusionXLPipeline`.

    Raises:
        ValueError: If ``scheduler_name``, ``device``, or ``face_adapter`` is unknown,
            or if ``lora_scale`` / ``text_inversion_token`` lengths mismatch.
        RuntimeError: If ``device="tpu"`` is requested without ``torch_tpu`` installed.

    Warns:
        UserWarning: If only one of ``text_encoder_id`` / ``tokenizer_id`` is given;
            both are then ignored.
    """
    resolved_model_id = str(base_model_id).strip()
    if resolved_model_id in MODEL_ID_ALIASES and not os.path.exists(resolved_model_id):
        resolved_model_id = MODEL_ID_ALIASES[resolved_model_id]
    resolved_model_id = _resolve_hub_file_subpath(resolved_model_id)

    target_device, dtype = _resolve_device_and_dtype(cuda=cuda, device=device)

    xl_flag = is_sdxl if is_sdxl is not None else _detect_is_sdxl(resolved_model_id)
    loaded_xl = xl_flag
    pipeline_cls = StableDiffusionXLPipeline if xl_flag else StableDiffusionPipeline

    extra_kwargs = {}
    if not xl_flag:
        extra_kwargs["safety_checker"] = None  # Disable for freedom
    if low_memory:
        extra_kwargs["low_cpu_mem_usage"] = True

    if text_encoder_id is not None and tokenizer_id is not None:
        enc_extra = {"low_cpu_mem_usage": True} if low_memory else {}
        text_encoder = AutoModel.from_pretrained(text_encoder_id, torch_dtype=dtype, **enc_extra)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
        extra_kwargs["text_encoder"] = text_encoder
        extra_kwargs["tokenizer"] = tokenizer
    elif (text_encoder_id is not None) ^ (tokenizer_id is not None):
        warnings.warn("You must give `text_encoder_id` and `tokenizer_id` a value or both None! Now it is assumed both are None!")

    if _is_single_file_checkpoint(resolved_model_id):
        pipe = pipeline_cls.from_single_file(
            resolved_model_id,
            torch_dtype=dtype,
            **extra_kwargs,
        )
    else:
        try:
            pipe = _from_pretrained_with_variant_fallback(
                pipeline_cls,
                resolved_model_id,
                dtype,
                variant,
                extra_kwargs,
                prefer_fp16_variant=low_memory,
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            if is_sdxl is None and pipeline_cls is StableDiffusionPipeline and _is_sdxl_mismatch_error(exc):
                loaded_xl = True
                xl_kwargs = {k: v for k, v in extra_kwargs.items() if k != "safety_checker"}
                pipe = _from_pretrained_with_variant_fallback(
                    StableDiffusionXLPipeline,
                    resolved_model_id,
                    dtype,
                    variant,
                    xl_kwargs,
                    prefer_fp16_variant=low_memory,
                )
            elif (
                isinstance(exc, OSError)
                and "model_index.json" in str(exc).lower()
                and not os.path.exists(resolved_model_id)
            ):
                repo_files = list_repo_files(resolved_model_id)
                ckpt_file = _select_hub_checkpoint_file(
                    repo_files, prefer_fp16=(dtype in (torch.float16, torch.bfloat16))
                )
                if ckpt_file is None:
                    raise exc
                ckpt_path = hf_hub_download(repo_id=resolved_model_id, filename=ckpt_file)
                loaded_xl = is_sdxl if is_sdxl is not None else _detect_is_sdxl(ckpt_path)
                single_cls = StableDiffusionXLPipeline if loaded_xl else StableDiffusionPipeline
                single_kwargs = (
                    {k: v for k, v in extra_kwargs.items() if k != "safety_checker"}
                    if loaded_xl
                    else extra_kwargs
                )
                pipe = single_cls.from_single_file(ckpt_path, torch_dtype=dtype, **single_kwargs)
            else:
                raise

    target_dev_type = _device_type(target_device)
    if target_dev_type != "cpu":
        pipe = pipe.to(target_device)
    if low_memory:
        _empty_device_cache(target_device)

    set_scheduler(pipe, scheduler_name)

    custom_vae_loaded = _load_vae(
        pipe,
        vae_input_path,
        dtype,
        target_device,
        variant=variant,
        low_memory=low_memory,
    )
    if (
        not custom_vae_loaded
        and target_dev_type != "cpu"
        and loaded_xl
        and dtype == torch.float16
        and hasattr(getattr(pipe, "vae", None), "register_to_config")
    ):
        pipe.vae.register_to_config(force_upcast=True)

    if low_memory:
        if callable(getattr(pipe, "enable_vae_slicing", None)):
            pipe.enable_vae_slicing()
        if callable(getattr(pipe, "enable_vae_tiling", None)):
            pipe.enable_vae_tiling()

    faceid_adapters = _load_face_adapter(
        pipe,
        face_adapter,
        is_sdxl=loaded_xl,
        dtype=dtype,
        target_device=target_device,
        face_scale=face_scale,
        face_lora_scale=face_lora_scale,
        face_image_encoder_path=face_image_encoder_path,
        low_memory=low_memory,
    )
    _load_loras(pipe, lora_weights_path, lora_scale=lora_scale, preloaded_adapters=faceid_adapters)
    _load_textual_inversions(
        pipe,
        text_inversion_embedding_path,
        embedding_token=text_inversion_token,
    )

    if low_memory and target_dev_type != "cpu":
        _offload_modules_to_cpu(pipe, ("text_encoder", "text_encoder_2", "image_encoder"))
        _empty_device_cache(target_device)
    elif target_dev_type == "tpu":
        _tpu_synchronize()

    pipe._tinysd_device = str(target_device)
    pipe._tinysd_low_memory = bool(low_memory)
    _ensure_text_model_attr(getattr(pipe, "text_encoder", None))
    _ensure_text_model_attr(getattr(pipe, "text_encoder_2", None))
    return pipe
