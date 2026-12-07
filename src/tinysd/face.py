"""Face-reference adapter specs and multi-photo face conditioning helpers."""

from dataclasses import dataclass
import gc
import os
from os import PathLike
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union
import warnings

import PIL.Image
import PIL.ImageOps
import torch
import torch.nn.functional as F

from .utils import _empty_device_cache, _temporary_modules_on_device

#: Supported face IP-Adapter conditioning modes.
FaceAdapterMode = Literal["clip", "faceid", "faceid_plus"]
#: Multi-photo FaceID embedding aggregation strategy (``"mean"`` or ``"stack"``).
FaceCombineStrategy = Literal["mean", "stack"]
#: Accepted single reference image input (file path or PIL image).
SingleFaceImageInput = Union[str, PathLike, PIL.Image.Image]
#: Accepted face conditioning input (single image, sequence of images, or pre-computed conditioning).
FaceImagesInput = Union[SingleFaceImageInput, Sequence[SingleFaceImageInput], "PreparedFaceConditioning"]


@dataclass(frozen=True)
class FaceAdapterSpec:
    """Configuration describing how to load and condition an IP-Adapter face model.

    Attributes:
        name: Canonical preset name or custom filename.
        repo_id: Hugging Face repo ID or local directory/file path.
        subfolder: Subfolder inside ``repo_id`` containing ``weight_name``.
        weight_name: Adapter checkpoint filename (``.safetensors`` or ``.bin``).
        mode: Conditioning mode: ``"clip"`` (standard/plus-face image encoder),
            ``"faceid"`` (512-D InsightFace ArcFace ID embeddings), or
            ``"faceid_plus"`` (512-D ID embeddings + CLIP ViT-H face features).
        image_encoder_repo: Optional Hugging Face repo ID for the CLIP vision encoder.
        image_encoder_subfolder: Optional subfolder for the CLIP vision encoder.
        lora_repo_id: Optional companion LoRA repo ID (used by FaceID adapters when
            LoRA weights are not already bundled inside the adapter checkpoint).
        lora_weight_name: Optional companion LoRA weight filename.
        shortcut: Whether to enable the FaceID-PlusV2 shortcut projection path.
        default_combine: Default multi-photo pooling strategy (``"mean"`` or ``"stack"``).
    """

    name: str
    repo_id: str
    subfolder: str
    weight_name: str
    mode: FaceAdapterMode
    image_encoder_repo: Optional[str] = None
    image_encoder_subfolder: Optional[str] = None
    lora_repo_id: Optional[str] = None
    lora_weight_name: Optional[str] = None
    shortcut: bool = False
    default_combine: FaceCombineStrategy = "mean"


@dataclass
class PreparedFaceConditioning:
    """Pre-extracted face conditioning from one or more reference photographs.

    Can be passed directly as ``face_images`` to :func:`tinysd.generation.generate_image`
    or :meth:`tinysd.generator.SDImageGenerator.generate_images` to avoid repeating
    face detection and embedding extraction across multiple generations.

    Attributes:
        mode: Adapter conditioning mode (``"clip"``, ``"faceid"``, or ``"faceid_plus"``).
        source_names: Display names or filenames of the input photographs.
        cropped_faces: Cropped/aligned RGB PIL face images (used by ``"clip"`` and ``"faceid_plus"``).
        id_embeds: Combined InsightFace embedding tensor of shape ``(1, M, 512)`` on CPU
            (used by ``"faceid"`` and ``"faceid_plus"``), where ``M`` is ``1`` for
            ``"mean"`` pooling or ``N`` for ``"stack"``.
        combine: Multi-photo aggregation strategy used to build ``id_embeds``.
    """

    mode: FaceAdapterMode
    source_names: List[str]
    cropped_faces: Optional[List[PIL.Image.Image]] = None
    id_embeds: Optional[torch.Tensor] = None
    combine: FaceCombineStrategy = "mean"
    _cached_clip_pos: Optional[torch.Tensor] = None
    _cached_clip_neg: Optional[torch.Tensor] = None


#: Supported named presets mapped by ``(preset_name, is_sdxl)``.
FACE_ADAPTER_PRESETS: Dict[Tuple[str, bool], FaceAdapterSpec] = {
    # CLIP ViT-H Plus-Face adapters (Apache-2.0, no InsightFace dependency required)
    ("plus-face", False): FaceAdapterSpec(
        name="plus-face",
        repo_id="h94/IP-Adapter",
        subfolder="models",
        weight_name="ip-adapter-plus-face_sd15.safetensors",
        mode="clip",
        image_encoder_repo="h94/IP-Adapter",
        image_encoder_subfolder="models/image_encoder",
    ),
    ("plus-face", True): FaceAdapterSpec(
        name="plus-face",
        repo_id="h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
        mode="clip",
        image_encoder_repo="h94/IP-Adapter",
        image_encoder_subfolder="models/image_encoder",
    ),
    # General CLIP IP-Adapter Plus (useful fallback)
    ("ip-adapter-plus", False): FaceAdapterSpec(
        name="ip-adapter-plus",
        repo_id="h94/IP-Adapter",
        subfolder="models",
        weight_name="ip-adapter-plus_sd15.safetensors",
        mode="clip",
        image_encoder_repo="h94/IP-Adapter",
        image_encoder_subfolder="models/image_encoder",
    ),
    ("ip-adapter-plus", True): FaceAdapterSpec(
        name="ip-adapter-plus",
        repo_id="h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
        mode="clip",
        image_encoder_repo="h94/IP-Adapter",
        image_encoder_subfolder="models/image_encoder",
    ),
    # InsightFace 512-D ArcFace ID adapters
    ("faceid", False): FaceAdapterSpec(
        name="faceid",
        repo_id="h94/IP-Adapter-FaceID",
        subfolder="",
        weight_name="ip-adapter-faceid_sd15.bin",
        mode="faceid",
        lora_repo_id="h94/IP-Adapter-FaceID",
        lora_weight_name="ip-adapter-faceid_sd15_lora.safetensors",
        default_combine="mean",
    ),
    ("faceid", True): FaceAdapterSpec(
        name="faceid",
        repo_id="h94/IP-Adapter-FaceID",
        subfolder="",
        weight_name="ip-adapter-faceid_sdxl.bin",
        mode="faceid",
        lora_repo_id="h94/IP-Adapter-FaceID",
        lora_weight_name="ip-adapter-faceid_sdxl_lora.safetensors",
        default_combine="mean",
    ),
    # Multi-photo portrait FaceID adapters (designed specifically for 1..N reference photos)
    ("faceid-portrait", False): FaceAdapterSpec(
        name="faceid-portrait",
        repo_id="h94/IP-Adapter-FaceID",
        subfolder="",
        weight_name="ip-adapter-faceid-portrait-v11_sd15.bin",
        mode="faceid",
        default_combine="stack",
    ),
    ("faceid-portrait", True): FaceAdapterSpec(
        name="faceid-portrait",
        repo_id="h94/IP-Adapter-FaceID",
        subfolder="",
        weight_name="ip-adapter-faceid-portrait_sdxl.bin",
        mode="faceid",
        default_combine="stack",
    ),
    # FaceID-PlusV2 (512-D InsightFace ID + ViT-H CLIP aligned-face resampler with shortcut)
    ("faceid-plusv2", False): FaceAdapterSpec(
        name="faceid-plusv2",
        repo_id="h94/IP-Adapter-FaceID",
        subfolder="",
        weight_name="ip-adapter-faceid-plusv2_sd15.bin",
        mode="faceid_plus",
        image_encoder_repo="h94/IP-Adapter",
        image_encoder_subfolder="models/image_encoder",
        lora_repo_id="h94/IP-Adapter-FaceID",
        lora_weight_name="ip-adapter-faceid-plusv2_sd15_lora.safetensors",
        shortcut=True,
        default_combine="mean",
    ),
    ("faceid-plusv2", True): FaceAdapterSpec(
        name="faceid-plusv2",
        repo_id="h94/IP-Adapter-FaceID",
        subfolder="",
        weight_name="ip-adapter-faceid-plusv2_sdxl.bin",
        mode="faceid_plus",
        image_encoder_repo="h94/IP-Adapter",
        image_encoder_subfolder="models/image_encoder",
        lora_repo_id="h94/IP-Adapter-FaceID",
        lora_weight_name="ip-adapter-faceid-plusv2_sdxl_lora.safetensors",
        shortcut=True,
        default_combine="mean",
    ),
}

_PRESET_ALIASES = {
    "ip-adapter-plus-face": "plus-face",
    "plus_face": "plus-face",
    "ip-adapter-faceid": "faceid",
    "ip-adapter-faceid-portrait": "faceid-portrait",
    "faceid_portrait": "faceid-portrait",
    "ip-adapter-faceid-plusv2": "faceid-plusv2",
    "faceid_plusv2": "faceid-plusv2",
}

_FACE_ANALYZER_CACHE: Dict[str, object] = {}


def _infer_custom_adapter_mode(weight_name: str) -> Tuple[FaceAdapterMode, bool, FaceCombineStrategy]:
    """Infer ``(mode, shortcut, default_combine)`` from a custom adapter filename."""
    low = weight_name.lower()
    if "faceid" in low and "plus" in low:
        return ("faceid_plus", "plusv2" in low, "mean")
    if "faceid" in low:
        combine: FaceCombineStrategy = "stack" if "portrait" in low else "mean"
        return ("faceid", False, combine)
    return ("clip", False, "mean")


def resolve_face_adapter_spec(
    face_adapter: Union[str, PathLike, FaceAdapterSpec],
    is_sdxl: bool,
    image_encoder_path: Optional[Union[str, PathLike]] = None,
) -> FaceAdapterSpec:
    """Resolve a preset name, local file path, or Hub file spec to a :class:`FaceAdapterSpec`.

    Args:
        face_adapter: Preset name (``"plus-face"``, ``"faceid"``, ``"faceid-portrait"``,
            ``"faceid-plusv2"``), local checkpoint file path, ``org/repo/file.ext`` Hub
            subpath, or an existing :class:`FaceAdapterSpec`.
        is_sdxl: Whether the target pipeline is SDXL.
        image_encoder_path: Optional override for the CLIP vision encoder repo or local directory.

    Returns:
        A resolved :class:`FaceAdapterSpec`.

    Raises:
        ValueError: If ``face_adapter`` is empty or specifies an unknown preset name.
    """
    if isinstance(face_adapter, FaceAdapterSpec):
        return face_adapter

    raw = face_adapter if isinstance(face_adapter, str) else face_adapter.as_posix()
    spec_str = raw.strip()
    if not spec_str or spec_str == ".":
        raise ValueError("face_adapter must be a non-empty preset name or weight path.")

    key = _PRESET_ALIASES.get(spec_str.lower(), spec_str.lower())
    if (key, is_sdxl) in FACE_ADAPTER_PRESETS:
        preset = FACE_ADAPTER_PRESETS[(key, is_sdxl)]
        if image_encoder_path is not None:
            enc_str = image_encoder_path if isinstance(image_encoder_path, str) else image_encoder_path.as_posix()
            return FaceAdapterSpec(
                name=preset.name,
                repo_id=preset.repo_id,
                subfolder=preset.subfolder,
                weight_name=preset.weight_name,
                mode=preset.mode,
                image_encoder_repo=enc_str,
                image_encoder_subfolder=None,
                lora_repo_id=preset.lora_repo_id,
                lora_weight_name=preset.lora_weight_name,
                shortcut=preset.shortcut,
                default_combine=preset.default_combine,
            )
        return preset

    if os.path.isfile(spec_str):
        directory = os.path.dirname(os.path.abspath(spec_str)) or "."
        weight_name = os.path.basename(spec_str)
        mode, shortcut, combine = _infer_custom_adapter_mode(weight_name)
        enc_repo = (
            (image_encoder_path if isinstance(image_encoder_path, str) else image_encoder_path.as_posix())
            if image_encoder_path is not None
            else ("h94/IP-Adapter" if mode in ("clip", "faceid_plus") else None)
        )
        enc_sub = None if image_encoder_path is not None else ("models/image_encoder" if enc_repo else None)
        return FaceAdapterSpec(
            name=weight_name,
            repo_id=directory,
            subfolder="",
            weight_name=weight_name,
            mode=mode,
            image_encoder_repo=enc_repo,
            image_encoder_subfolder=enc_sub,
            shortcut=shortcut,
            default_combine=combine,
        )

    parts = [p for p in spec_str.split("?", 1)[0].split("/") if p]
    if len(parts) >= 3 and parts[-1].lower().endswith((".safetensors", ".bin", ".pt", ".ckpt")):
        repo_id = f"{parts[0]}/{parts[1]}"
        sub_parts = parts[2:-1]
        subfolder = "/".join(sub_parts)
        weight_name = parts[-1]
        mode, shortcut, combine = _infer_custom_adapter_mode(weight_name)
        enc_repo = (
            (image_encoder_path if isinstance(image_encoder_path, str) else image_encoder_path.as_posix())
            if image_encoder_path is not None
            else ("h94/IP-Adapter" if mode in ("clip", "faceid_plus") else None)
        )
        enc_sub = None if image_encoder_path is not None else ("models/image_encoder" if enc_repo else None)
        return FaceAdapterSpec(
            name=weight_name,
            repo_id=repo_id,
            subfolder=subfolder,
            weight_name=weight_name,
            mode=mode,
            image_encoder_repo=enc_repo,
            image_encoder_subfolder=enc_sub,
            shortcut=shortcut,
            default_combine=combine,
        )

    valid_presets = sorted({name for name, _ in FACE_ADAPTER_PRESETS})
    raise ValueError(
        f"Unknown face_adapter {spec_str!r}. Choose one of {valid_presets}, "
        "a local weight file path, or an 'org/repo/path/weight.safetensors' Hub path."
    )


def _downscale_max_side(image: PIL.Image.Image, max_side: int) -> PIL.Image.Image:
    """Downscale ``image`` preserving aspect ratio if ``max(width, height) > max_side``."""
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = float(max_side) / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.resize(new_size, PIL.Image.Resampling.LANCZOS)


def _normalize_face_image_list(
    face_images: Union[SingleFaceImageInput, Sequence[SingleFaceImageInput]],
    max_side: int = 2048,
) -> Tuple[List[PIL.Image.Image], List[str]]:
    """Load one or more image paths or PIL images into upright RGB PIL images."""
    if isinstance(face_images, (str, PathLike, PIL.Image.Image)):
        raw_items: Sequence[SingleFaceImageInput] = [face_images]
    elif isinstance(face_images, Sequence):
        raw_items = list(face_images)
    else:
        raise TypeError(
            "face_images must be a file path, PIL.Image.Image, sequence of paths/images, "
            "or PreparedFaceConditioning."
        )

    pil_images: List[PIL.Image.Image] = []
    names: List[str] = []
    for idx, item in enumerate(raw_items):
        if item is None:
            continue
        if isinstance(item, PIL.Image.Image):
            img = _downscale_max_side(PIL.ImageOps.exif_transpose(item).convert("RGB"), max_side)
            pil_images.append(img)
            names.append(f"pil_image_{idx}")
        elif isinstance(item, (str, PathLike)):
            path_str = item if isinstance(item, str) else item.as_posix()
            path_str = path_str.strip()
            if not path_str:
                continue
            with PIL.Image.open(path_str) as opened:
                img = _downscale_max_side(PIL.ImageOps.exif_transpose(opened).convert("RGB"), max_side)
            pil_images.append(img)
            names.append(os.path.basename(path_str))
        else:
            raise TypeError(f"Unsupported face image entry at index {idx}: {type(item)!r}")

    if not pil_images:
        raise ValueError("At least one valid reference face image must be provided.")

    return pil_images, names


def clear_face_analyzer_cache() -> None:
    """Release any cached InsightFace ``FaceAnalysis`` models from memory.

    Clears the internal ONNX analyzer cache and triggers Python garbage
    collection. Useful for reclaiming CPU/GPU memory after extracting face
    embeddings.
    """
    _FACE_ANALYZER_CACHE.clear()
    gc.collect()


def _get_insightface_analyzer(
    model_name: str = "buffalo_l",
    det_size: Tuple[int, int] = (640, 640),
    cpu_only: bool = False,
):
    """Lazily initialize and cache an InsightFace ``FaceAnalysis`` instance."""
    provider_tag = "cpu" if cpu_only else "auto"
    cache_key = f"{model_name}:{det_size[0]}x{det_size[1]}:{provider_tag}"
    if cache_key in _FACE_ANALYZER_CACHE:
        return _FACE_ANALYZER_CACHE[cache_key]

    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        raise ImportError(
            "FaceID adapters require 'insightface', 'onnxruntime', and 'opencv-python'. "
            "Install them via `pip install insightface onnxruntime opencv-python` "
            "(or `pip install -e '.[face]'`), or use `face_adapter='plus-face'` instead."
        ) from exc

    if cpu_only:
        providers = ["CPUExecutionProvider"]
    else:
        providers = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
        try:
            import onnxruntime as ort

            available = set(ort.get_available_providers())
            providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        except Exception:
            providers = ["CPUExecutionProvider"]

    ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
    app = FaceAnalysis(name=model_name, providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    _FACE_ANALYZER_CACHE[cache_key] = app
    return app


def _expand_square_crop(
    image: PIL.Image.Image,
    box: Tuple[float, float, float, float],
    padding_ratio: float = 0.45,
) -> PIL.Image.Image:
    """Crop a padded square region centered on ``box = (x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = box
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * padding_ratio)
    half = 0.5 * side

    w, h = image.size
    side_clamped = min(side, float(min(w, h)))
    half = 0.5 * side_clamped
    left = max(0.0, min(cx - half, w - side_clamped))
    top = max(0.0, min(cy - half, h - side_clamped))
    right = left + side_clamped
    bottom = top + side_clamped
    return image.crop((int(round(left)), int(round(top)), int(round(right)), int(round(bottom))))


def _try_crop_face_pil(image: PIL.Image.Image) -> PIL.Image.Image:
    """Best-effort face crop for CLIP ``plus-face`` adapters when optional detectors exist.

    Uses an already-loaded InsightFace analyzer if present, otherwise tries OpenCV's
    built-in Haar cascade, and cleanly falls back to a center-biased square crop (or the
    original image) when neither optional dependency is installed.
    """
    if _FACE_ANALYZER_CACHE:
        try:
            import numpy as np

            app = next(iter(_FACE_ANALYZER_CACHE.values()))
            bgr = np.asarray(image)[:, :, ::-1].copy()
            faces = app.get(bgr)
            if faces:
                largest = max(
                    faces,
                    key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
                )
                return _expand_square_crop(image, tuple(float(v) for v in largest.bbox))
        except Exception:
            pass

    try:
        import cv2
        import numpy as np

        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.isfile(cascade_path):
            detector = cv2.CascadeClassifier(cascade_path)
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            rects = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
            if len(rects) > 0:
                x, y, bw, bh = max(rects, key=lambda r: int(r[2]) * int(r[3]))
                return _expand_square_crop(image, (float(x), float(y), float(x + bw), float(y + bh)))
    except Exception:
        pass

    return image


def _extract_insightface_features(
    images: Sequence[PIL.Image.Image],
    names: Sequence[str],
    need_aligned_crops: bool = False,
    low_memory: bool = False,
) -> Tuple[List[torch.Tensor], List[PIL.Image.Image]]:
    """Extract 512-D ArcFace embeddings (and optional 224x224 aligned crops) from 1..N photos."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("numpy is required for FaceID embedding extraction.") from exc

    app = _get_insightface_analyzer(cpu_only=low_memory)
    norm_crop_fn = None
    if need_aligned_crops:
        from insightface.utils import face_align

        norm_crop_fn = face_align.norm_crop

    embeddings: List[torch.Tensor] = []
    aligned_crops: List[PIL.Image.Image] = []
    missing: List[str] = []

    try:
        for img, label in zip(images, names):
            rgb = np.asarray(img)
            bgr = rgb[:, :, ::-1].copy()
            faces = app.get(bgr)
            if not faces:
                # Retry with border padding for tightly cropped close-up portraits.
                h, w = bgr.shape[:2]
                pad_y, pad_x = max(32, h // 4), max(32, w // 4)
                padded = np.pad(bgr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
                faces = app.get(padded)
                bgr_for_crop = padded
            else:
                bgr_for_crop = bgr

            if not faces:
                missing.append(label)
                continue

            best_face = max(
                faces,
                key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
            )
            emb = torch.as_tensor(best_face.normed_embedding, dtype=torch.float32).flatten()
            emb = F.normalize(emb, p=2, dim=0)
            embeddings.append(emb)

            if need_aligned_crops:
                if norm_crop_fn is not None and getattr(best_face, "kps", None) is not None:
                    aligned_bgr = norm_crop_fn(bgr_for_crop, landmark=best_face.kps, image_size=224)
                    aligned_rgb = aligned_bgr[:, :, ::-1]
                    aligned_crops.append(PIL.Image.fromarray(aligned_rgb))
                else:
                    aligned_crops.append(img.resize((224, 224), PIL.Image.Resampling.BICUBIC))
    finally:
        if low_memory:
            del app
            clear_face_analyzer_cache()

    if not embeddings:
        raise ValueError(
            f"No face detected in any provided reference image ({', '.join(names)}). "
            "Provide clear, unobstructed face photo(s) or use `face_adapter='plus-face'`."
        )

    if missing:
        warnings.warn(
            f"No face detected in {len(missing)} reference image(s) ({', '.join(missing)}); "
            f"continuing with {len(embeddings)} valid face image(s)."
        )

    return embeddings, aligned_crops


def prepare_face_conditioning(
    face_images: FaceImagesInput,
    mode: FaceAdapterMode = "clip",
    combine: Optional[FaceCombineStrategy] = None,
    crop_face: bool = True,
    low_memory: bool = False,
) -> PreparedFaceConditioning:
    """Prepare reusable face conditioning from 1 or multiple reference photos of a person.

    When multiple photos of the same person are provided:

    - For ``mode="clip"`` (``plus-face``), all cropped face images are kept so Diffusers'
      IP-Adapter cross-attention pools features across every reference angle/lighting.
    - For ``mode="faceid"`` / ``"faceid_plus"``, ``combine="mean"`` averages the 512-D
      ArcFace embeddings across all photos and L2-normalizes the centroid into a stable
      identity vector, whereas ``combine="stack"`` preserves all ``N`` embeddings as
      multi-image tokens (ideal for ``faceid-portrait``).

    Args:
        face_images: Single path/PIL image, sequence of paths/PIL images, or an already
            constructed :class:`PreparedFaceConditioning`.
        mode: Target adapter mode (``"clip"``, ``"faceid"``, or ``"faceid_plus"``).
        combine: Multi-photo embedding strategy (``"mean"`` or ``"stack"``). Defaults to
            ``"mean"``.
        crop_face: For ``mode="clip"``, crop around detected faces when a detector is
            available so reference clothing/backgrounds do not leak into generation.
        low_memory: Downscale oversized inputs to 1280px, run InsightFace on CPU only,
            and free the ONNX face analyzer immediately after extraction.

    Returns:
        A :class:`PreparedFaceConditioning` ready to pass to generation calls.

    Raises:
        ValueError: If ``face_images`` is empty, ``combine`` is invalid, an existing
            :class:`PreparedFaceConditioning` has a mismatched ``mode``, or no face is
            detected in any photo in FaceID modes.
        TypeError: If ``face_images`` or any entry has an unsupported type.
        ImportError: If FaceID mode is requested without ``insightface`` installed.
    """
    if isinstance(face_images, PreparedFaceConditioning):
        if face_images.mode != mode:
            raise ValueError(
                f"PreparedFaceConditioning has mode={face_images.mode!r}, "
                f"but pipeline expects mode={mode!r}."
            )
        return face_images

    effective_combine: FaceCombineStrategy = combine if combine is not None else "mean"
    if effective_combine not in ("mean", "stack"):
        raise ValueError(f"combine must be 'mean' or 'stack', got {effective_combine!r}.")

    max_side = 1280 if low_memory else 2048
    pil_images, names = _normalize_face_image_list(face_images, max_side=max_side)

    if mode == "clip":
        crops = [_try_crop_face_pil(img) if crop_face else img for img in pil_images]
        if low_memory:
            crops = [_downscale_max_side(c, 512) for c in crops]
        return PreparedFaceConditioning(
            mode="clip",
            source_names=names,
            cropped_faces=crops,
            id_embeds=None,
            combine=effective_combine,
        )

    need_crops = mode == "faceid_plus"
    embeddings, aligned_crops = _extract_insightface_features(
        pil_images,
        names,
        need_aligned_crops=need_crops,
        low_memory=low_memory,
    )

    stacked = torch.stack(embeddings, dim=0)  # (K, 512)
    if effective_combine == "mean":
        centroid = F.normalize(stacked.mean(dim=0, keepdim=True), p=2, dim=-1)  # (1, 512)
        id_embeds = centroid.unsqueeze(0)  # (1, 1, 512)
    else:
        id_embeds = stacked.unsqueeze(0)  # (1, K, 512)

    return PreparedFaceConditioning(
        mode=mode,
        source_names=names,
        cropped_faces=aligned_crops if need_crops else None,
        id_embeds=id_embeds,
        combine=effective_combine,
    )


def _get_pipe_device_and_dtype(pipe) -> Tuple[torch.device, torch.dtype]:
    """Read execution device and dtype from a Diffusers pipeline (or mock fallback)."""
    dev = getattr(pipe, "_execution_device", None) or getattr(pipe, "device", None)
    if not isinstance(dev, torch.device):
        try:
            dev = torch.device(dev) if isinstance(dev, str) else torch.device("cpu")
        except Exception:
            dev = torch.device("cpu")

    dt = getattr(pipe, "dtype", None)
    if not isinstance(dt, torch.dtype):
        unet = getattr(pipe, "unet", None)
        unet_dt = getattr(unet, "dtype", None)
        dt = unet_dt if isinstance(unet_dt, torch.dtype) else torch.float32

    return dev, dt


def _encode_clip_faces_cached(
    pipe,
    prepared: Optional[PreparedFaceConditioning],
    faces: List[PIL.Image.Image],
    device: torch.device,
    output_hidden_state: bool,
    low_memory: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode ``faces`` with ``pipe.encode_image``, temporarily hopping ``image_encoder`` if offloaded."""
    if (
        prepared is not None
        and prepared._cached_clip_pos is not None
        and prepared._cached_clip_neg is not None
    ):
        return prepared._cached_clip_pos, prepared._cached_clip_neg

    img_enc = getattr(pipe, "image_encoder", None)
    enc_on_cpu = (
        isinstance(img_enc, torch.nn.Module)
        and (next(img_enc.parameters(), None) is not None)
        and next(img_enc.parameters()).device.type == "cpu"
        and device.type != "cpu"
    )
    with _temporary_modules_on_device(
        pipe, ("image_encoder",), device, enabled=(low_memory or enc_on_cpu)
    ):
        with torch.inference_mode():
            clip_pos, clip_neg = pipe.encode_image(faces, device, 1, output_hidden_state)
            if low_memory and isinstance(clip_pos, torch.Tensor):
                clip_pos = clip_pos.detach().cpu()
                clip_neg = clip_neg.detach().cpu()

    if prepared is not None and isinstance(clip_pos, torch.Tensor):
        prepared._cached_clip_pos = clip_pos.detach().cpu()
        prepared._cached_clip_neg = clip_neg.detach().cpu()

    return clip_pos, clip_neg


def build_pipeline_face_kwargs(
    pipe,
    prepared: Optional[PreparedFaceConditioning],
    batch_size: int,
    guidance_scale: float,
    shortcut_scale: float = 1.0,
    low_memory: bool = False,
) -> Dict[str, object]:
    """Build ``ip_adapter_image`` / ``ip_adapter_image_embeds`` kwargs for ``pipe(...)``.

    If ``prepared`` is ``None`` while ``pipe`` has an active IP-Adapter loaded, this
    builds zeroed conditioning so pure text-to-image calls on the same pipeline still
    succeed when ``ip_adapter_scale`` is set to ``0.0``.

    Args:
        pipe: A diffusers pipeline with an optional loaded face IP-Adapter.
        prepared: Pre-computed :class:`PreparedFaceConditioning`, or ``None`` for
            zeroed fallback conditioning.
        batch_size: Number of prompts in the current pipeline call.
        guidance_scale: Classifier-free guidance scale (values ``> 1.0`` include
            unconditional negative face embeddings).
        shortcut_scale: Shortcut projection scale for ``faceid-plusv2`` adapters.
        low_memory: Temporarily move offloaded CLIP image encoders onto the execution
            device and cache encoded tensors on CPU.

    Returns:
        A dictionary of keyword arguments (``ip_adapter_image`` or
        ``ip_adapter_image_embeds``) to unpack into ``pipe(...)``, or ``{}`` if no
        face adapter is active.

    Raises:
        ValueError: If ``prepared`` is missing required ``cropped_faces`` (in
            ``"clip"`` mode) or ``id_embeds`` (in ``"faceid"`` / ``"faceid_plus"`` mode).
    """
    mode: Optional[FaceAdapterMode] = (
        prepared.mode if prepared is not None else getattr(pipe, "_tinysd_face_adapter_mode", None)
    )
    if mode is None:
        return {}

    device, dtype = _get_pipe_device_and_dtype(pipe)
    do_cfg = float(guidance_scale) > 1.0

    if mode == "clip":
        if prepared is None:
            faces = [PIL.Image.new("RGB", (224, 224), color=(0, 0, 0))]
        else:
            if not prepared.cropped_faces:
                raise ValueError("PreparedFaceConditioning for 'clip' mode is missing cropped_faces.")
            faces = list(prepared.cropped_faces)

        img_enc = getattr(pipe, "image_encoder", None)
        enc_offloaded = (
            isinstance(img_enc, torch.nn.Module)
            and (next(img_enc.parameters(), None) is not None)
            and next(img_enc.parameters()).device.type == "cpu"
            and device.type != "cpu"
        )
        if (low_memory or enc_offloaded) and callable(getattr(pipe, "encode_image", None)) and img_enc is not None:
            unet = getattr(pipe, "unet", None)
            proj_container = getattr(unet, "encoder_hid_proj", None)
            proj_layers = getattr(proj_container, "image_projection_layers", None)
            output_hidden_state = True
            if isinstance(proj_layers, (list, tuple, torch.nn.ModuleList)) and len(proj_layers) > 0:
                output_hidden_state = type(proj_layers[0]).__name__ != "ImageProjection"

            clip_pos, clip_neg = _encode_clip_faces_cached(
                pipe,
                prepared,
                faces,
                device=device,
                output_hidden_state=output_hidden_state,
                low_memory=low_memory,
            )
            pos_t = clip_pos.unsqueeze(0).to(device=device, dtype=dtype)
            if do_cfg:
                neg_t = clip_neg.unsqueeze(0).to(device=device, dtype=dtype)
                return {"ip_adapter_image_embeds": [torch.cat([neg_t, pos_t], dim=0)]}
            return {"ip_adapter_image_embeds": [pos_t]}

        # Outer list = 1 IP-Adapter; inner list = 1..N reference face images pooled by Diffusers.
        return {"ip_adapter_image": [faces]}

    if prepared is None:
        pos_id = torch.zeros((1, 1, 512), device=device, dtype=dtype)
    else:
        if prepared.id_embeds is None:
            raise ValueError(f"PreparedFaceConditioning for {mode!r} mode is missing id_embeds.")
        pos_id = prepared.id_embeds.to(device=device, dtype=dtype)

    if do_cfg:
        neg_id = torch.zeros_like(pos_id)
        adapter_id_embeds = torch.cat([neg_id, pos_id], dim=0)  # (2, M, 512)
    else:
        adapter_id_embeds = pos_id  # (1, M, 512)

    if mode == "faceid_plus":
        unet = getattr(pipe, "unet", None)
        proj_container = getattr(unet, "encoder_hid_proj", None)
        proj_layers = getattr(proj_container, "image_projection_layers", None)
        if proj_layers:
            proj_layer = proj_layers[0]
            if prepared is None or not prepared.cropped_faces:
                faces_for_clip = [PIL.Image.new("RGB", (224, 224), color=(0, 0, 0))]
                combine_mode: FaceCombineStrategy = "mean"
                cache_target = None
            else:
                faces_for_clip = list(prepared.cropped_faces)
                combine_mode = prepared.combine
                cache_target = prepared

            clip_pos, clip_neg = _encode_clip_faces_cached(
                pipe,
                cache_target,
                faces_for_clip,
                device=device,
                output_hidden_state=True,
                low_memory=low_memory,
            )
            if combine_mode == "mean" and clip_pos.shape[0] > 1:
                clip_pos = clip_pos.mean(dim=0, keepdim=True)
                clip_neg = clip_neg.mean(dim=0, keepdim=True)

            # Shape per prompt: (1, M, seq_len, hidden_dim) -> repeat across batch_size -> (B, M, seq_len, hidden_dim)
            clip_pos_b = clip_pos.unsqueeze(0).repeat(batch_size, 1, 1, 1).to(device=device, dtype=dtype)
            if do_cfg:
                clip_neg_b = clip_neg.unsqueeze(0).repeat(batch_size, 1, 1, 1).to(device=device, dtype=dtype)
                proj_layer.clip_embeds = torch.cat([clip_neg_b, clip_pos_b], dim=0)
            else:
                proj_layer.clip_embeds = clip_pos_b
            proj_layer.shortcut_scale = float(shortcut_scale)

    return {"ip_adapter_image_embeds": [adapter_id_embeds]}


def format_face_source_names(
    face_images: Optional[FaceImagesInput],
) -> Optional[str]:
    """Return a comma-separated summary of reference photo names for output metadata.

    Args:
        face_images: A single image/path, sequence of images/paths,
            :class:`PreparedFaceConditioning`, or ``None``.

    Returns:
        Comma-separated basenames or synthetic labels (e.g. ``"front.jpg, side.jpg"``),
        or ``None`` if no valid entries are present.
    """
    if face_images is None:
        return None
    if isinstance(face_images, PreparedFaceConditioning):
        return ", ".join(face_images.source_names) if face_images.source_names else None
    if isinstance(face_images, (str, PathLike, PIL.Image.Image)):
        items: Sequence[SingleFaceImageInput] = [face_images]
    elif isinstance(face_images, Sequence):
        items = list(face_images)
    else:
        return None

    labels: List[str] = []
    for idx, item in enumerate(items):
        if item is None:
            continue
        if isinstance(item, Path):
            labels.append(item.name)
        elif isinstance(item, PathLike):
            labels.append(os.path.basename(item.as_posix()))
        elif isinstance(item, str) and item.strip():
            labels.append(os.path.basename(item.strip()))
        elif isinstance(item, PIL.Image.Image):
            labels.append(f"pil_image_{idx}")
    return ", ".join(labels) if labels else None
