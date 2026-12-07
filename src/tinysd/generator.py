"""High-level, stateful image generator."""

import os
from os import PathLike
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Union

import torch

from .face import (
    FaceAdapterSpec,
    FaceCombineStrategy,
    FaceImagesInput,
    PreparedFaceConditioning,
    format_face_source_names,
    prepare_face_conditioning,
)
from .generation import _infer_pipe_face_mode, generate_image
from .pipeline import get_stable_diffusion_pipeline
from .schemas import StableDiffusionOutput


def _resolve_pipe_device_name(pipe) -> Optional[str]:
    """Return the execution device string recorded on ``pipe``, if available."""
    for attr in ("_tinysd_device", "_execution_device", "device"):
        val = getattr(pipe, attr, None)
        if isinstance(val, torch.device):
            return str(val)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


class SDImageGenerator:
    """Load a pipeline once and generate images repeatedly with it.

    Example:
        >>> gen = SDImageGenerator("stabilityai/stable-diffusion-xl-base-1.0", None, None)
        >>> out = gen.generate_images("a (cat:1.2) on a mat", "blurry", seed=42, nbimages=2)
        >>> out.images[0].save("cat.png")
    """

    def __init__(
            self,
            base_model_id: Union[Literal["runwayml/stable-diffusion-v1-5", "stable-diffusion-v1-5/stable-diffusion-v1-5", "stabilityai/stable-diffusion-xl-base-1.0"], str],
            lora_weight_path: Optional[Union[PathLike, str, Sequence[Union[PathLike, str]]]] = None,
            vae_weight_path: Optional[Union[PathLike, str]] = None,
            text_encoder_id: Optional[str] = None,
            tokenizer_id: Optional[str] = None,
            cuda: bool = True,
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
    ):
        """Build the underlying pipeline.

        Args:
            base_model_id: Hugging Face model ID, Hub file subpath, URL, or local path.
            lora_weight_path: Optional LoRA weights path (file, directory, Hub repo ID,
                or list of LoRA paths/IDs).
            vae_weight_path: Optional custom VAE path (file, directory or repo ID).
            text_encoder_id: Optional custom text encoder ID (requires ``tokenizer_id``).
            tokenizer_id: Optional custom tokenizer ID (requires ``text_encoder_id``).
            cuda: Use CUDA if available (when ``device`` is ``None``).
            text_inversion_embedding_path: Optional textual inversion path, list of
                paths, or ``{token: path}`` mapping. Defaults to registering each file
                under its filename stem.
            scheduler_name: A scheduler name from :data:`tinysd.schedulers.SCHEDULERS`.
            variant: Optional weight variant (e.g. ``"fp16"``); auto-detected if ``None``.
            is_sdxl: Optional explicit SDXL override (``True`` / ``False``).
            text_inversion_token: Optional custom trigger token(s) for embeddings.
            lora_scale: Optional LoRA weight scale (float or list of floats).
            device: Optional device override (``"auto"``, ``"cuda"``, ``"mps"``,
                ``"tpu"``, ``"cpu"``, or a :class:`torch.device`).
            face_adapter: Optional face IP-Adapter preset (``"plus-face"``, ``"faceid"``,
                ``"faceid-portrait"``, ``"faceid-plusv2"``) or weight path.
            face_scale: Default IP-Adapter face conditioning strength.
            face_lora_scale: Companion FaceID LoRA scale.
            face_image_encoder_path: Optional custom CLIP vision encoder path/repo.
            low_memory: Optimize CPU RAM and GPU VRAM for constrained environments
                such as Google Colab T4/L4.

        See :func:`tinysd.pipeline.get_stable_diffusion_pipeline` for details.
        """
        self._base_model_id = base_model_id
        if isinstance(lora_weight_path, (list, tuple)):
            valid_loras = [p for p in lora_weight_path if p is not None and str(p).strip()]
            self._lora_file_name = (
                ", ".join(p.name if isinstance(p, Path) else os.path.basename(str(p)) for p in valid_loras)
                or None
            )
            normalized_lora = [p.as_posix() if isinstance(p, Path) else p for p in valid_loras] or None
        elif isinstance(lora_weight_path, Path):
            self._lora_file_name = lora_weight_path.name
            normalized_lora = lora_weight_path.as_posix()
        elif isinstance(lora_weight_path, str) and lora_weight_path.strip():
            self._lora_file_name = os.path.basename(lora_weight_path)
            normalized_lora = lora_weight_path
        else:
            self._lora_file_name = None
            normalized_lora = None

        if isinstance(vae_weight_path, str):
            if vae_weight_path.strip():
                normalized_vae: Optional[Path] = Path(vae_weight_path)
                self._vae_file_name = normalized_vae.name
            else:
                normalized_vae = None
                self._vae_file_name = None
        elif isinstance(vae_weight_path, Path):
            normalized_vae = vae_weight_path
            self._vae_file_name = vae_weight_path.name
        else:
            normalized_vae = None
            self._vae_file_name = None

        if isinstance(face_adapter, FaceAdapterSpec):
            self._face_adapter_name: Optional[str] = face_adapter.name
            normalized_face_adapter: Optional[Union[str, PathLike, FaceAdapterSpec]] = face_adapter
        elif isinstance(face_adapter, Path):
            self._face_adapter_name = face_adapter.name
            normalized_face_adapter = face_adapter.as_posix()
        elif isinstance(face_adapter, str) and face_adapter.strip():
            self._face_adapter_name = os.path.basename(face_adapter.strip()) or face_adapter.strip()
            normalized_face_adapter = face_adapter.strip()
        else:
            self._face_adapter_name = None
            normalized_face_adapter = None

        self._default_face_scale = float(face_scale)
        self._low_memory = bool(low_memory)

        extra_pipe_kwargs = {}
        if device is not None:
            extra_pipe_kwargs["device"] = device
        if normalized_face_adapter is not None:
            extra_pipe_kwargs["face_adapter"] = normalized_face_adapter
            extra_pipe_kwargs["face_scale"] = float(face_scale)
            extra_pipe_kwargs["face_lora_scale"] = float(face_lora_scale)
            if face_image_encoder_path is not None:
                extra_pipe_kwargs["face_image_encoder_path"] = face_image_encoder_path
        if self._low_memory:
            extra_pipe_kwargs["low_memory"] = True

        self._pipe = get_stable_diffusion_pipeline(
            self._base_model_id,
            normalized_lora,
            normalized_vae,
            text_encoder_id=text_encoder_id,
            tokenizer_id=tokenizer_id,
            cuda=cuda,
            text_inversion_embedding_path=text_inversion_embedding_path,
            scheduler_name=scheduler_name,
            variant=variant,
            is_sdxl=is_sdxl,
            text_inversion_token=text_inversion_token,
            lora_scale=lora_scale,
            **extra_pipe_kwargs,
        )

    def prepare_face(
            self,
            face_images: FaceImagesInput,
            combine: Optional[FaceCombineStrategy] = None,
            crop_face: bool = True,
            low_memory: Optional[bool] = None,
    ) -> PreparedFaceConditioning:
        """Pre-extract and pool face conditioning from 1 or multiple reference photos.

        Args:
            face_images: One photo or a sequence of photos of the target person.
            combine: Multi-photo FaceID pooling strategy (``"mean"`` or ``"stack"``).
            crop_face: Crop around detected faces in ``"clip"`` (``plus-face``) mode.
            low_memory: Optional low-memory override (defaults to generator's ``low_memory``).

        Returns:
            A reusable :class:`tinysd.face.PreparedFaceConditioning` instance.

        Raises:
            ValueError: If no ``face_adapter`` was configured on this generator.
        """
        mode = _infer_pipe_face_mode(self._pipe)
        if mode is None:
            raise ValueError(
                "Cannot prepare face conditioning because no face_adapter was configured "
                "on this SDImageGenerator."
            )
        default_combine_attr = getattr(self._pipe, "_tinysd_face_default_combine", None)
        default_combine: FaceCombineStrategy = (
            default_combine_attr if default_combine_attr in ("mean", "stack") else "mean"
        )
        effective_low_memory = self._low_memory if low_memory is None else bool(low_memory)
        return prepare_face_conditioning(
            face_images,
            mode=mode,
            combine=(combine if combine is not None else default_combine),
            crop_face=crop_face,
            low_memory=effective_low_memory,
        )

    def generate_images(
            self,
            positive_prompt: str,
            negative_prompt: str,
            height: int = 512,
            width: int = 512,
            steps: int = 30,
            guidance_scale: float = 7.5,
            seed: Optional[int] = None,
            nbimages: int = 1,
            clip_skip: int = 1,
            lora_scale: Optional[float] = None,
            face_images: Optional[FaceImagesInput] = None,
            face_scale: Optional[float] = None,
            face_combine: Optional[FaceCombineStrategy] = None,
            crop_face: bool = True,
            face_shortcut_scale: float = 1.0,
            low_memory: Optional[bool] = None,
    ) -> StableDiffusionOutput:
        """Generate ``nbimages`` images, one pipeline call per image.

        Args:
            positive_prompt: Prompt (A1111 or Compel syntax).
            negative_prompt: Negative prompt (A1111 or Compel syntax).
            height: Image height in pixels.
            width: Image width in pixels.
            steps: Number of denoising steps.
            guidance_scale: Classifier-free guidance scale.
            seed: Base seed; image ``i`` uses ``seed + i``. ``None`` is random.
            nbimages: Number of images to generate.
            clip_skip: CLIP skip (SD 1.x only); ``>= 2`` uses the penultimate layer.
            lora_scale: Optional LoRA scale override for this generation call.
            face_images: Optional single reference face photo, list of photos of the
                same person, or pre-computed :class:`tinysd.face.PreparedFaceConditioning`.
            face_scale: Optional IP-Adapter face conditioning strength override.
            face_combine: Optional FaceID multi-photo pooling strategy (``"mean"`` or ``"stack"``).
            crop_face: Crop around detected faces in CLIP ``plus-face`` mode.
            face_shortcut_scale: Shortcut scale for ``faceid-plusv2`` adapters.
            low_memory: Optional low-memory override for this generation call.

        Returns:
            A :class:`~tinysd.schemas.StableDiffusionOutput` with the images and
            generation settings.

        Raises:
            ValueError: If ``face_images`` is passed without a configured
                ``face_adapter``.
        """
        face_names = format_face_source_names(face_images)
        effective_low_mem = self._low_memory if low_memory is None else bool(low_memory)
        effective_face_input = face_images
        if (
            face_images is not None
            and (nbimages > 1 or effective_low_mem)
            and not isinstance(face_images, PreparedFaceConditioning)
        ):
            mode = _infer_pipe_face_mode(self._pipe)
            if mode is not None:
                effective_face_input = self.prepare_face(
                    face_images,
                    combine=face_combine,
                    crop_face=crop_face,
                    low_memory=effective_low_mem,
                )

        extra_gen_kwargs = {}
        if effective_face_input is not None:
            extra_gen_kwargs["face_images"] = effective_face_input
            if face_scale is not None:
                extra_gen_kwargs["face_scale"] = face_scale
            if face_combine is not None:
                extra_gen_kwargs["face_combine"] = face_combine
            if not crop_face:
                extra_gen_kwargs["crop_face"] = crop_face
            if face_shortcut_scale != 1.0:
                extra_gen_kwargs["face_shortcut_scale"] = face_shortcut_scale
        if low_memory is not None:
            extra_gen_kwargs["low_memory"] = bool(low_memory)
        elif self._low_memory:
            extra_gen_kwargs["low_memory"] = True

        images = [
            generate_image(
                positive_prompt,
                negative_prompt,
                self._pipe,
                height=height,
                width=width,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=(seed + i if seed is not None else None),
                clip_skip=clip_skip,
                lora_scale=lora_scale,
                **extra_gen_kwargs,
            )[0]
            for i in range(nbimages)
        ]

        recorded_face_scale: Optional[float] = None
        if face_images is not None:
            recorded_face_scale = float(face_scale) if face_scale is not None else self._default_face_scale

        return StableDiffusionOutput(
            base_model_id=self._base_model_id,
            lora_file_name=self._lora_file_name,
            vae_file_name=self._vae_file_name,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            images=images,
            face_adapter_name=(self._face_adapter_name if face_images is not None else None),
            face_image_names=face_names,
            face_scale=recorded_face_scale,
            device=_resolve_pipe_device_name(self._pipe),
        )
