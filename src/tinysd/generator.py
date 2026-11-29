"""High-level, stateful image generator."""

import os
from os import PathLike
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Union

from .generation import generate_image
from .pipeline import get_stable_diffusion_pipeline
from .schemas import StableDiffusionOutput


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
    ):
        """Build the underlying pipeline.

        Args:
            base_model_id: Hugging Face model ID, Hub file subpath, URL, or local path.
            lora_weight_path: Optional LoRA weights path (file, directory, Hub repo ID,
                or list of LoRA paths/IDs).
            vae_weight_path: Optional custom VAE path (file, directory or repo ID).
            text_encoder_id: Optional custom text encoder ID (requires ``tokenizer_id``).
            tokenizer_id: Optional custom tokenizer ID (requires ``text_encoder_id``).
            cuda: Use CUDA if available.
            text_inversion_embedding_path: Optional textual inversion path, list of
                paths, or ``{token: path}`` mapping. Defaults to registering each file
                under its filename stem.
            scheduler_name: A scheduler name from :data:`tinysd.schedulers.SCHEDULERS`.
            variant: Optional weight variant (e.g. ``"fp16"``); auto-detected if ``None``.
            is_sdxl: Optional explicit SDXL override (``True`` / ``False``).
            text_inversion_token: Optional custom trigger token(s) for embeddings.
            lora_scale: Optional LoRA weight scale (float or list of floats).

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

        Returns:
            A :class:`StableDiffusionOutput` with the images and generation settings.
        """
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
            )[0]
            for i in range(nbimages)
        ]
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
            images=images
        )
