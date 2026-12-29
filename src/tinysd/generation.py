"""Low-level image generation with Compel prompt weighting."""

import re
from typing import Dict, List, Optional, Union

import PIL.Image
import torch
import compel as _compel
from compel import Compel, ReturnedEmbeddingsType

try:
    from compel.multi_model_wrappers import CompelForSD, CompelForSDXL
except ImportError:
    CompelForSD = getattr(_compel, "CompelForSD", None)
    CompelForSDXL = getattr(_compel, "CompelForSDXL", None)
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

from .face import (
    FaceAdapterMode,
    FaceCombineStrategy,
    FaceImagesInput,
    _get_pipe_device_and_dtype,
    build_pipeline_face_kwargs,
    prepare_face_conditioning,
)
from .prompt import convert_a1111_to_compel
from .utils import (
    _empty_device_cache,
    _ensure_text_model_attr,
    _is_sdxl_pipeline,
    _temporary_modules_on_device,
)


def _get_multivector_token_map(tokenizer) -> Dict[str, str]:
    """Build ``{token: 'token token_1 ...'}`` for multi-vector textual inversions."""
    if tokenizer is None:
        return {}
    added = getattr(tokenizer, "added_tokens_encoder", None)
    if not isinstance(added, dict):
        get_added = getattr(tokenizer, "get_added_vocab", None)
        added = get_added() if callable(get_added) else None
    if not isinstance(added, dict) or not added:
        return {}

    vocab = set(added.keys())
    candidates = {tok for tok in vocab if f"{tok}_1" in vocab}
    if not candidates:
        return {}

    # Exclude tokens that are themselves continuation vectors of another candidate.
    continuation_tokens = set()
    for tok in candidates:
        idx = 1
        while f"{tok}_{idx}" in vocab:
            continuation_tokens.add(f"{tok}_{idx}")
            idx += 1

    mapping: Dict[str, str] = {}
    for tok in candidates - continuation_tokens:
        vectors = [tok]
        idx = 1
        while f"{tok}_{idx}" in vocab:
            vectors.append(f"{tok}_{idx}")
            idx += 1
        mapping[tok] = " ".join(vectors)
    return mapping


def _expand_textual_inversions_in_text(text: str, mapping: Dict[str, str]) -> str:
    """Expand multi-vector textual inversion tokens while preserving Compel syntax."""
    if not text or not mapping:
        return text
    for tok in sorted(mapping.keys(), key=len, reverse=True):
        prefix = r"(?<!\w)" if re.match(r"^\w", tok) else ""
        suffix = r"(?!\w)" if re.search(r"\w$", tok) else r"(?!_\d+\b)"
        pattern = f"{prefix}{re.escape(tok)}{suffix}"
        expansion = mapping[tok]
        text = re.sub(pattern, lambda _m, exp=expansion: exp, text)
    return text


def _expand_textual_inversions(
    prompt: Union[str, List[str]],
    tokenizer,
) -> Union[str, List[str]]:
    """Expand multi-vector textual inversion tokens in a prompt or list of prompts."""
    mapping = _get_multivector_token_map(tokenizer)
    if not mapping:
        return prompt
    if isinstance(prompt, list):
        return [_expand_textual_inversions_in_text(p, mapping) for p in prompt]
    return _expand_textual_inversions_in_text(prompt, mapping)


def _infer_pipe_face_mode(pipe) -> Optional[FaceAdapterMode]:
    """Return the active face-adapter mode on ``pipe``, or ``None`` if none is loaded."""
    tagged = getattr(pipe, "_tinysd_face_adapter_mode", None)
    if tagged in ("clip", "faceid", "faceid_plus"):
        return tagged

    unet = getattr(pipe, "unet", None)
    proj_container = getattr(unet, "encoder_hid_proj", None)
    proj_layers = getattr(proj_container, "image_projection_layers", None)
    if isinstance(proj_layers, (list, tuple, torch.nn.ModuleList)) and len(proj_layers) > 0:
        cls_name = type(proj_layers[0]).__name__
        if "FaceIDPlus" in cls_name:
            return "faceid_plus"
        if "FaceID" in cls_name:
            return "faceid"
        return "clip"
    return None


def generate_image(
        positive_prompt: Union[str, list[str]],
        negative_prompt: Union[str, list[str]],
        stable_diffusion_pipeline: Union[StableDiffusionPipeline, StableDiffusionXLPipeline],
        height: int = 512,
        width: int = 512,
        steps: int = 30,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        clip_skip: int = 1,
        convert_a1111_syntax: bool = True,
        lora_scale: Optional[float] = None,
        face_images: Optional[FaceImagesInput] = None,
        face_scale: Optional[float] = None,
        face_combine: Optional[FaceCombineStrategy] = None,
        crop_face: bool = True,
        face_shortcut_scale: float = 1.0,
        low_memory: Optional[bool] = None,
) -> list[PIL.Image.Image]:
    """Generate images from weighted prompts (and optional 1..N reference face photos).

    Prompts are encoded with Compel (supporting long prompts, weighting, and
    multi-vector textual inversion tokens), padded to the same length, and passed
    to the pipeline as embeddings. When ``face_images`` is given on a pipeline
    configured with ``face_adapter``, face identity conditioning is injected via
    decoupled IP-Adapter cross-attention alongside the text embeddings.

    Args:
        positive_prompt: Prompt or list of prompts (one image per prompt).
        negative_prompt: Negative prompt or list of negative prompts.
        stable_diffusion_pipeline: A pipeline from
            :func:`tinysd.pipeline.get_stable_diffusion_pipeline`.
        height: Image height in pixels.
        width: Image width in pixels.
        steps: Number of denoising steps.
        guidance_scale: Classifier-free guidance scale.
        seed: Random seed. For a batch, prompt ``i`` uses ``seed + i``.
            ``None`` means non-deterministic.
        clip_skip: For SD 1.x, values ``>= 2`` use the penultimate CLIP hidden
            states. Ignored for SDXL, which always uses the penultimate layer.
        convert_a1111_syntax: Convert A1111 prompt syntax to Compel syntax first.
        lora_scale: Optional LoRA attention scale override for this call.
        face_images: Optional reference face photograph, sequence of photographs of
            the same person, or pre-computed :class:`tinysd.face.PreparedFaceConditioning`.
        face_scale: Optional IP-Adapter face conditioning strength override for this call.
        face_combine: Multi-photo FaceID pooling strategy override (``"mean"`` or ``"stack"``).
        crop_face: For CLIP ``plus-face`` mode, crop around detected faces when possible.
        face_shortcut_scale: Shortcut scale for ``faceid-plusv2`` adapters.
        low_memory: Optional low-memory override. Defaults to the pipeline's
            ``low_memory`` setting when ``None``.

    Returns:
        The list of generated PIL images.

    Raises:
        ValueError: If ``face_images`` is provided on a pipeline that was not
            initialized with a ``face_adapter``.
    """
    pipe_low_mem = getattr(stable_diffusion_pipeline, "_tinysd_low_memory", False)
    effective_low_memory = (
        bool(low_memory)
        if low_memory is not None
        else (bool(pipe_low_mem) if isinstance(pipe_low_mem, bool) else False)
    )
    exec_device, _ = _get_pipe_device_and_dtype(stable_diffusion_pipeline)

    if convert_a1111_syntax:
        if isinstance(positive_prompt, list):
            positive_prompt = [convert_a1111_to_compel(p) for p in positive_prompt]
        else:
            positive_prompt = convert_a1111_to_compel(positive_prompt)

        if isinstance(negative_prompt, list):
            negative_prompt = [convert_a1111_to_compel(p) for p in negative_prompt]
        else:
            negative_prompt = convert_a1111_to_compel(negative_prompt)

    tokenizer = getattr(stable_diffusion_pipeline, "tokenizer", None)
    positive_prompt = _expand_textual_inversions(positive_prompt, tokenizer)
    negative_prompt = _expand_textual_inversions(negative_prompt, tokenizer)

    batch_size = len(positive_prompt) if isinstance(positive_prompt, list) else 1
    if seed is None:
        generator = None
    elif batch_size > 1:
        generator = [torch.Generator("cpu").manual_seed(int(seed) + i) for i in range(batch_size)]
    else:
        generator = torch.Generator("cpu").manual_seed(int(seed))

    _ensure_text_model_attr(getattr(stable_diffusion_pipeline, "text_encoder", None))
    _ensure_text_model_attr(getattr(stable_diffusion_pipeline, "text_encoder_2", None))
    is_xl = _is_sdxl_pipeline(stable_diffusion_pipeline)

    effective_lora_scale = lora_scale
    if effective_lora_scale is None:
        default_scale = getattr(stable_diffusion_pipeline, "_tinysd_lora_scale", None)
        if isinstance(default_scale, (int, float)) and not isinstance(default_scale, bool):
            effective_lora_scale = float(default_scale)

    extra_call_kwargs = {}
    if effective_lora_scale is not None:
        extra_call_kwargs["cross_attention_kwargs"] = {"scale": float(effective_lora_scale)}

    adapter_mode = _infer_pipe_face_mode(stable_diffusion_pipeline)
    if face_images is not None:
        if adapter_mode is None:
            raise ValueError(
                "face_images was provided, but no face IP-Adapter is loaded on the pipeline. "
                "Pass face_adapter='plus-face' (or 'faceid', 'faceid-portrait', 'faceid-plusv2') "
                "when constructing the pipeline or SDImageGenerator."
            )
        default_combine_attr = getattr(stable_diffusion_pipeline, "_tinysd_face_default_combine", None)
        default_combine: FaceCombineStrategy = (
            default_combine_attr if default_combine_attr in ("mean", "stack") else "mean"
        )
        prepared_face = prepare_face_conditioning(
            face_images,
            mode=adapter_mode,
            combine=(face_combine if face_combine is not None else default_combine),
            crop_face=crop_face,
            low_memory=effective_low_memory,
        )
        default_face_scale = getattr(stable_diffusion_pipeline, "_tinysd_face_scale", 0.6)
        effective_face_scale = (
            float(face_scale)
            if face_scale is not None
            else (
                float(default_face_scale)
                if isinstance(default_face_scale, (int, float)) and not isinstance(default_face_scale, bool)
                else 0.6
            )
        )
        stable_diffusion_pipeline.set_ip_adapter_scale(effective_face_scale)
        extra_call_kwargs.update(
            build_pipeline_face_kwargs(
                stable_diffusion_pipeline,
                prepared_face,
                batch_size=batch_size,
                guidance_scale=guidance_scale,
                shortcut_scale=face_shortcut_scale,
                low_memory=effective_low_memory,
            )
        )
    elif adapter_mode is not None:
        # Allow pure text-to-image generation even when an IP-Adapter is attached.
        stable_diffusion_pipeline.set_ip_adapter_scale(0.0)
        extra_call_kwargs.update(
            build_pipeline_face_kwargs(
                stable_diffusion_pipeline,
                None,
                batch_size=batch_size,
                guidance_scale=guidance_scale,
                shortcut_scale=face_shortcut_scale,
                low_memory=effective_low_memory,
            )
        )

    text_enc = getattr(stable_diffusion_pipeline, "text_encoder", None)
    text_enc_offloaded = (
        isinstance(text_enc, torch.nn.Module)
        and (next(text_enc.parameters(), None) is not None)
        and next(text_enc.parameters()).device.type == "cpu"
        and exec_device.type != "cpu"
    )
    hop_text = effective_low_memory or text_enc_offloaded

    try:
        if is_xl:
            with _temporary_modules_on_device(
                stable_diffusion_pipeline,
                ("text_encoder", "text_encoder_2"),
                exec_device,
                enabled=hop_text,
            ):
                if CompelForSDXL is not None:
                    compel = CompelForSDXL(stable_diffusion_pipeline)
                    with torch.inference_mode() if effective_low_memory else torch.no_grad():
                        conditioning = compel(positive_prompt, negative_prompt=negative_prompt)
                        if hasattr(conditioning, "embeds"):
                            positive_prompt_embeds = conditioning.embeds
                            positive_pooled = conditioning.pooled_embeds
                            negative_prompt_embeds = conditioning.negative_embeds
                            negative_pooled = conditioning.negative_pooled_embeds
                        else:
                            (
                                positive_prompt_embeds,
                                positive_pooled,
                                negative_prompt_embeds,
                                negative_pooled,
                            ) = conditioning
                else:
                    compel = Compel(
                        tokenizer=[stable_diffusion_pipeline.tokenizer, stable_diffusion_pipeline.tokenizer_2],
                        text_encoder=[stable_diffusion_pipeline.text_encoder, stable_diffusion_pipeline.text_encoder_2],
                        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                        requires_pooled=[False, True],
                        truncate_long_prompts=False,
                    )
                    with torch.inference_mode() if effective_low_memory else torch.no_grad():
                        positive_prompt_embeds, positive_pooled = compel(positive_prompt)
                        negative_prompt_embeds, negative_pooled = compel(negative_prompt)
                        [positive_prompt_embeds, negative_prompt_embeds] = compel.pad_conditioning_tensors_to_same_length(
                            [positive_prompt_embeds, negative_prompt_embeds]
                        )
                with torch.inference_mode() if effective_low_memory else torch.no_grad():
                    if hop_text and exec_device.type != "cpu":
                        if isinstance(positive_prompt_embeds, torch.Tensor):
                            positive_prompt_embeds = positive_prompt_embeds.to(exec_device)
                        if isinstance(negative_prompt_embeds, torch.Tensor):
                            negative_prompt_embeds = negative_prompt_embeds.to(exec_device)
                        if isinstance(positive_pooled, torch.Tensor):
                            positive_pooled = positive_pooled.to(exec_device)
                        if isinstance(negative_pooled, torch.Tensor):
                            negative_pooled = negative_pooled.to(exec_device)

            sd_output = stable_diffusion_pipeline(
                prompt_embeds=positive_prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                pooled_prompt_embeds=positive_pooled,
                negative_pooled_prompt_embeds=negative_pooled,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                output_type="pil",
                **extra_call_kwargs,
            )
        else:
            emb_type = (
                ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NORMALIZED
                if clip_skip and clip_skip >= 2
                else ReturnedEmbeddingsType.LAST_HIDDEN_STATES_NORMALIZED
            )
            with _temporary_modules_on_device(
                stable_diffusion_pipeline,
                ("text_encoder",),
                exec_device,
                enabled=hop_text,
            ):
                if CompelForSD is not None and not (clip_skip and clip_skip >= 2):
                    compel = CompelForSD(stable_diffusion_pipeline)
                    with torch.inference_mode() if effective_low_memory else torch.no_grad():
                        conditioning = compel(positive_prompt, negative_prompt=negative_prompt)
                        if hasattr(conditioning, "embeds"):
                            positive_prompt_embeds = conditioning.embeds
                            negative_prompt_embeds = conditioning.negative_embeds
                        else:
                            positive_prompt_embeds, negative_prompt_embeds = conditioning
                else:
                    compel = Compel(
                        tokenizer=stable_diffusion_pipeline.tokenizer,
                        text_encoder=stable_diffusion_pipeline.text_encoder,
                        returned_embeddings_type=emb_type,
                        truncate_long_prompts=False,
                    )
                    with torch.inference_mode() if effective_low_memory else torch.no_grad():
                        positive_prompt_embeds = compel(positive_prompt)
                        negative_prompt_embeds = compel(negative_prompt)
                        [positive_prompt_embeds, negative_prompt_embeds] = compel.pad_conditioning_tensors_to_same_length(
                            [positive_prompt_embeds, negative_prompt_embeds]
                        )
                with torch.inference_mode() if effective_low_memory else torch.no_grad():
                    if hop_text and exec_device.type != "cpu":
                        if isinstance(positive_prompt_embeds, torch.Tensor):
                            positive_prompt_embeds = positive_prompt_embeds.to(exec_device)
                        if isinstance(negative_prompt_embeds, torch.Tensor):
                            negative_prompt_embeds = negative_prompt_embeds.to(exec_device)

            sd_output = stable_diffusion_pipeline(
                prompt_embeds=positive_prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                output_type="pil",
                **extra_call_kwargs,
            )
    finally:
        if effective_low_memory:
            if adapter_mode == "faceid_plus":
                unet = getattr(stable_diffusion_pipeline, "unet", None)
                proj_container = getattr(unet, "encoder_hid_proj", None)
                proj_layers = getattr(proj_container, "image_projection_layers", None)
                if isinstance(proj_layers, (list, tuple, torch.nn.ModuleList)) and len(proj_layers) > 0:
                    proj_layers[0].clip_embeds = None
            _empty_device_cache(exec_device)

    return sd_output.images
