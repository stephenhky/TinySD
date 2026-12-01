"""Low-level image generation with Compel prompt weighting."""

import re
from typing import Dict, List, Optional, Union

import PIL.Image
import torch
from compel import Compel, ReturnedEmbeddingsType
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

from .prompt import convert_a1111_to_compel
from .utils import _ensure_text_model_attr, _is_sdxl_pipeline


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
) -> list[PIL.Image.Image]:
    """Generate images from weighted prompts using a loaded pipeline.

    Prompts are encoded with Compel (supporting long prompts, weighting, and
    multi-vector textual inversion tokens), padded to the same length, and passed
    to the pipeline as embeddings.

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

    Returns:
        The list of generated PIL images.
    """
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

    if is_xl:
        compel = Compel(
            tokenizer=[stable_diffusion_pipeline.tokenizer, stable_diffusion_pipeline.tokenizer_2],
            text_encoder=[stable_diffusion_pipeline.text_encoder, stable_diffusion_pipeline.text_encoder_2],
            returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
            requires_pooled=[False, True],
            truncate_long_prompts=False,
        )
        positive_prompt_embeds, positive_pooled = compel(positive_prompt)
        negative_prompt_embeds, negative_pooled = compel(negative_prompt)
        [positive_prompt_embeds, negative_prompt_embeds] = compel.pad_conditioning_tensors_to_same_length(
            [positive_prompt_embeds, negative_prompt_embeds]
        )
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
        compel = Compel(
            tokenizer=stable_diffusion_pipeline.tokenizer,
            text_encoder=stable_diffusion_pipeline.text_encoder,
            returned_embeddings_type=emb_type,
            truncate_long_prompts=False,
        )
        positive_prompt_embeds = compel(positive_prompt)
        negative_prompt_embeds = compel(negative_prompt)
        [positive_prompt_embeds, negative_prompt_embeds] = compel.pad_conditioning_tensors_to_same_length(
            [positive_prompt_embeds, negative_prompt_embeds]
        )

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

    return sd_output.images
