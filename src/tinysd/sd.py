"""Backward-compatible facade.

The implementation now lives in dedicated modules; this module re-exports
everything that used to be defined here so ``from tinysd.sd import ...`` keeps working.
"""

from .face import (
    FACE_ADAPTER_PRESETS,
    FaceAdapterSpec,
    PreparedFaceConditioning,
    clear_face_analyzer_cache,
    prepare_face_conditioning,
    resolve_face_adapter_spec,
)
from .generation import generate_image
from .generator import SDImageGenerator
from .pipeline import MODEL_ID_ALIASES, get_stable_diffusion_pipeline
from .prompt import convert_a1111_to_compel
from .schedulers import SCHEDULERS, set_scheduler
from .schemas import StableDiffusionOutput

__all__ = [
    "FACE_ADAPTER_PRESETS",
    "FaceAdapterSpec",
    "MODEL_ID_ALIASES",
    "PreparedFaceConditioning",
    "SCHEDULERS",
    "SDImageGenerator",
    "StableDiffusionOutput",
    "clear_face_analyzer_cache",
    "convert_a1111_to_compel",
    "generate_image",
    "get_stable_diffusion_pipeline",
    "prepare_face_conditioning",
    "resolve_face_adapter_spec",
    "set_scheduler",
]
