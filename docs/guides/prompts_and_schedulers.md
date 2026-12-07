# Prompts & Schedulers

TinySD translates AUTOMATIC1111 (A1111) prompt syntax into [Compel](https://github.com/damian0815/compel) embeddings and exposes A1111 sampler names for `diffusers` schedulers.

## A1111 Prompt Syntax

Prompts passed to {py:func}`~tinysd.generation.generate_image` or {py:meth}`~tinysd.generator.SDImageGenerator.generate_images` are converted automatically via {py:func}`~tinysd.prompt.convert_a1111_to_compel`:

| A1111 Syntax | Converted Compel Syntax | Meaning |
| :--- | :--- | :--- |
| `(word:1.3)` | `(word)1.3` | Explicit weight multiplier (`1.3×`) |
| `(word)` | `(word)+` | Implicit A1111 emphasis (`1.1×`) |
| `((word))` | `((word)+)+` | Nested emphasis |
| `[word]` | `(word)-` | De-emphasis (`0.9×`) |
| `[word:0.8]` | `(word)0.8` | Explicit bracketed weight |
| `chunk1 BREAK chunk2` | `("chunk1", "chunk2").and()` | Separate conditioning chunks combined with `.and()` |
| `<lora:style:0.8>` | *(stripped)* | Removed so LoRA tags are not tokenized as literal text |

Long prompts beyond CLIP's 77-token limit are **not** truncated (`truncate_long_prompts=False`), and positive/negative embeddings are automatically padded to matching lengths.

### Standalone Prompt Conversion

```python
from tinysd import convert_a1111_to_compel

convert_a1111_to_compel("a (cat:1.3) on a [mat]")
# 'a (cat)1.3 on a (mat)-'

convert_a1111_to_compel("a ((red)) car <lora:style:0.8>")
# 'a ((red)+)+ car'

convert_a1111_to_compel("a cat BREAK a dog")
# '("a cat", "a dog").and()'
```

### Native Compel Prompts

Prompts that already use Compel's top-level `.and()`, `.add()`, or `.blend()` operators are left untouched. You can also disable A1111 conversion completely by passing `convert_a1111_syntax=False` to {py:func}`~tinysd.generation.generate_image`.

## CLIP Skip

For **Stable Diffusion 1.x** pipelines, pass `clip_skip=2` (or higher) to use the penultimate CLIP hidden states instead of the final layer — a common requirement for anime and stylized checkpoints.

For **SDXL** pipelines, `clip_skip` is ignored because SDXL always uses the penultimate hidden states.

## Schedulers (Samplers)

Pass any key from {py:data}`~tinysd.schedulers.SCHEDULERS` as `scheduler_name` when constructing {py:class}`~tinysd.generator.SDImageGenerator` or calling {py:func}`~tinysd.pipeline.get_stable_diffusion_pipeline`, or swap schedulers on an existing pipeline with {py:func}`~tinysd.schedulers.set_scheduler`:

```python
from tinysd import SCHEDULERS, set_scheduler

print(list(SCHEDULERS))
set_scheduler(pipe, "DPM++ 2M Karras")
```

| Sampler Name | Diffusers Scheduler Class | Extra Config |
| :--- | :--- | :--- |
| `"Euler a"` | `EulerAncestralDiscreteScheduler` | `{}` |
| `"Euler"` | `EulerDiscreteScheduler` | `{}` |
| `"DPM++ 2M"` | `DPMSolverMultistepScheduler` | `{}` |
| `"DPM++ 2M Karras"` | `DPMSolverMultistepScheduler` | `{"use_karras_sigmas": True}` |
| `"DPM++ 2M SDE"` | `DPMSolverMultistepScheduler` | `{"algorithm_type": "sde-dpmsolver++"}` |
| `"DPM++ 2M SDE Karras"` | `DPMSolverMultistepScheduler` | `{"algorithm_type": "sde-dpmsolver++", "use_karras_sigmas": True}` |
| `"DPM++ SDE"` | `DPMSolverSinglestepScheduler` | `{}` |
| `"DPM++ SDE Karras"` | `DPMSolverSinglestepScheduler` | `{"use_karras_sigmas": True}` |
| `"Heun"` | `HeunDiscreteScheduler` | `{}` |
| `"KDPM2"` | `KDPM2DiscreteScheduler` | `{}` |
| `"KDPM2 a"` | `KDPM2AncestralDiscreteScheduler` | `{}` |
| `"DDIM"` | `DDIMScheduler` | `{}` |
| `"UniPC"` | `UniPCMultistepScheduler` | `{}` |
