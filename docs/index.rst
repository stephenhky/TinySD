TinySD Documentation
====================

**TinySD** is a lightweight Python wrapper around `🤗 diffusers <https://github.com/huggingface/diffusers>`_
for **Stable Diffusion 1.x** and **SDXL**. It lets you generate images in a few lines of Python while
keeping the everyday conveniences of the AUTOMATIC1111 (A1111) WebUI:

- **A1111 prompt syntax**: ``(word:1.3)``, ``[word]``, ``((word))``, ``BREAK``, and ``<lora:...>`` tags
  are automatically converted to `Compel <https://github.com/damian0815/compel>`_ syntax, without
  77-token truncation.
- **A1111 sampler names**: ``"Euler a"``, ``"DPM++ 2M Karras"``, ``"DPM++ 2M SDE Karras"``, ``"UniPC"``,
  and more.
- **Flexible model loading**: Hugging Face Hub IDs (including ``fp16``-only and single-file Hub repos, or
  ``org/repo/file.safetensors`` subpaths), local diffusers folders, direct checkpoint URLs, or local
  ``.safetensors`` / ``.ckpt`` files.
- **Add-ons**: Custom VAEs, single or multiple LoRAs (with adjustable ``lora_scale``), textual inversion
  embeddings (including multi-vector and dual-encoder SDXL embeddings), custom text encoders/tokenizers,
  and **face-reference IP-Adapters** (``plus-face``, ``faceid``, ``faceid-portrait``, ``faceid-plusv2``)
  from 1 or multiple reference photos.
- **Hardware & memory support**: CUDA GPUs, Apple Silicon (``mps``), Google Cloud / Colab TPUs
  (``tpu`` via ``torch_tpu`` in ``bfloat16``), CPU fallback, and ``low_memory=True`` mode for constrained
  environments such as Google Colab T4/L4.

Quick Example
-------------

.. code-block:: python

   from tinysd import SDImageGenerator

   generator = SDImageGenerator(
       base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
       scheduler_name="DPM++ 2M Karras",
   )

   result = generator.generate_images(
       positive_prompt="a (fluffy cat:1.3) sitting on a windowsill, golden hour, ((highly detailed))",
       negative_prompt="blurry, [low quality], watermark",
       height=1024,
       width=1024,
       steps=30,
       guidance_scale=7.0,
       seed=42,
       nbimages=2,
   )

   for i, image in enumerate(result.images):
       image.save(f"cat_{i}.png")

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User Guides

   guides/prompts_and_schedulers
   guides/models_and_addons
   guides/face_adapters
   guides/devices_and_memory

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 2
   :caption: Development

   development

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
