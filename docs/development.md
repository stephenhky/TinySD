# Development

## Package Layout

```text
src/tinysd/
├── __init__.py     # Public API re-exports
├── prompt.py       # A1111 -> Compel prompt conversion
├── schedulers.py   # SCHEDULERS registry and set_scheduler()
├── face.py         # Face IP-Adapter presets & multi-photo conditioning
├── pipeline.py     # get_stable_diffusion_pipeline(): model, VAE, LoRA, embeddings, face adapters
├── generation.py   # generate_image(): Compel encoding + face/text inference
├── generator.py    # SDImageGenerator high-level class
├── schemas.py      # StableDiffusionOutput dataclass
├── utils.py        # Internal helpers
└── sd.py           # Backward-compatible re-exports
```

## Running Tests

The unit test suite mocks all model loading and heavy dependencies, so it runs quickly without a GPU or network access:

```bash
PYTHONPATH=src python -m unittest discover -s tests -t .
# or with pytest:
pytest
```

## Building the Documentation Locally

Install the documentation dependencies and build the HTML site with Sphinx:

```bash
pip install -e ".[docs]"
# or without installing heavy ML dependencies:
pip install -r docs/requirements.txt

sphinx-build -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html` in your browser.

## Hosting on Read the Docs

This repository includes a `.readthedocs.yaml` configuration file (v2) at the project root:

- **Build OS & Python**: `ubuntu-24.04` with Python `3.11`.
- **Dependencies**: installs only `docs/requirements.txt` and mocks heavy ML/CV packages via `autodoc_mock_imports` in `docs/conf.py` so documentation builds remain fast and reliable on Read the Docs.
- To publish on [readthedocs.io](https://readthedocs.org), import the GitHub repository in your Read the Docs dashboard; `.readthedocs.yaml` is detected automatically.
