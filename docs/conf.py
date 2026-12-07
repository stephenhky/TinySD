"""Sphinx configuration for TinySD documentation."""

from __future__ import annotations

from pathlib import Path
import re
import sys

# Ensure the package under src/ is importable without installing heavy ML dependencies.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _read_version() -> str:
    """Read the package version from pyproject.toml."""
    pyproject = ROOT / "pyproject.toml"
    if pyproject.is_file():
        text = pyproject.read_text(encoding="utf-8")
        match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
        if match:
            return match.group(1)
    return "0.1.0"


# -- Project information -----------------------------------------------------

project = "TinySD"
author = "Kwan Yuet Stephen Ho"
copyright = "2026, Kwan Yuet Stephen Ho"
release = _read_version()
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

master_doc = "index"

# -- MyST Parser configuration -----------------------------------------------

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "substitution",
]
myst_heading_anchors = 3

# -- Autodoc & Napoleon configuration ----------------------------------------

autodoc_mock_imports = [
    "accelerate",
    "compel",
    "cv2",
    "diffusers",
    "huggingface_hub",
    "insightface",
    "numpy",
    "onnxruntime",
    "peft",
    "PIL",
    "safetensors",
    "torch",
    "torch_tpu",
    "torchao",
    "transformers",
]

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_attr_annotations = True

autosummary_generate = False

# -- Intersphinx configuration -----------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
    "PIL": ("https://pillow.readthedocs.io/en/stable/", None),
}

# -- HTML output options -----------------------------------------------------

html_theme = "furo"
html_title = f"{project} {release}"
html_static_path = []

html_theme_options = {
    "source_repository": "https://github.com/stephenhky/TinySD/",
    "source_branch": "main",
    "source_directory": "docs/",
}

# Copybutton: strip Python prompts when copying doctest snippets
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
