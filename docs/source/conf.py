"""Configuration file for the Sphinx documentation builder."""

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for name in ("qcardia", "qcardia-data", "qcardia-models", "qcardia-viewer"):
    sys.path.insert(0, str(ROOT / "packages" / name / "src"))

with (ROOT / "packages" / "qcardia" / "pyproject.toml").open("rb") as f:
    release = tomllib.load(f)["project"]["version"]

project = "qcardia"
copyright = "2023-2026 Cian Scannell and the q-cardIA contributors"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "myst_parser",
]

autosummary_generate = True
# Google style puts the constructor Args in __init__ (ruff D107); show them with the class.
autoclass_content = "both"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# Not installed in the docs build, so autodoc must not import them.
autodoc_mock_imports = [
    "torch", "torchview", "monai", "PySide6", "wandb", "cv2", "skimage",
    "matplotlib", "pandas", "scipy", "nibabel", "natsort", "PIL",
    "requests", "tqdm", "smallestenclosingcircle",
]

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

html_theme = "furo"
exclude_patterns = ["_build"]