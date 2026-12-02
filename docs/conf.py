"""Sphinx configuration for the lya_interface documentation."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).parent / "_build/matplotlib")
)

project = "lya_interface"
author = "lya_interface developers"
try:
    release = importlib.metadata.version("lya-interface")
except importlib.metadata.PackageNotFoundError:
    release = "development"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.graphviz",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
autosummary_generate = True
autodoc_typehints = "description"
autodoc_member_order = "bysource"

# Keep API discovery usable in documentation-only environments where the
# scientific stack or the sibling packages are unavailable. Mock only the
# packages that are not installed: a mocked cup1d or LaCE returns mock objects
# where lya_interface needs real classes and constants.
autodoc_mock_imports = [
    name
    for name in ("camb", "cobaya", "cup1d", "emcee", "forestflow", "lace", "vega")
    if importlib.util.find_spec(name) is None
]

html_theme = (
    "pydata_sphinx_theme"
    if importlib.util.find_spec("pydata_sphinx_theme") is not None
    else "alabaster"
)
html_title = "lya_interface"
html_theme_options = (
    {"show_toc_level": 2, "navigation_with_keys": True}
    if html_theme == "pydata_sphinx_theme"
    else {}
)

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
intersphinx_mapping = {}
if os.environ.get("LYA_INTERFACE_DOCS_INTERSPHINX") == "1":
    intersphinx_mapping = {
        "python": ("https://docs.python.org/3", None),
        "numpy": ("https://numpy.org/doc/stable", None),
    }
