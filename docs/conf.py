"""Build the documentation from this checkout, including its live CLI and API."""

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "_ext"))
project = "pytme"
author = "Valentin Maurer"
copyright = "2026, European Molecular Biology Laboratory"
release = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "numpydoc",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "cli_help",
    "section_navigation",
]
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autosummary_generate = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
}
numpydoc_show_class_members = False
numpydoc_xref_param_type = True
numpydoc_xref_ignore = "all"
numpydoc_xref_aliases = {
    "np.ndarray": "numpy.ndarray",
    "ndarray": "numpy.ndarray",
    "ArrayLike": "numpy.typing.ArrayLike",
    "np.dtype": "numpy.dtype",
    "Array": "jax.Array",
    "jax.Array": "jax.Array",
    "Device": "jax.Device",
    "Allocator": "tme.runtime.sink.Allocator",
    "BoxReader": "tme.runtime.reader.BoxReader",
    "ComposableFilter": "tme.filters.compose.ComposableFilter",
    "Compose": "tme.filters.compose.Compose",
    "Density": "tme.io.density.Density",
    "Evaluator": "tme.core.evaluate.Evaluator",
    "Frame": "tme.io.pose_table.Frame",
    "Geometry": "tme.core.geometry.Geometry",
    "HDF5Loader": "tme.io.serialize.HDF5Loader",
    "MaskPolicy": "tme.core.types.MaskPolicy",
    "PoseTable": "tme.io.pose_table.PoseTable",
    "PoseChunk": "tme.runtime.plan.PoseChunk",
    "PosePlan": "tme.runtime.plan.PosePlan",
    "Poses": "tme.core.types.Poses",
    "Reducer": "tme.core.reducer.base.Reducer",
    "ReducerFactory": "tme.core.reducer.base.ReducerFactory",
    "RefineResult": "tme.runtime.refine.RefineResult",
    "Schedule": "tme.runtime.plan.Schedule",
    "Score": "tme.core.scores.Score",
    "SpatialScore": "tme.core.scores.SpatialScore",
    "Specimen": "tme.core.types.Specimen",
    "SpectralScore": "tme.core.scores.SpectralScore",
    "State": "tme.core.reducer.base.State",
    "Structure": "tme.io.structure.Structure",
    "TargetChunk": "tme.runtime.plan.TargetChunk",
    "TargetPlan": "tme.runtime.plan.TargetPlan",
    "TiltGeometry": "tme.io.tilts.TiltGeometry",
    "TiltSeries": "tme.io.tilts.TiltSeries",
    "spatial.MapTarget": "tme.core.evaluate.spatial.MapTarget",
    "spectral.MapTarget": "tme.core.evaluate.spectral.MapTarget",
}
html_theme = "sphinxawesome_theme"
html_title = f"pytme {release}"
html_theme_options = {
    "main_nav_links": {"User Guide": "index", "API Reference": "api/index"},
    "show_prev_next": True,
}
html_sidebars = {"**": ["sidebar_main_nav_links.html", "sidebar_toc.html"]}
templates_path = ["_templates"]
html_permalinks_icon = "<span>¶</span>"
exclude_patterns = ["_build", "reference", "superpowers"]
html_static_path = ["_static"]
html_css_files = ["css/layout.css", "css/tutorials.css"]


def _drop_module_headers(app, what, name, obj, options, lines):
    # Module docstrings open with the copyright header, which belongs in the source only.
    if what != "module":
        return
    kept = [x for x in lines if not x.startswith(("Copyright (c)", "Author:"))]
    while kept and not kept[-1].strip():
        kept.pop()
    lines[:] = kept


def setup(app):
    app.connect("autodoc-process-docstring", _drop_module_headers)
