"""
Tests that importing the filters initializes no accelerator backend.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import subprocess
import sys
import textwrap
from pathlib import Path

FILTERS = Path(__file__).resolve().parents[2] / "tme" / "filters"
MODULES = sorted(FILTERS.rglob("*.py"))


def _backends_after(body: str) -> str:
    probe = textwrap.dedent(body) + textwrap.dedent(
        """
        from jax._src import xla_bridge

        print(sorted(xla_bridge._backends))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_filters_import_skips_backend_initialization():
    got = _backends_after("import tme.filters")
    assert got == "[]", f"importing tme.filters brought up {got}"


def test_filter_imports_skip_backend_initialization():
    names = [f"tme.filters.{p.stem}" for p in MODULES if p.stem != "__init__"]
    body = "\n".join(f"import {name}" for name in names)
    got = _backends_after(body)
    assert got == "[]", f"importing {len(names)} filter modules brought up {got}"


def test_probe_detects_initialized_backend():
    got = _backends_after("import jax.numpy as jnp\n\njnp.zeros(1)")
    assert got != "[]", "the probe cannot see a backend, so it proves nothing above"
