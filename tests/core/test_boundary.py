"""
Tests for the import boundary of ``tme.core``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

BANNED = ("scipy", "open3d")
ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "tme" / "core"
MODULES = sorted(CORE.rglob("*.py"))


def _imported_roots(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_core_has_no_scipy_imports(path):
    found = sorted(set(_imported_roots(path)) & set(BANNED))
    assert not found, f"{path.relative_to(CORE.parent.parent)} imports {found}"


def test_core_import_skips_scipy():
    names = [
        ".".join(p.relative_to(CORE.parent.parent).with_suffix("").parts)
        for p in MODULES
        if p.name != "__init__.py"
    ]
    script = (
        "import sys;"
        + "".join(f"__import__({n!r});" for n in names)
        + "print([m for m in sys.modules if m.split('.')[0] in "
        + repr(BANNED)
        + "])"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout


def test_core_import_preserves_matmul_precision():
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import tme.core.transform, jax;"
            " print(jax.config.jax_default_matmul_precision)",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert out.stdout.strip() == "None"


def test_core_import_without_optional_transform():
    code = (
        "import os, tempfile;"
        "os.environ['PYTME_NO_COMPILE'] = '1';"
        "os.environ['PYTME_CACHE_DIR'] = tempfile.mkdtemp();"
        "from tme.core import fourier;"
        "assert fourier._cufft_inverse() is None;"
        "print('ok')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT
    )
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout
