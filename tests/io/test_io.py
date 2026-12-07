"""
Tests for the package level guarantees of ``tme.io``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import ast
from pathlib import Path

import pytest

IO = Path(__file__).resolve().parents[2] / "tme" / "io"
MODULES = sorted(IO.rglob("*.py"))


def _imported_roots(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_io_does_not_import_jax(path):
    assert "jax" not in set(_imported_roots(path))
