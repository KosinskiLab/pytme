"""
Fixtures shared across the test suite.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def cli_compilation_cache(tmp_path_factory):
    # Isolate from the user's cache, but reuse compilations across CLI tests.
    path = tmp_path_factory.getbasetemp() / "cli-compilation-cache"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTME_CACHE_DIR", str(path))
        yield path


@pytest.fixture(scope="module")
def pytme(cli_compilation_cache):
    def run(*argv, cwd, env=None):
        inherited = ["PYTME_NO_COMPILE"]
        if sys.platform == "win32":
            inherited.extend(("PATH", "SystemRoot", "TEMP", "TMP"))
        return subprocess.run(
            [sys.executable, "-m", "tme.cli.main", *argv],
            capture_output=True,
            encoding="utf-8",
            cwd=str(cwd),
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(cwd),
                "PYTHONIOENCODING": "utf-8",
                "PYTME_CACHE_DIR": str(cli_compilation_cache),
                **{name: os.environ[name] for name in inherited if name in os.environ},
                **(env or {}),
            },
        )

    return run


@pytest.fixture
def refinement_kernel(monkeypatch):
    import numpy as np

    from tme.core.types import Poses
    from tme.runtime import refine

    calls = []

    def kernel(patches, spec, poses, *args, **kwargs):
        calls.append(dict(patches=patches, spec=spec, poses=poses, kwargs=kwargs))
        translations = np.asarray(poses.translation)
        # Distinct outputs expose misplaced chunks without running an optimizer.
        out = Poses(rotation=poses.rotation, translation=translations * 1.01)
        return out, translations.sum(axis=1), np.ones(len(translations), bool)

    monkeypatch.setattr(refine, "_refine_chunk", kernel)
    return calls
