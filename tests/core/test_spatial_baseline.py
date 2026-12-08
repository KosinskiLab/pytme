"""
Compare spatial scores and poses against the pre-evaluator baseline.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "tests" / "data" / "spatial_baseline"
SCRIPT = "import sys; sys.path.insert(0, 'tests/data/spatial_baseline'); import generate; generate.main({out!r})"
# Float32 results vary across JAX versions and CPU architectures.
# The MCC match map differed from the baseline by about 3.4e-5 on x86.
TOLERANCE = 5e-5


def _relative(a, b):
    return np.abs(a - b) / max(np.abs(b).max(), 1e-12)


def _assert_indices_select_score(
    indices: np.ndarray, scores: np.ndarray, rotation_scores: np.ndarray
):
    assert np.issubdtype(indices.dtype, np.integer)
    assert np.all((indices >= 0) & (indices < len(rotation_scores)))
    selected = np.take_along_axis(rotation_scores, indices[None], axis=0)[0]
    assert _relative(selected, scores).max() < TOLERANCE


@pytest.mark.parametrize("index", [-1, 1, 123456])
def test_invalid_rotation_indices_rejected(index: int):
    rotations = np.asarray([[1.0, 2.0], [0.0, 0.0]])
    with pytest.raises(AssertionError):
        _assert_indices_select_score(np.full(2, index), rotations[0], rotations)


def test_tied_rotations_accepted():
    rotations = np.asarray([[1.0, 2.0], [1.0, 0.0]])
    _assert_indices_select_score(np.asarray([1, 0]), rotations[0], rotations)


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    out = tmp_path_factory.mktemp("spatial_baseline")
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "PYTME_NO_COMPILE": "1",
        "PYTME_CACHE_DIR": str(tmp_path_factory.mktemp("cache")),
    }
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(out=str(out))],
        env=env,
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert run.returncode == 0, run.stderr
    return out


@pytest.mark.slow
@pytest.mark.skipif(
    "XLA_FLAGS" in os.environ, reason="baseline recorded without XLA_FLAGS"
)
def test_spatial_scores_match_baseline(fresh):
    got = np.load(fresh / "outputs.npz")
    stored = np.load(BASELINE / "outputs.npz")
    for key in stored.files:
        if key.endswith("index"):
            _assert_indices_select_score(
                got[key],
                got[key.replace("index", "score")],
                got[key.replace("index", "rotation_scores")],
            )
        elif key.endswith("keep"):
            assert np.array_equal(got[key], stored[key]), key
        else:
            error = _relative(got[key], stored[key]).max()
            assert error < TOLERANCE, f"{key}: normalized error {error:.3g}"
