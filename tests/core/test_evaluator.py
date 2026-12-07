"""
Tests for the evaluator lookup, its byte functions and the seams that score through it.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.fixtures import blob_template, named_score
from tme.core.evaluate import evaluator, spatial, spectral
from tme.core.evaluate.frame import anchor_offset
from tme.core.geometry import Geometry
from tme.core.loop import fold_rotations
from tme.core.reducer import max_over_rotations
from tme.core.refine import refine_pose
from tme.core.types import Poses, Specimen
from tme.runtime.refine import patch_origins


def test_spatial_score_dispatch():
    assert evaluator(named_score("CC")) is spatial


def test_spectral_score_dispatch():
    assert evaluator(named_score("GCC")) is spectral


def test_unknown_score_rejected():
    with pytest.raises(TypeError):
        evaluator(object())


@pytest.mark.parametrize("ndim,patch_ndim", [(2, 1), (2, 3), (3, 2), (3, 4)])
def test_spectral_patch_rejects_rank_mismatch(ndim: int, patch_ndim: int):
    ms = named_score("GCC")
    ev = evaluator(ms)
    template = ev.prepare_template(Specimen(data=jnp.ones((4,) * ndim)), ms)
    with pytest.raises(ValueError):
        ev.prepare_patch(
            jnp.ones((4,) * patch_ndim), ms, (0,) * ndim, template=template
        )


@pytest.mark.parametrize("ndim", [2, 3])
def test_spectral_patch_rejects_offset_rank_mismatch(ndim: int):
    ms = named_score("GCC")
    ev = evaluator(ms)
    patch = jnp.ones((4,) * ndim)
    template = ev.prepare_template(Specimen(data=patch), ms)
    with pytest.raises(ValueError):
        ev.prepare_patch(patch, ms, (0,) * (ndim + 1), template=template)


def test_spectral_chunk_bytes_scale_with_batch():
    geom = Geometry.build((64, 60, 56), (16, 14, 12))

    def cb(batch):
        return spectral.chunk_bytes(
            geom, named_score("Likelihood"), rotation_batch=batch
        )

    assert cb(4) - cb(1) == 3 * (cb(2) - cb(1))


def test_cli_import_skips_jax():
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tme.cli._common; print('jax' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False"


def _setup():
    rng = np.random.default_rng(0)
    target = jnp.asarray(rng.normal(size=(24,) * 3), dtype=jnp.float32)
    spec = Specimen(data=jnp.asarray(blob_template(8)), mask=jnp.ones((8,) * 3))
    geom = Geometry.build(target.shape, (8,) * 3)
    return target, spec, geom


def _counting(monkeypatch, member):
    calls = []
    original = getattr(spatial, member)

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(spatial, member, counted)
    return calls


def test_rotation_loop_uses_evaluator(monkeypatch):
    calls = _counting(monkeypatch, "score_map")
    target, spec, geom = _setup()
    prepared_template = spatial.prepare_template(spec, named_score("CC"))
    prepared = spatial.prepare_map(
        target, named_score("CC"), geom, template=prepared_template
    )
    fold_rotations(
        prepared,
        prepared_template,
        jnp.eye(3)[None],
        named_score("CC"),
        max_over_rotations(geom),
        geom,
        1,
    )
    assert calls == [1]


def test_refine_pose_uses_evaluator(monkeypatch):
    calls = _counting(monkeypatch, "score_at")
    target, spec, geom = _setup()
    pose = Poses(jnp.eye(3), jnp.asarray([12.3, 11.6, 12.2]))
    refine_pose(
        target, spec, pose, named_score("FLC"), anchor_offset(geom), 1, 2, steps=1
    )
    assert calls


def test_patch_origins_uses_evaluator_shape(monkeypatch):
    monkeypatch.setattr(
        spatial, "patch_shape", lambda shape, radius: ((3,) * 3, (20,) * 3)
    )
    geom = Geometry.build((40,) * 3, (8,) * 3)
    translations = np.asarray([[12.3, 20.0, 9.6], [25.5, 14.4, 30.1]])
    origins, _, shape = patch_origins(
        translations, geom, (40,) * 3, 2, named_score("FLC")
    )
    corners = np.rint(translations - np.asarray(anchor_offset(geom))).astype(np.int64)
    assert shape == (20, 20, 20)
    np.testing.assert_array_equal(origins, corners - 3)
