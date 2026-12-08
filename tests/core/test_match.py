"""
Tests for ``match_single``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
import numpy as np
import pytest
from _contract import (
    _score_in_box,
    _target,
    _target_mask,
    _template,
    _template_mask,
    score_at_target,
)
from _contract import (
    rotation as make_rotation,
)
from scipy.spatial.transform import Rotation

from tme._testing.fixtures import spatial_scores
from tme.core.geometry import Geometry
from tme.core.match import match_single
from tme.core.reducer import max_over_rotations
from tme.core.registry import SCORES
from tme.core.types import Poses, Specimen

BOX = 12
TARGET = 32
NDIM = 3
RTOL, ATOL = 1e-4, 1e-5

ROTATION_BATCH = 1
# Order one keeps the two orders of rotating and reversing within the tolerance.
ORDER = 1

# Each keeps the patch inside the target, since the correlation wraps unpadded.
TRANSLATIONS = ((4, 6, 9), (11, 3, 7), (15, 12, 10))

BOXED = ((9, 13, 15), (14, 9, 11), (21, 16, 13))


def _rotations(rotations):
    return jnp.asarray(rotations, jnp.float32)


def _match(name: str):
    template, target, ms = _template(NDIM), _target(NDIM), SCORES[name]
    mask, target_mask = _template_mask(NDIM), _target_mask(NDIM)
    rotation = make_rotation(NDIM, tilted=True)
    geom = Geometry.build(target.shape, template.shape)

    state = match_single(
        target,
        template,
        mask,
        _rotations(rotation[None]),
        None,
        ms=ms,
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
        target_mask=target_mask,
    )
    return state, template, mask, target, target_mask, ms, geom, rotation


@pytest.mark.parametrize("name", spatial_scores())
def test_match_single_matches_score_at(name: str):
    state, template, mask, target, target_mask, ms, geom, rotation = _match(name)
    spec = Specimen(data=template, mask=mask)

    reference = []
    for translation in TRANSLATIONS:
        pose = Poses(rotation=rotation, translation=jnp.asarray(translation, float))
        point = score_at_target(
            target, spec, pose, ms, geom, ORDER, target_mask=target_mask
        )
        got = state.score[tuple(int(x) for x in translation)]
        assert jnp.allclose(point, got, rtol=RTOL, atol=ATOL), (
            translation,
            float(point),
            float(got),
        )
        reference.append(float(point))

    # A score constant over the three lags agrees with anything.
    assert np.ptp(reference) > ATOL


@pytest.mark.parametrize("name", sorted(SCORES))
def test_match_single_agrees_with_score_at(name: str):
    state, template, mask, target, target_mask, ms, geom, rotation = _match(name)
    spec = Specimen(data=template, mask=mask)

    reference = []
    for translation in BOXED:
        point = _score_in_box(
            ms, spec, geom, target, target_mask, rotation, ORDER, translation
        )
        got = state.score[tuple(int(x) for x in translation)]
        assert jnp.allclose(point, got, rtol=RTOL, atol=ATOL), (
            translation,
            float(point),
            float(got),
        )
        reference.append(float(point))
    assert np.ptp(reference) > ATOL


def test_planted_particle_offset_recovered():
    template = _template(NDIM)
    offset = (7, 13, 4)

    rng = np.random.default_rng(11)
    target = rng.normal(scale=0.5 * float(jnp.std(template)), size=(TARGET,) * NDIM)
    target[tuple(slice(o, o + BOX) for o in offset)] += np.asarray(template)
    target = jnp.asarray(target, jnp.float32)

    geom = Geometry.build(target.shape, template.shape)
    radius = jnp.linalg.norm(jnp.indices((BOX,) * NDIM) - (BOX - 1) / 2, axis=0)
    mask = (radius <= 0.45 * (BOX - 1)).astype(jnp.float32)

    rotations = np.concatenate(
        [Rotation.random(3, random_state=0).as_matrix(), np.eye(NDIM)[None]]
    )
    state = match_single(
        target,
        template,
        mask,
        _rotations(rotations),
        None,
        ms=SCORES["FLC"],
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
    )

    peak = np.unravel_index(int(jnp.argmax(state.score)), state.score.shape)
    lag = tuple(a - c for a, c in zip(geom.anchor, geom.crop_start))
    assert peak == tuple(int(x) + o for x, o in zip(offset, lag))
    assert int(state.index[peak]) == len(rotations) - 1
