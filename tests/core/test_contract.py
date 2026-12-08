"""
Tests that ``score_at`` agrees with ``score_map`` at the derived lag.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import replace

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

from tme._testing.fixtures import spatial_scores
from tme._testing.invariants import assert_asymmetric_under_reversal
from tme.core.evaluate import evaluator
from tme.core.evaluate.spatial import prepare_map, prepare_template, score_map
from tme.core.geometry import Geometry
from tme.core.registry import SCORES
from tme.core.types import Poses, Specimen

RTOL, ATOL = 1e-4, 1e-5

# Inside the target, where the unpadded correlation does not wrap.
TRANSLATIONS = ((4, 6, 9), (11, 3, 7), (15, 12, 10))

BOXED = ((9, 13, 15), (14, 9, 11), (21, 16, 13))


def _translations(ndim: int, table=TRANSLATIONS) -> tuple[tuple[int, ...], ...]:
    return tuple(t[:ndim] for t in table)


def _spec(ndim: int) -> Specimen:
    return Specimen(data=_template(ndim), mask=_template_mask(ndim))


def _geometry(ndim: int) -> Geometry:
    return Geometry.build(_target(ndim).shape, _template(ndim).shape, pad_target=False)


def _setup(name: str, ndim: int, tilted: bool):
    geom = _geometry(ndim)

    # Order one keeps rotate-then-reverse and reverse-then-rotate within tolerance.
    order = 1
    ms = SCORES[name]
    return _spec(ndim), ms, geom, order, make_rotation(ndim, tilted)


@pytest.mark.parametrize("ndim", (2, 3))
def test_template_is_asymmetric(ndim: int):
    assert_asymmetric_under_reversal(_template(ndim))


@pytest.mark.parametrize("ndim", (2, 3))
def test_template_mask_is_asymmetric(ndim: int):
    assert_asymmetric_under_reversal(_template_mask(ndim))


@pytest.mark.parametrize("tilted", (False, True))
@pytest.mark.parametrize("ndim", (2, 3))
@pytest.mark.parametrize("name", spatial_scores())
def test_score_at_matches_score_map_lag(name: str, ndim: int, tilted: bool):
    spec, ms, geom, order, rotation = _setup(name, ndim, tilted)
    target, mask = _target(ndim), _target_mask(ndim)
    reversed_spec = prepare_template(spec, ms)
    ctx = prepare_map(target, ms, geom, target_mask=mask, template=reversed_spec)
    dense = score_map(ctx, reversed_spec, rotation, ms, geom, order)

    reference = []
    for translation in _translations(ndim):
        pose = Poses(rotation=rotation, translation=jnp.asarray(translation, float))
        point = score_at_target(target, spec, pose, ms, geom, order, target_mask=mask)
        dense_at = dense[tuple(translation)]
        assert jnp.allclose(point, dense_at, rtol=RTOL, atol=ATOL), (
            translation,
            float(point),
            float(dense_at),
        )
        reference.append(float(dense_at))

    # A score constant over the three lags would agree with anything.
    assert np.ptp(reference) > ATOL

    batch = Poses(
        rotation=rotation, translation=jnp.asarray(_translations(ndim), float)
    )
    points = score_at_target(target, spec, batch, ms, geom, order, target_mask=mask)
    assert jnp.allclose(points, jnp.asarray(reference), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("tilted", (False, True))
@pytest.mark.parametrize("ndim", (2, 3))
@pytest.mark.parametrize("name", sorted(SCORES))
def test_evaluator_box_matches_score_map(name: str, ndim: int, tilted: bool):
    ms, geom, spec = SCORES[name], _geometry(ndim), _spec(ndim)
    ev = evaluator(ms)
    rotation, order = make_rotation(ndim, tilted), 1
    template = ev.prepare_template(spec, ms)
    ctx = ev.prepare_map(
        _target(ndim), ms, geom, target_mask=_target_mask(ndim), template=template
    )
    dense = ev.score_map(ctx, template, rotation, ms, geom, order)

    reference = []
    for translation in _translations(ndim, BOXED):
        point = _score_in_box(
            ms,
            spec,
            geom,
            _target(ndim),
            _target_mask(ndim),
            rotation,
            order,
            translation,
        )
        dense_at = dense[tuple(translation)]
        assert jnp.allclose(point, dense_at, rtol=RTOL, atol=ATOL), (
            translation,
            float(point),
            float(dense_at),
        )
        reference.append(float(dense_at))
    assert np.ptp(reference) > ATOL


@pytest.mark.parametrize("name", sorted(SCORES))
def test_batched_translations_match_individual(name: str):
    ms, spec = SCORES[name], _spec(3)
    ev = evaluator(ms)
    template = ev.prepare_template(spec, ms)
    _, shape = ev.patch_shape(spec.data.shape, 1, margin=4)
    cut = tuple(slice(5, 5 + n) for n in shape)
    particle = ev.prepare_patch(
        _target(3)[cut],
        ms,
        (0,) * 3,
        mask_patch=_target_mask(3)[cut],
        template=template,
    )
    rotation = make_rotation(3, True)
    translations = jnp.asarray([[0.3, 1.6, 0.8], [1.2, 0.4, 1.7], [0.9, 1.1, 0.2]])

    batched = ev.score_at(particle, template, rotation, translations, ms, 1)
    single = jnp.stack(
        [ev.score_at(particle, template, rotation, t, ms, 1) for t in translations]
    )
    assert batched.shape == (3,)
    assert jnp.allclose(batched, single, rtol=1e-5, atol=1e-5 * jnp.abs(single).max())


@pytest.mark.parametrize("ndim", (2, 3))
def test_mcc_comparison_is_unsaturated(ndim: int):
    spec, ms, geom, order, rotation = _setup("MCC", ndim, False)
    target, mask = _target(ndim), _target_mask(ndim)
    for translation in _translations(ndim):
        pose = Poses(rotation=rotation, translation=jnp.asarray(translation, float))
        point = score_at_target(target, spec, pose, ms, geom, order, target_mask=mask)
        assert abs(float(point)) < 0.99


@pytest.mark.parametrize("background", [False, True], ids=["plain", "background"])
@pytest.mark.parametrize("name", sorted(SCORES))
def test_score_map_batch_stacks_single_rotations(name: str, background: bool):
    ms, geom, spec = SCORES[name], _geometry(3), _spec(3)
    ev = evaluator(ms)
    template = ev.prepare_template(spec, ms)
    null = None
    if background:
        null = ev.prepare_template(replace(spec, data=spec.data[::-1]), ms)
    ctx = ev.prepare_map(
        _target(3), ms, geom, target_mask=_target_mask(3), template=template
    )
    rotations = jnp.stack([make_rotation(3, False), make_rotation(3, True)])

    def scored(rotation):
        out = ev.score_map(ctx, template, rotation, ms, geom, 1, background=null)
        return out if background else (out,)

    single = [scored(r) for r in rotations]
    batch = scored(rotations)

    assert not jnp.allclose(single[0][0], single[1][0], rtol=RTOL, atol=ATOL)
    for i, fields in enumerate(batch):
        stacked = jnp.stack([s[i] for s in single])
        assert jnp.allclose(fields, stacked, rtol=RTOL, atol=ATOL)
