"""
Tests for the score registry and its spatial and spectral scores.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.fixtures import named_score, spatial_scores
from tme.core.scores import SpectralMoments
from tme.core.types import MaskPolicy, Specimen


def test_pairing_indices_are_in_range():
    for name in spatial_scores():
        ms = named_score(name)
        for k, j in ms.pairing:
            assert 0 <= k < len(ms.template_terms), name
            assert 0 <= j < len(ms.target_terms), name


@pytest.mark.parametrize(
    "name,policy",
    [
        ("FLCSphericalMask", MaskPolicy.STATIC),
        ("FLC", MaskPolicy.ROTATED),
        ("MCC", MaskPolicy.ROTATED),
    ],
)
def test_mask_policy_is_declared_per_score(name, policy):
    assert named_score(name).mask_policy is policy


def _specimen(seed: int = 0, shape=(8, 8, 8)):
    data = jnp.asarray(np.random.default_rng(seed).normal(size=shape)) + 5.0
    mask = jnp.zeros(shape).at[2:6, 2:6, 2:6].set(1.0)
    return Specimen(data=data, mask=mask), jnp.sum(mask)


def test_mcc_spec_exposes_overlap_threshold():
    from tme.core.scores import _mcc_spec

    n_obs = jnp.asarray(10.0)
    moments = tuple(jnp.asarray(v) for v in (1.0, 1.0, 0.5, 1.0, 4.0, 1.0))

    lenient = named_score("MCC").response(moments, n_obs)
    strict = _mcc_spec(overlap_ratio=0.5).response(moments, n_obs)

    assert float(lenient) != 0.0
    assert float(strict) == 0.0


def test_gcc_guards_a_zero_denominator():
    m = SpectralMoments(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
    assert jnp.isfinite(named_score("GCC").response(m))


@pytest.mark.parametrize("moments", [(0.0, 2.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0)])
def test_gcc_empty_window_has_finite_gradient(moments):
    grads = jax.grad(named_score("GCC").response)(
        SpectralMoments(*(jnp.asarray(x) for x in moments))
    )
    assert all(jnp.isfinite(g) for g in grads)


def test_likelihood_is_negative_half_squared_difference():
    m = SpectralMoments(jnp.asarray(3.0), jnp.asarray(4.0), jnp.asarray(10.0))
    assert float(named_score("Likelihood").response(m)) == pytest.approx(
        -0.5 * (10 - 6 + 4)
    )


@pytest.mark.parametrize("name", ["Likelihood", "GCC"])
def test_mask_report_accepts_spectral_score(name):
    from tme.cli import _common as cli

    assert cli.mask_states(name, True, True) == (
        "provided",
        "provided, ignored by score",
    )


def test_mcc_is_the_weighted_correlation_under_soft_masks():
    from tme.core.geometry import Geometry
    from tme.core.match import match_single
    from tme.core.reducer import max_over_rotations

    rng = np.random.default_rng(3)
    box, n = 8, 24
    template = rng.normal(size=(box,) * 3).astype(np.float32)
    radius = np.linalg.norm(np.indices((box,) * 3) - box // 2, axis=0)
    mask = np.clip((3.5 - radius) / 2.0, 0, 1).astype(np.float32)
    target = rng.normal(size=(n,) * 3).astype(np.float32)
    radius = np.linalg.norm(np.indices((n,) * 3) - n / 2, axis=0)
    target_mask = np.clip((9 - radius) / 3.0, 0, 1).astype(np.float32)

    geom = Geometry.build(target.shape, template.shape)
    scores = match_single(
        jnp.asarray(target),
        jnp.asarray(template),
        jnp.asarray(mask),
        jnp.eye(3)[None],
        None,
        named_score("MCC"),
        max_over_rotations(geom),
        geom,
        1,
        target_mask=jnp.asarray(target_mask),
    ).score

    for position in [(8, 9, 10), (12, 12, 12), (10, 14, 9)]:
        window = tuple(slice(p - a, p - a + box) for p, a in zip(position, geom.anchor))
        f, g = target[window].astype(float), template.astype(float)
        w = target_mask[window] * mask
        f, g = f - (w * f).sum() / w.sum(), g - (w * g).sum() / w.sum()
        want = (w * f * g).sum() / np.sqrt((w * f * f).sum() * (w * g * g).sum())
        assert float(scores[position]) == pytest.approx(want, abs=1e-5)
