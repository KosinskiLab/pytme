"""
Template, target, masks and rotation shared by the score contract tests.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
import numpy as np
from jax import Array

from tme._testing.fixtures import blob_template
from tme.core.evaluate import evaluator, spatial
from tme.core.evaluate.frame import anchor_offset, transform_target
from tme.core.fourier import inverse_scale, rfftn_at
from tme.core.types import Specimen

BOX = 12
TARGET = 32


def _template(ndim: int) -> Array:
    """Far enough from centrosymmetric for reversal to be observable."""
    return jnp.asarray(blob_template(BOX, seed=3, ndim=ndim))


def _target(ndim: int) -> Array:
    """Dense, so no compared lag nearly cancels."""
    field = blob_template(TARGET, n_blobs=300, sigma=2.0, seed=5, ndim=ndim)
    rng = np.random.default_rng(5)
    noise = rng.normal(scale=0.1 * field.std(), size=field.shape)
    return jnp.asarray(field + noise, dtype=jnp.float32)


def rotation(ndim: int, tilted: bool) -> Array:
    """Fixes no voxel of the template."""
    if not tilted:
        return jnp.eye(ndim)
    angle = 0.37
    out = np.eye(ndim)
    out[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    return jnp.asarray(out, dtype=jnp.float32)


def _template_mask(ndim: int) -> Array:
    """Off center, so an unreversed mask misaligns."""
    center = np.full(ndim, (BOX - 1) / 2)
    center[0] += 1.5
    radius = jnp.linalg.norm(
        jnp.indices((BOX,) * ndim) - center.reshape((ndim,) + (1,) * ndim), axis=0
    )
    return jnp.clip(4.5 - radius, 0.0, 1.0)


def _target_mask(ndim: int) -> Array:
    """Binary because Padfield's algebra assumes it."""
    radius = jnp.linalg.norm(jnp.indices((TARGET,) * ndim) - (TARGET - 1) / 2, axis=0)
    return (radius <= 0.375 * TARGET).astype(jnp.float32)


def _score_in_box(ms, spec: Specimen, geom, target, target_mask, rotation, order, at):
    ev = evaluator(ms)
    offset = anchor_offset(geom)
    pad, shape = ev.patch_shape(spec.data.shape, 1)
    origin = tuple(t - a - p for t, a, p in zip(at, offset, pad))
    cut = tuple(slice(0, n) for n in shape)
    axes = tuple(range(target.ndim))

    def patch(x):
        return jnp.roll(x, tuple(-o for o in origin), axes)[cut]

    template = ev.prepare_template(spec, ms)
    particle = ev.prepare_patch(
        patch(target),
        ms,
        offset,
        mask_patch=patch(target_mask),
        template=template,
    )
    local = jnp.asarray([a + p for a, p in zip(offset, pad)], float)
    return ev.score_at(particle, template, rotation, local, ms, order)


def prepared_target(target, ms, geom, *, target_mask=None, target_filter=None):
    data, _ = transform_target(
        target,
        (),
        geom,
        target_mask=target_mask,
        target_filter=target_filter,
    )
    return data


def score_at_target(
    target, spec, pose, ms, geom, order, *, target_mask=None, target_filter=None
):
    data = prepared_target(
        target, ms, geom, target_mask=target_mask, target_filter=target_filter
    )
    shape = tuple(int(s) for s in data.shape)
    scale = inverse_scale(shape)
    whole = spatial.PoseTarget(
        ft=rfftn_at(data, shape) * scale,
        mask_ft=None if target_mask is None else rfftn_at(target_mask, shape) * scale,
        shape=shape,
        anchor_offset=anchor_offset(geom),
    )
    template = spatial.prepare_template(spec, ms)
    return spatial.score_at(whole, template, pose.rotation, pose.translation, ms, order)
