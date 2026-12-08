"""
The rotation loop, a scan over batches of rotations.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import replace
from functools import partial, reduce
from typing import Any

import jax.numpy as jnp
from jax import Array, lax

from .evaluate import evaluator, spatial, spectral
from .geometry import Geometry
from .reducer.base import Reducer
from .scores import Score

__all__ = ["fold_rotations"]


def fold_rotations(
    target: spatial.MapTarget | spectral.MapTarget,
    template: spatial.Template | spectral.Template,
    rotations: Array,
    ms: Score,
    reducer: Reducer,
    geom: Geometry,
    interp_order: int,
    rotation_batch: int = 1,
    background: spatial.Template | spectral.Template | None = None,
    rotation_offset: Array | int = 0,
):
    """
    Reduce the ``score_map`` of the evaluator of ``ms`` over every rotation.

    Parameters
    ----------
    target : spatial.MapTarget or spectral.MapTarget
        Prepared target from the evaluator's ``prepare_map`` for the same ``ms``.
    template : Specimen or :class:`~tme.core.evaluate.spectral.Template`
        Prepared template from the evaluator's ``prepare_template``.
    rotations : Array
        Rotations to score, ``(n, ndim, ndim)``.
    ms : Score
        Score declaration.
    reducer : Reducer
        Fold the score volumes are absorbed into.
    geom : Geometry
        Geometry the scores are computed at.
    interp_order : int
        Spline order the rotation samples at.
    rotation_batch : int, default 1
        Most rotations scored per step. A remainder is scored in a last, smaller step.
    background : Specimen or :class:`~tme.core.evaluate.spectral.Template`, optional
        Phase-scrambled null prepared like ``template``. Its maximum over rotations is
        passed to :attr:`~tme.core.reducer.base.Reducer.finalize`.
    rotation_offset : Array or int, default 0
        Index of the first of ``rotations`` in the full rotation table, see
        :func:`~tme.runtime.plan.pose_slices`.

    Returns
    -------
    State
        Finalized reducer state, background corrected if ``background`` is given.

    Raises
    ------
    ValueError
        If ``rotation_batch`` is below one, or a ``background`` is given for a reducer
        that is not pointwise.
    """
    if background is not None and not reducer.pointwise:
        raise ValueError("A background needs a pointwise reducer.")

    rotation_batch = int(rotation_batch)
    if rotation_batch < 1:
        raise ValueError(f"rotation_batch must be at least one, got {rotation_batch}.")

    n = int(rotations.shape[0])
    limit = max(1, min(rotation_batch, n))

    # Check smaller batch that divides without remainder to save one compile.
    k = next((d for d in range(limit, limit // 2, -1) if n % d == 0), limit)
    full = n - n % k

    def batches(x: Array) -> Array:
        return x[:full].reshape(full // k, k, *x.shape[1:])

    # A positive scale does not change the best rotation, so it is applied once.
    scale, update = None, reducer.update
    if reducer.pointwise and target.scale is not None:
        scale, target = target.scale, replace(target, scale=None)
        update = partial(reducer.update, scale=scale)

    def step(carry: Any, item: tuple[Array, Array]):
        chunk, ids = item
        fields = evaluator(ms).score_map(
            target, template, chunk, ms, geom, interp_order, background=background
        )
        if background is None:
            return update(carry, fields, chunk, ids), None

        # The null is reduced unconstrained, whatever the reducer keeps.
        (state, null), (scores, bg_scores) = carry, fields
        null = reduce(jnp.maximum, bg_scores, null)
        return (update(state, scores, chunk, ids), null), None

    init = reducer.init()
    index = jnp.arange(n, dtype=jnp.int32) + jnp.asarray(rotation_offset, jnp.int32)
    if background is not None:
        init = (init, jnp.full(geom.target_shape, -jnp.inf))
    state, _ = lax.scan(step, init, (batches(rotations), batches(index)))

    if full < n:
        state, _ = step(state, (rotations[full:], index[full:]))

    if not reducer.pointwise:
        return reducer.finalize(state)

    null = None
    if background is not None:
        state, null = state
        null = null if scale is None else null * scale
    return reducer.finalize(state, scale, null)
