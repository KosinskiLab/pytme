"""
Jitted matching of a template against a target over a set of rotations.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence
from dataclasses import replace
from functools import partial

import jax
from jax import Array

from .evaluate import evaluator
from .geometry import Geometry
from .loop import fold_rotations
from .reducer.base import Reducer
from .scores import Score
from .types import Specimen

__all__ = ["build", "match_single"]


@partial(
    jax.jit,
    static_argnames=("ms", "reducer", "geom", "interp_order", "rotation_batch"),
)
def match_single(
    target: Array,
    template: Array,
    mask: Array | None,
    rotations: Array,
    template_filter: Array | None,
    ms: Score,
    reducer: Reducer,
    geom: Geometry,
    interp_order: int,
    *,
    rotation_batch: int = 1,
    target_mask: Array | None = None,
    target_filter: Array | None = None,
    background: Array | None = None,
    rotation_offset: Array | int = 0,
):
    """
    Match one template against one target over every supplied rotation.

    ``ms`` and ``reducer`` hash by the identity of their callables, so pass the
    same objects across calls to reuse the compilation. The reducer factories
    memoise on their arguments, except on array arguments
    (:func:`~tme.core.reducer.aggregation.constrained` and
    :func:`~tme.core.reducer.peaks.recursive_masking_peaks`).

    Parameters
    ----------
    target : Array
        Target density of shape ``geom.target_shape``, padded by
        :func:`~tme.core.geometry.target_padding` when ``geom.pad_target``.
    template : Array
        Template density of shape ``geom.template_shape``.
    mask : Array, optional
        Template mask, shaped like ``template``.
    rotations : Array
        Rotation matrices of shape ``(n, ndim, ndim)``.
    template_filter : Array, optional
        Fourier filter applied to each rotated template.
    ms : Score
        Score declaration.
    reducer : Reducer
        Reducer that accumulates the score volumes.
    geom : Geometry
        Geometry the scores are computed at.
    interp_order : int
        Spline order the rotation samples at.
    rotation_batch : int
        Most rotations scored per step. A remainder is scored in a last, smaller step.
    target_mask : Array, optional
        Mask over the target, shaped like ``target``, used by scores that need it.
    target_filter : Array, optional
        Fourier filter applied to the target, over ``geom.rfft_shape``.
    background : Array, optional
        Phase-scrambled null shaped like ``template``. Prepared
        and scored like the template, with its mask and filter, to correct the
        state; see :func:`~tme.core.background.scramble_phases`.
    rotation_offset : Array or int
        Index of the first rotation in the caller's rotation table, non-zero when
        a device receives a slice. See :func:`~tme.core.loop.fold_rotations`.

    Returns
    -------
    object
        Finalized reducer state.
    """
    ev = evaluator(ms)
    spec = Specimen(data=template, mask=mask, filter=template_filter)
    prepared_template = ev.prepare_template(spec, ms)
    prepared = ev.prepare_map(
        target,
        ms,
        geom,
        target_mask=target_mask,
        target_filter=target_filter,
        template=prepared_template,
    )

    null = None
    if background is not None:
        null = ev.prepare_template(replace(spec, data=background), ms)

    return fold_rotations(
        prepared,
        prepared_template,
        rotations,
        ms,
        reducer,
        geom,
        interp_order,
        rotation_batch,
        background=null,
        rotation_offset=rotation_offset,
    )


@partial(
    jax.jit,
    static_argnames=(
        "ms",
        "reducer",
        "geom",
        "interp_order",
        "rotation_batch",
        "batch",
    ),
)
def _matched(
    target: Array,
    template: Array,
    mask: Array | None,
    rotations: Array,
    template_filter: Array | None = None,
    target_mask: Array | None = None,
    target_filter: Array | None = None,
    background: Array | None = None,
    *,
    ms: Score,
    reducer: Reducer,
    geom: Geometry,
    interp_order: int,
    rotation_batch: int,
    batch: tuple[str, ...] = (),
    rotation_offset: Array | int = 0,
):
    """
    Compiled entry point, optionally vmapped, reached through :func:`build`.

    Parameters
    ----------
    target : Array
        Target density of shape ``geom.target_shape``, or a batch of them, padded by
        :func:`~tme.core.geometry.target_padding` when ``geom.pad_target``.
    template : Array
        Template density.
    mask : Array, optional
        Template mask, batched with ``template``.
    rotations : Array
        Rotation matrices of shape ``(n, ndim, ndim)``, shared across target and
        template batches.
    template_filter : Array, optional
        Fourier filter applied to each rotated template.
    target_mask : Array, optional
        Mask over the target, batched with ``target``.
    target_filter : Array, optional
        Fourier filter applied to the target, at the geometry's transform size.
    background : Array, optional
        Phase-scrambled null, batched with ``template``.
    ms : Score
        Score declaration.
    reducer : Reducer
        Reducer that accumulates the score volumes.
    geom : Geometry
        Geometry the scores are computed at.
    interp_order : int
        Spline order the rotation samples at.
    rotation_batch : int
        Most rotations scored per step. A remainder is scored in a last, smaller step.
    batch : tuple of str
        Which of ``"target"`` and ``"template"`` have a leading batch axis.
    rotation_offset : Array or int
        Index of the first rotation in the caller's rotation table, non-zero when
        a device receives a slice. See :func:`~tme.core.loop.fold_rotations`.

    Returns
    -------
    object
        Finalized reducer state, with one leading axis per batched argument.

    Raises
    ------
    ValueError
        If ``batch`` names anything other than ``"target"`` or ``"template"``.
    """
    # Which of fn's arrays travel with a batched target and which with a batched template.
    axes = {
        "target": (0, None, None, None, None, 0, None, None),
        "template": (None, 0, 0, None, None, None, None, 0),
    }
    unknown = set(batch) - set(axes)
    if unknown:
        raise ValueError(f"Cannot batch over {sorted(unknown)}.")

    # vmap's in_axes only reach positional arguments, so every array is one here.
    def fn(
        target: Array,
        template: Array,
        mask: Array | None,
        rotations: Array,
        template_filter: Array | None,
        target_mask: Array | None,
        target_filter: Array | None,
        background: Array | None,
    ):
        return match_single(
            target,
            template,
            mask,
            rotations,
            template_filter,
            ms,
            reducer,
            geom,
            interp_order,
            rotation_batch=rotation_batch,
            target_mask=target_mask,
            target_filter=target_filter,
            background=background,
            rotation_offset=rotation_offset,
        )

    # Apply template first so the target ends up outermost.
    for name in ("template", "target"):
        if name in batch:
            fn = jax.vmap(fn, in_axes=axes[name])

    return fn(
        target,
        template,
        mask,
        rotations,
        template_filter,
        target_mask,
        target_filter,
        background,
    )


def build(
    ms: Score,
    reducer: Reducer,
    geom: Geometry,
    interp_order: int,
    *,
    rotation_batch: int = 1,
    batch: Sequence[str] = (),
):
    """
    Bind the static half of :func:`~tme.core.match.match_single`, leaving a callable over the arrays.

    Static arguments must be the same objects across calls to reuse the
    compilation, so build the reducer and call this once per bucket; see
    ``cached_factory``.

    Parameters
    ----------
    ms : Score
        Score declaration.
    reducer : Reducer
        Reducer that accumulates the score volumes.
    geom : Geometry
        Geometry the scores are computed at.
    interp_order : int
        Spline order the rotation samples at.
    rotation_batch : int
        Most rotations scored per step. A remainder is scored in a last, smaller step.
    batch : sequence of str
        Which of ``"target"`` and ``"template"`` have a leading batch axis.

    Returns
    -------
    callable
        ``(target, template, mask, rotations, template_filter, target_mask,
        target_filter, background)`` with the trailing four optional, plus a
        keyword ``rotation_offset``.
    """
    return partial(
        _matched,
        ms=ms,
        reducer=reducer,
        geom=geom,
        interp_order=interp_order,
        rotation_batch=rotation_batch,
        batch=tuple(batch),
    )
