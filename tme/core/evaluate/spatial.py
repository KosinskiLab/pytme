"""
Evaluator for spatial scores, which rotate the template in real space.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..fourier import (
    correlate_at,
    correlation_layout,
    inverse_scale,
    irfftn_at,
    phase_ramp,
    rfftn_at,
)
from ..geometry import Geometry, next_fast_len
from ..scores import SpatialScore
from ..transform import render
from ..types import MaskPolicy, Specimen
from .frame import box_corner, crop, template_mask, transform_target
from .trace import reads, unrolled

__all__ = [
    "MapTarget",
    "PoseTarget",
    "Template",
    "chunk_bytes",
    "patch_shape",
    "pose_bytes",
    "prepare_map",
    "prepare_patch",
    "prepare_template",
    "score_at",
    "score_map",
]


Template = Specimen


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MapTarget:
    """
    Target chunk prepared once for all rotations.

    Attributes
    ----------
    terms : tuple of Array
        Transforms of ``ms.target_terms``.
    scale : Array or None
        ``ms.scale`` at every lag (``geom.target_shape``), None without one.
    """

    terms: tuple
    scale: Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PoseTarget:
    """
    Particle patch prepared once for all poses.

    Attributes
    ----------
    ft : Array
        Scaled ``rfftn`` of the patch.
    mask_ft : Array or None
        The same for the target mask, if given.
    shape : tuple of int
        Patch shape.
    anchor_offset : tuple of int
        Offset of a reported position from the box corner.
    """

    ft: Array
    mask_ft: Array | None
    shape: tuple[int, ...] = field(metadata=dict(static=True))
    anchor_offset: tuple[int, ...] = field(metadata=dict(static=True))


def prepare_template(spec: Specimen, ms: SpatialScore) -> Template:
    """
    The template unchanged, since it is rendered at every pose.

    Parameters
    ----------
    spec : Specimen
        Template, its mask and filter.
    ms : SpatialScore
        Score.

    Returns
    -------
    Specimen
    """
    return spec


def _prepare_target(
    target: Array,
    ms: SpatialScore,
    geom: Geometry,
    *,
    target_mask: Array | None = None,
    target_filter: Array | None = None,
) -> MapTarget:
    """Transform the target terms of ``ms``."""
    _, terms = transform_target(
        target,
        ms.target_terms,
        geom,
        target_mask=target_mask,
        target_filter=target_filter,
    )
    return MapTarget(terms=tuple(correlation_layout(t, geom.fast_shape) for t in terms))


@cache
def _uses_template_data(term: Callable, shape: tuple[int, ...]) -> bool:
    """Whether a template term's output depends on ``Specimen.data``."""
    box = jax.ShapeDtypeStruct(shape, jnp.float32)
    n_obs = jax.ShapeDtypeStruct((), jnp.float32)
    return reads(
        lambda data, mask, n: term(Specimen(data=data, mask=mask), n),
        (box, box, n_obs),
        0,
    )


def _uses_data(ms: SpatialScore, shape: tuple[int, ...]) -> tuple[bool, ...]:
    """Whether each template term depends on density."""
    shape = tuple(int(s) for s in shape)
    return tuple(_uses_template_data(term, shape) for term in ms.template_terms)


def _static_pairings(ms: SpatialScore, shape: tuple[int, ...]) -> tuple[int, ...]:
    """A mask-only term under a fixed mask is the same at every pose."""
    if ms.mask_policy is MaskPolicy.ROTATED:
        return ()

    uses = _uses_data(ms, shape)
    return tuple(i for i, (k, _) in enumerate(ms.pairing) if not uses[k])


@cache
def _reads_moments(fn: Callable, n_moments: int) -> tuple[bool, ...]:
    """Which moments ``fn`` reads."""
    scalar = jax.ShapeDtypeStruct((), jnp.float32)
    args = ((scalar,) * n_moments, scalar)
    return tuple(reads(fn, args, i) for i in range(n_moments))


def _scale(
    target: MapTarget, template: Template, ms: SpatialScore, geom: Geometry
) -> Array | None:
    """``ms.scale`` at every lag."""
    if ms.scale is None:
        return None

    used = _reads_moments(ms.scale, len(ms.pairing))
    static = _static_pairings(ms, template.data.shape)
    if any(u and i not in static for i, u in enumerate(used)):
        raise ValueError("The scale reads a moment that changes with the pose.")

    mask = template_mask(template, ms)
    if mask is None:
        mask = jnp.ones_like(template.data)
    fixed = Specimen(data=template.data, mask=mask)

    # A fixed mask also fixes n_obs.
    n_obs = jnp.sum(mask)
    rows = [i for i, u in enumerate(used) if u]
    terms = {
        k: ms.template_terms[k](fixed, n_obs) for k in {ms.pairing[i][0] for i in rows}
    }
    found = _correlate(ms, terms, target, rows, geom.fast_shape)

    scale = ms.scale(tuple(found.get(i) for i in range(len(ms.pairing))), n_obs)
    return crop(jnp.broadcast_to(scale, geom.fast_shape), geom)


def prepare_map(
    target: Array,
    ms: SpatialScore,
    geom: Geometry,
    *,
    target_mask: Array | None = None,
    target_filter: Array | None = None,
    template: Template,
) -> MapTarget:
    """
    Prepare a target chunk for :func:`score_map`.

    Parameters
    ----------
    target : Array
        Target of shape ``geom.target_shape``, padded by
        :func:`~tme.core.geometry.target_padding` when ``geom.pad_target``.
    ms : SpatialScore
        Score.
    geom : Geometry
        Chunk geometry.
    target_mask : Array, optional
        Target mask, for scores that read it.
    target_filter : Array, optional
        Target filter on ``geom.rfft_shape``.
    template : Specimen
        Output of :func:`prepare_template`.

    Returns
    -------
    :class:`~tme.core.evaluate.spatial.MapTarget`
    """
    prepared = _prepare_target(
        target, ms, geom, target_mask=target_mask, target_filter=target_filter
    )
    return replace(prepared, scale=_scale(prepared, template, ms, geom))


def _render_template(
    template: Template,
    rotation: Array,
    ms: SpatialScore,
    interp_order: int,
) -> tuple[Specimen, Array]:
    """Rotate and filter the template, and count its observations."""
    data, mask, n_obs = render(
        template.data,
        template_mask(template, ms),
        rotation,
        template.filter,
        interp_order,
        rotate_mask=ms.mask_policy is MaskPolicy.ROTATED,
    )
    # The filter was applied in render.
    return Specimen(data=data, mask=mask), n_obs


def _moments(
    target: MapTarget,
    rendered: Specimen,
    n_obs: Array,
    ms: SpatialScore,
    geom: Geometry,
    reuse: tuple[Array, ...] | None = None,
) -> tuple[Array, ...]:
    """
    Moments of every pairing at every lag, mask-only terms taken from ``reuse``.

    Moments ``ms.response`` does not read are None.
    """
    uses = (True,) * len(ms.template_terms)
    if reuse is not None:
        uses = _uses_data(ms, rendered.data.shape)

    read = _reads_moments(ms.response, len(ms.pairing))
    rows = [i for i, (k, _) in enumerate(ms.pairing) if read[i] and uses[k]]
    terms = {
        k: ms.template_terms[k](rendered, n_obs)
        for k in sorted({ms.pairing[i][0] for i in rows})
    }
    found = _correlate(ms, terms, target, rows, geom.fast_shape)
    return tuple(
        found[i] if i in found else reuse[i] if read[i] else None
        for i in range(len(ms.pairing))
    )


def _correlate(
    ms: SpatialScore,
    terms: dict[int, Array],
    target: MapTarget,
    rows: list[int],
    shape: tuple[int, ...],
) -> dict[int, Array]:
    """Moments of the pairings in ``rows``, each template term transformed once."""
    found = {}
    for k, term in terms.items():
        group = [i for i in rows if ms.pairing[i][0] == k]
        spectra = [target.terms[ms.pairing[i][1]] for i in group]
        found.update(zip(group, correlate_at(term, spectra, shape)))
    return found


def _rendered(
    template: Template,
    background: Template | None,
    ms: SpatialScore,
    interp_order: int,
    rotation: Array,
) -> tuple[Specimen, Array, Specimen | None]:
    """Render the template, and the null under the template's mask."""
    spec, n_obs = _render_template(template, rotation, ms, interp_order)
    if background is None:
        return spec, n_obs, None

    data, _, _ = render(
        background.data, None, rotation, background.filter, interp_order
    )
    return spec, n_obs, Specimen(data=data, mask=spec.mask)


def _scored(
    target: MapTarget,
    ms: SpatialScore,
    geom: Geometry,
    spec: Specimen,
    n_obs: Array,
    null: Specimen | None,
) -> Array | tuple[Array, Array]:
    """Scores of a rendered template, and of the null if one was rendered."""

    def score(moments: tuple[Array | None, ...]) -> Array:
        out = crop(ms.response(moments, n_obs), geom)
        if target.scale is not None:
            out = out * target.scale
        return out

    found = _moments(target, spec, n_obs, ms, geom)
    if null is None:
        return score(found)

    # Reusing mask-only moments keeps this from being a full pass.
    return score(found), score(_moments(target, null, n_obs, ms, geom, reuse=found))


def score_map(
    target: MapTarget,
    template: Template,
    rotation: Array,
    ms: SpatialScore,
    geom: Geometry,
    interp_order: int,
    *,
    background: Template | None = None,
) -> Array | tuple[Array, Array]:
    """
    Score one or more rotations at every translation.

    Parameters
    ----------
    target : :class:`~tme.core.evaluate.spatial.MapTarget`
        Output of :func:`prepare_map`. With ``scale=None`` the scores are unscaled.
    template : Specimen
        Output of :func:`prepare_template`.
    rotation : Array
        Rotation matrix of shape ``(d, d)`` or ``(k, d, d)``.
    ms : SpatialScore
        Score.
    geom : Geometry
        Chunk geometry.
    interp_order : int
        Spline order of the rotation.
    background : Specimen, optional
        Prepared null, rendered with the template's mask.

    Returns
    -------
    Array
        Scores of shape ``geom.target_shape`` or ``(k, *geom.target_shape)``, and the
        null's if ``background`` is given.
    """
    rendered = partial(_rendered, template, background, ms, interp_order)
    scored = partial(_scored, target, ms, geom)

    rotation = jnp.asarray(rotation)
    if rotation.ndim == 2:
        return scored(*rendered(rotation))
    return unrolled(scored, jax.vmap(rendered)(rotation))


def patch_shape(
    template_shape: tuple[int, ...], search_radius: int, margin: int = 8
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    Padding and patch shape for refinement.

    Parameters
    ----------
    template_shape : tuple of int
        Template box shape.
    search_radius : int
        Maximum translation in voxels.
    margin : int, optional
        Minimum padding in voxels. Defaults to 8.

    Returns
    -------
    tuple
        Padding before the box per axis, and the patch shape at a fast
        transform length.

    Raises
    ------
    ValueError
        If ``search_radius`` is negative or ``margin`` is below one.
    """
    if search_radius < 0:
        raise ValueError("search_radius must not be negative.")
    if margin < 1:
        raise ValueError("margin must be at least one voxel.")

    before = max(search_radius + 1, margin)
    shape = tuple(next_fast_len(t + 2 * before) for t in template_shape)
    return (before,) * len(template_shape), shape


def prepare_patch(
    patch: Array,
    ms: SpatialScore,
    anchor_offset: tuple[int, ...],
    *,
    mask_patch: Array | None = None,
    target_filter: Array | None = None,
    template: Template | None = None,
) -> PoseTarget:
    """
    Prepare a particle patch for :func:`score_at`.

    Parameters
    ----------
    patch : Array
        Particle patch. Poses are in its frame.
    ms : SpatialScore
        Score.
    anchor_offset : tuple of int
        Offset of a reported position from the box corner, see
        :func:`~tme.core.evaluate.frame.anchor_offset`.
    mask_patch : Array, optional
        Target mask over the patch, not filtered.
    target_filter : Array, optional
        Target filter at the patch shape.
    template : Specimen, optional
        Ignored by spatial scores.

    Returns
    -------
    :class:`~tme.core.evaluate.spatial.PoseTarget`
    """
    shape = tuple(int(s) for s in patch.shape)

    ft = rfftn_at(patch, shape)
    if target_filter is not None:
        ft = ft * target_filter

    scale = inverse_scale(shape)
    return PoseTarget(
        ft=ft * scale,
        mask_ft=None if mask_patch is None else rfftn_at(mask_patch, shape) * scale,
        shape=shape,
        anchor_offset=tuple(int(o) for o in anchor_offset),
    )


def score_at(
    target: PoseTarget,
    template: Template,
    rotation: Array,
    translation: Array,
    ms: SpatialScore,
    interp_order: int,
    precision: lax.Precision | lax.DotAlgorithmPreset = lax.Precision.HIGHEST,
) -> Array:
    """
    Score one rotation at one or more translations.

    Parameters
    ----------
    target : :class:`~tme.core.evaluate.spatial.PoseTarget`
        Output of :func:`prepare_patch`.
    template : Specimen
        Output of :func:`prepare_template`.
    rotation : Array
        Rotation matrix of shape ``(d, d)``.
    translation : Array
        Translation of shape ``(d,)`` or ``(n, d)``.
    ms : SpatialScore
        Score.
    interp_order : int
        Spline order of the rotation.
    precision : lax.Precision or lax.DotAlgorithmPreset, optional
        Ignored by spatial scores.

    Returns
    -------
    Array
        Scores of shape ``()`` or ``(n,)``.

    Raises
    ------
    ValueError
        If ``rotation`` has a tilt axis.
    """
    if jnp.ndim(rotation) == 3:
        raise ValueError("Spatial scores do not take a tilt axis on the rotation.")

    rendered, n_obs = _render_template(template, rotation, ms, interp_order)
    fa = tuple(a(rendered, n_obs) for a in ms.template_terms)

    # The patch is cut back to the template box the terms already live in.
    box = tuple(slice(s) for s in template.data.shape)

    def moments(translation: Array) -> tuple[Array, ...]:
        ramp = phase_ramp(target.shape, -box_corner(translation, target.anchor_offset))
        patch = irfftn_at(target.ft * ramp, target.shape)[box]
        mask_patch = None
        if target.mask_ft is not None:
            mask_patch = irfftn_at(target.mask_ft * ramp, target.shape)[box]
        fb = tuple(b(patch, mask_patch) for b in ms.target_terms)
        return tuple(jnp.sum(fa[k] * fb[j]) for k, j in ms.pairing)

    translation = jnp.asarray(translation)
    if translation.ndim > 1:
        moments = jax.vmap(moments)

    found = moments(translation)
    score = ms.response(found, n_obs)
    return score if ms.scale is None else score * ms.scale(found, n_obs)


def _context_bytes(geom: Geometry, ms: SpatialScore) -> int:
    """Bytes a chunk holds outside the rotation loop."""
    rfft = int(np.prod(geom.rfft_shape))
    target = int(np.prod(geom.target_shape))
    return int(len(ms.target_terms) * rfft * 8 + target * 4)


def _rotation_loop_bytes(
    geom: Geometry,
    ms: SpatialScore,
    rotation_batch: int,
    background: bool,
    interp_order: int,
) -> int:
    """Bytes one rotation step holds."""
    rotation_batch = int(rotation_batch)
    if rotation_batch < 1:
        raise ValueError(f"rotation_batch must be at least one, got {rotation_batch}.")

    volume = int(np.prod(geom.fast_shape))
    rfft = int(np.prod(geom.rfft_shape))

    read = _reads_moments(ms.response, len(ms.pairing))
    varying = [k for i, (k, _) in enumerate(ms.pairing) if read[i]]

    # One additional mysterious volume showing up in memory.
    volumes = (len(varying) + 1) * volume * 4
    spectra = (len(set(varying)) + 1) * rfft * 8

    # Template volumes per rotation (measured).
    resample = {0: 6, 1: 13}.get(int(interp_order), 100)
    resample *= int(np.prod(geom.template_shape)) * 4
    renders = 1 + (ms.mask_policy is MaskPolicy.ROTATED)

    # The scale is held for the whole loop.
    resident = 0 if ms.scale is None else int(np.prod(geom.target_shape)) * 4
    if background:
        # The null recomputes only the moments that read the template's data.
        uses = _uses_data(ms, geom.template_shape)
        null = [k for k in varying if uses[k]]
        spectra += (len(set(null)) + 1) * rfft * 8
        volumes += len(null) * volume * 4
        renders += 1

        resident += int(np.prod(geom.target_shape)) * 4
    return int(spectra + rotation_batch * (volumes + renders * resample) + resident)


def chunk_bytes(
    geom: Geometry,
    ms: SpatialScore,
    *,
    rotation_batch: int = 1,
    background: bool = False,
    interp_order: int = 3,
) -> int:
    """
    Device bytes of one target chunk on one worker, without the reducer.

    Parameters
    ----------
    geom : Geometry
        Chunk geometry.
    ms : SpatialScore
        Score.
    rotation_batch : int, optional
        Rotations evaluated together. Defaults to 1.
    background : bool, optional
        Whether a null template is scored alongside. Defaults to False.
    interp_order : int, optional
        Spline order of the rotation. Defaults to 3.

    Returns
    -------
    int

    Raises
    ------
    ValueError
        If ``rotation_batch`` is below one.
    """
    loop = _rotation_loop_bytes(geom, ms, rotation_batch, background, interp_order)
    return _context_bytes(geom, ms) + loop


def pose_bytes(
    patch_shape: tuple[int, ...],
    template_shape: tuple[int, ...],
    interp_order: int,
    filter_shape: tuple[int, ...] | None = None,
) -> int:
    """
    Device bytes of one refinement pose in float32.

    Parameters
    ----------
    patch_shape : tuple of int
        Particle patch shape.
    template_shape : tuple of int
        Template box shape.
    interp_order : int
        Spline order of the rotation.
    filter_shape : tuple of int, optional
        Shape of a per-particle template filter. Its construction peak is not
        counted.

    Returns
    -------
    int
    """
    # Interpolation overhead when running gradients.
    order_scale = {0: 1, 1: 1, 3: 18}

    per_particle = 4 * 32 * (int(np.prod(patch_shape)) + int(np.prod(template_shape)))
    per_particle *= order_scale.get(int(interp_order), max(order_scale.values()))
    if filter_shape is not None:
        per_particle += 4 * int(np.prod(filter_shape))
    return int(per_particle)
