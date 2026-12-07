"""
Conventions and transforms shared by evaluators.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable, Sequence

import jax.numpy as jnp
from jax import Array, lax

from ..fourier import inverse_scale, irfftn_at, pad_to, rfftn_at
from ..geometry import Geometry
from ..scores import Score
from ..types import MaskPolicy, Specimen

__all__ = [
    "anchor_offset",
    "box_corner",
    "crop",
    "template_mask",
    "transform_target",
]


def anchor_offset(geom: Geometry) -> tuple[int, ...]:
    """
    Offset of a reported position from the corner of its template box.

    Parameters
    ----------
    geom : Geometry
        Geometry the position was reported against.

    Returns
    -------
    tuple of int
    """
    return tuple(a - c for a, c in zip(geom.anchor, geom.crop_start))


def box_corner(translation: Array, offset: tuple[int, ...]) -> Array:
    """
    Template box corner of a position in the score volume.

    Parameters
    ----------
    translation : Array
        Position in the score volume.
    offset : tuple of int
        Output of :func:`anchor_offset`.

    Returns
    -------
    Array
    """
    return translation - jnp.asarray(offset, translation.dtype)


def crop(scores: Array, geom: Geometry) -> Array:
    """
    Crop a score volume to the lags it returns.

    Parameters
    ----------
    scores : Array
        Score volume of shape ``geom.fast_shape``.
    geom : Geometry
        Chunk geometry.

    Returns
    -------
    Array
        Score volume (``geom.target_shape``).
    """
    return lax.dynamic_slice(scores, geom.crop_start, geom.target_shape)


def template_mask(spec: Specimen, ms: Score) -> Array | None:
    """
    Mask a score renders with.

    Parameters
    ----------
    spec : Specimen
        Template and its mask.
    ms : Score
        Score declaration, whose mask policy decides.

    Returns
    -------
    Array or None
        The template mask, None for the whole box.
    """
    return None if ms.mask_policy is MaskPolicy.BOX else spec.mask


def transform_target(
    target: Array,
    terms: Sequence[Callable[[Array, Array | None], Array]],
    geom: Geometry,
    *,
    target_mask: Array | None = None,
    target_filter: Array | None = None,
) -> tuple[Array, tuple[Array, ...]]:
    """
    Filter a target and transform each of its terms.

    Parameters
    ----------
    target : Array
        Target of shape ``geom.target_shape``, padded by
        :func:`~tme.core.geometry.target_padding` when ``geom.pad_target``.
    terms : sequence of callable
        ``term(target, target_mask)``, each transformed once.
    geom : Geometry
        Chunk geometry.
    target_mask : Array, optional
        Target mask, passed to every term.
    target_filter : Array, optional
        Target filter on ``geom.rfft_shape``.

    Returns
    -------
    tuple
        Filtered target, and the scaled transform of each term
        (``geom.fast_shape``).
    """
    scale = inverse_scale(geom.fast_shape)
    if target_filter is not None:
        spectrum = rfftn_at(pad_to(target, geom.fast_shape), geom.fast_shape)
        filtered = irfftn_at(spectrum * scale * target_filter, geom.fast_shape)
        target = filtered[tuple(slice(0, n) for n in target.shape)]

    # Our convention, move matches from box corners to anchor.
    spectra = tuple(
        rfftn_at(
            jnp.roll(
                pad_to(b(target, target_mask), geom.fast_shape),
                geom.anchor,
                axis=tuple(range(geom.ndim)),
            ),
            geom.fast_shape,
        )
        * scale
        for b in terms
    )
    return target, spectra
