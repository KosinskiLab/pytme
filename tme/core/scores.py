"""
Declarative score definitions.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, lax

from .standardize import standardize
from .types import MaskPolicy, Specimen

__all__ = [
    "Score",
    "SpatialScore",
    "SpectralMoments",
    "SpectralScore",
]

EPS = float(jnp.finfo(jnp.float32).eps)


class SpatialScore(NamedTuple):
    """
    Description of a score as spatial moments, a response and an optional scale.

    The score is ``response * scale``.

    Attributes
    ----------
    target_terms : tuple of callable
        Functions of the padded target and the target mask, which may be None.
        Elementwise, since refinement applies them to a template-sized cut.
    template_terms : tuple of callable
        Functions of the rendered template ``Specimen`` and the observation count.
        ``Specimen.mask`` is always an array, all ones when no mask was given.
    pairing : tuple of (int, int)
        Pairs ``(k, j)`` correlating template term ``k`` against target term ``j``.
        Each template term is transformed once however often it is paired.
    response : callable
        Maps the moment tuple and the observation count to the pose-dependent part
        of the score. Moments it does not read are None.
    scale : callable, optional
        Same signature. Positive, finite factor of the score that no pose changes.
        May only read moments of template terms that ignore the density, and needs
        a mask that does not rotate. Defaults to None.
    mask_policy : MaskPolicy, optional
        Whether the score uses a template mask and whether it rotates. Defaults to
        ``MaskPolicy.BOX``.
    """

    target_terms: tuple[Callable, ...]
    template_terms: tuple[Callable, ...]
    pairing: tuple[tuple[int, int], ...]
    response: Callable
    scale: Callable | None = None
    mask_policy: MaskPolicy = MaskPolicy.BOX


class SpectralMoments(NamedTuple):
    """
    Spectral moments of one template against one target.

    ``V_R`` is the template spectrum rotated by ``R``, ``X`` the target spectrum,
    ``G`` and ``H`` the template and target filters, ``m`` the Hermitian
    multiplicity and ``N`` the number of voxels of the box.

    Attributes
    ----------
    cross : Array
        ``Re 1/N sum_k m(k) conj(G V_R)(k) (H X)(k) exp(2 pi i nu . t)``.
    template_power : Array
        ``1/N sum_k m(k) |G V_R|^2(k)``.
    target_power : Array or None
        Energy of the filtered, windowed target. None if unused by the score.
    """

    cross: Array
    template_power: Array
    target_power: Array | None


class SpectralScore(NamedTuple):
    """
    Description of a score as spectral moments and a response.

    Attributes
    ----------
    response : callable
        Maps the :class:`SpectralMoments` to a score.
    mask_policy : MaskPolicy, optional
        The template mask is the particle window and never rotates. Defaults to
        ``MaskPolicy.STATIC``.
    """

    response: Callable[[SpectralMoments], Array]
    mask_policy: MaskPolicy = MaskPolicy.STATIC


#: A :class:`SpatialScore` or :class:`SpectralScore`.
Score = SpatialScore | SpectralScore


def _identity(t: Array, mask: Array | None) -> Array:
    """The target unchanged."""
    return t


def _square(t: Array, mask: Array | None) -> Array:
    """The target squared voxelwise."""
    return t * t


def _masked_target(t: Array, mask: Array | None) -> Array:
    """Target premultiplied by the target mask, MCC's ``A = t * f``."""
    return t if mask is None else t * mask


def _masked_target_squared(t: Array, mask: Array | None) -> Array:
    """``t * f^2``, so fractional masks weight the second moment once."""
    return t * t if mask is None else t * t * mask


def _target_mask(t: Array, mask: Array | None) -> Array:
    """The target mask itself, MCC's ``t``, all ones when none was supplied."""
    return jnp.ones_like(t) if mask is None else mask


def _template_mask(spec: Specimen, n_obs: Array) -> Array:
    return spec.mask


def _standardized_template(spec: Specimen, n_obs: Array) -> Array:
    """``m * (g - mu) / sd`` with the moments taken under ``m`` over ``n_obs``."""
    return standardize(spec.data, spec.mask, n_obs)


def _standardized_template_squared(spec: Specimen, n_obs: Array) -> Array:
    """``m * z^2``, so fractional masks weight the second moment once."""
    out = standardize(spec.data, spec.mask, n_obs)
    # out is m * z and zero where m is, so this is m * z^2 without dividing by 0.
    return out * out / jnp.where(spec.mask > 0, spec.mask, 1.0)


def _inv_denominator(e1: Array, e2: Array, n_obs: Array) -> Array:
    """
    Reciprocal of the FLC-family denominator, ``1 / (n_obs * sd_f)``.

    Parameters
    ----------
    e1 : Array
        Local masked sum of the target, ``f (*) m``.
    e2 : Array
        Local masked sum of squares, ``f^2 (*) m``.
    n_obs : Array
        Sum of the template mask.
    """
    var = jnp.maximum(e2 / n_obs - (e1 / n_obs) ** 2, 0)
    sd = jnp.sqrt(var)
    sd = jnp.where(sd < EPS, 1.0, sd)
    return 1.0 / (sd * n_obs)


def _flc_numerator(moments: tuple[Array, ...], n_obs: Array) -> Array:
    return moments[0]


def _flc_scale(moments: tuple[Array, ...], n_obs: Array) -> Array:
    return _inv_denominator(moments[1], moments[2], n_obs)


def _flc_normalized(moments: tuple[Array, ...], n_obs: Array) -> Array:
    return _flc_numerator(moments, n_obs) * _flc_scale(moments, n_obs)


def _flc_spherical_mask() -> SpatialScore:
    """Local correlation coefficient under a rotation invariant mask."""
    return SpatialScore(
        target_terms=(_identity, _square),
        template_terms=(_standardized_template, _template_mask),
        pairing=((0, 0), (1, 0), (1, 1)),
        response=_flc_numerator,
        scale=_flc_scale,
        mask_policy=MaskPolicy.STATIC,
    )


def _flc() -> SpatialScore:
    """Local correlation coefficient with the mask rotated alongside the template."""
    # With a rotating mask the denominator changes with the pose.
    return _flc_spherical_mask()._replace(
        response=_flc_normalized, scale=None, mask_policy=MaskPolicy.ROTATED
    )


def _mcc(moments: tuple[Array, ...], n_obs: Array, overlap_ratio: float = 0.3) -> Array:
    """Masked correlation of Padfield 2010, weighted by the product of both masks."""
    a_ghat, t_ghat, a_m, a2_m, overlap, t_ghat2 = moments

    overlap = jnp.maximum(overlap, EPS)
    numerator = a_ghat - a_m * t_ghat / overlap
    d1 = jnp.maximum(a2_m - a_m * a_m / overlap, 0)
    d2 = jnp.maximum(t_ghat2 - t_ghat * t_ghat / overlap, 0)

    denominator = jnp.sqrt(d1 * d2)
    denominator = jnp.where(denominator < EPS, 1.0, denominator)

    score = numerator / denominator
    return jnp.where(overlap < overlap_ratio * n_obs, 0.0, score)


def _mcc_spec(overlap_ratio: float = 0.3) -> SpatialScore:
    return SpatialScore(
        target_terms=(_masked_target, _masked_target_squared, _target_mask),
        template_terms=(
            _standardized_template,
            _template_mask,
            _standardized_template_squared,
        ),
        pairing=((0, 0), (0, 2), (1, 0), (1, 1), (1, 2), (2, 2)),
        response=partial(_mcc, overlap_ratio=float(overlap_ratio)),
        mask_policy=MaskPolicy.ROTATED,
    )


def _likelihood(m: SpectralMoments) -> Array:
    return -0.5 * (m.target_power - 2 * m.cross + m.template_power)


def _gcc(m: SpectralMoments) -> Array:
    power = m.template_power * m.target_power

    # Dont break the gradient.
    empty = power == 0
    return jnp.where(empty, 0.0, m.cross * lax.rsqrt(jnp.where(empty, 1.0, power)))


def _likelihood_spec() -> SpectralScore:
    return SpectralScore(response=_likelihood)


def _gcc_spec() -> SpectralScore:
    return SpectralScore(response=_gcc)
