"""
Rigid transformation and rendering of template densities.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import math
from collections.abc import Sequence
from functools import partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.custom_derivatives import SymbolicZero
from jax.scipy.ndimage import map_coordinates

from .fourier import inverse_scale, irfftn_at, physical, rfftn_at
from .geometry import anchor, rfft_shape
from .interpolate import spline_filter, spline_weights

__all__ = [
    "apply_filter",
    "gridding_correction",
    "half_grid",
    "in_range",
    "index_grid",
    "prepare_spectrum",
    "render",
    "resample",
    "rotate",
    "rotate_spectrum",
    "spectrum_shape",
]


def index_grid(shape: tuple[int, ...]) -> Array:
    """
    Coordinates of every voxel of ``shape``.

    Parameters
    ----------
    shape : tuple of int
        Grid shape.

    Returns
    -------
    Array
        Coordinates of shape ``(len(shape), prod(shape))`` in C order.
    """
    axes = [jnp.arange(s) for s in shape]
    return jnp.stack(jnp.meshgrid(*axes, indexing="ij")).reshape(len(shape), -1)


def resample(
    volume: Array, coords: Array, order: int, *, prefilter: bool = True
) -> Array:
    """
    Sample ``volume`` at ``coords``.

    Parameters
    ----------
    volume : Array
        Array to sample.
    coords : Array
        Coordinates of shape ``(volume.ndim, npoints)``.
    order : int
        Interpolation order: 0, 1, or 3.
    prefilter : bool
        Whether to prefilter before cubic sampling. False treats ``volume`` as
        spline coefficients. Ignored below order 3.

    Returns
    -------
    Array
        Samples of shape ``(npoints,)``.

    Raises
    ------
    ValueError
        If ``order`` is not 0, 1, or 3.
    """
    if order not in (0, 1, 3):
        raise ValueError(f"Interpolation order must be 0, 1, or 3; got {order}.")

    if order <= 1:
        values = map_coordinates(volume, list(coords), order=order, mode="constant")
    else:
        coeffs = spline_filter(volume, order=3) if prefilter else volume
        values = _cubic_sample(coeffs, coords)

    upper = jnp.asarray(volume.shape, dtype=coords.dtype)[:, None] - 1
    inside = jnp.all((coords >= 0) & (coords <= upper), axis=0)
    return jnp.where(inside, values, 0.0)


def rotate(
    volume: Array, rotation: Array, order: int, *, prefilter: bool = True
) -> Array:
    """
    Rotate ``volume`` about voxel ``shape // 2``.

    Parameters
    ----------
    volume : Array
        Array to rotate.
    rotation : Array
        Rotation matrix of shape ``(volume.ndim, volume.ndim)``.
    order : int
        Interpolation order.
    prefilter : bool
        Passed to :func:`resample`.

    Returns
    -------
    Array
        Rotated array, same shape as ``volume``.
    """
    shape = volume.shape
    center = jnp.asarray(anchor(shape))

    # Batched over rotations this is a real dot, which TF32 would round on GPU.
    centered = jnp.matmul(
        rotation, index_grid(shape) - center[:, None], precision=lax.Precision.HIGHEST
    )
    coords = centered + center[:, None]
    return resample(volume, coords, order, prefilter=prefilter).reshape(shape)


def render(
    template: Array,
    mask: Array | None,
    rotation: Array,
    template_filter: Array | None,
    interp_order: int,
    *,
    rotate_mask: bool = False,
) -> tuple[Array, Array, Array]:
    """
    Rotate and filter a template for correlation.

    Parameters
    ----------
    template : Array
        Template density.
    mask : Array, optional
        Template mask. Defaults to ones.
    rotation : Array
        Rotation matrix of shape ``(ndim, ndim)``.
    template_filter : Array, optional
        Fourier filter of shape ``rfftn(template).shape``, applied after rotation.
    interp_order : int
        Spline order the rotation samples at.
    rotate_mask : bool
        Whether the mask rotates with the template, see
        :class:`~tme.core.types.MaskPolicy`.

    Returns
    -------
    tuple
        Rotated unpadded template and mask and the number of masked observations.
    """
    if mask is None:
        mask = jnp.ones_like(template)

    data = rotate(template, rotation, interp_order)

    # Match previous pytme versions rotating the mask without prefilters.
    if rotate_mask:
        mask = rotate(mask, rotation, interp_order, prefilter=False)
    n_obs = jnp.sum(mask)

    if template_filter is not None:
        data = apply_filter(data, template_filter)

    return data, mask, n_obs


def apply_filter(volume: Array, filt: Array) -> Array:
    """Apply Fourier filter ``filt`` on the rfft grid of ``volume.shape``."""
    shape = tuple(volume.shape)
    return irfftn_at(rfftn_at(volume, shape) * inverse_scale(shape) * filt, shape)


def gridding_correction(shape: tuple[int, ...], pad: int) -> Array:
    """
    Real-space divisor that undoes the apodisation of d-linear Fourier interpolation.

    Parameters
    ----------
    shape : tuple of int
        Real-space shape.
    pad : int
        Padding factor of the spectrum, with the transform's origin at ``N // 2``.

    Returns
    -------
    Array
        Float32 divisor (``shape``).
    """
    out = jnp.ones(shape, dtype=jnp.float32)
    for axis, n in enumerate(shape):
        x = jnp.arange(n, dtype=jnp.float32) - n // 2
        view = [1] * len(shape)
        view[axis] = n
        out = out * (jnp.sinc(x / (n * pad)) ** 2).reshape(view)
    return out


def _reach(shape: tuple[int, ...], pad: int) -> list[int]:
    """
    Largest ``|k|`` a d-linear corner reads per axis for frequencies in range.

    :func:`in_range` keeps ``|nu| < (N_max // 2 + 1/2) / N_max``, which rotation
    preserves, so corners on axis ``i`` stay within ``pad N_i`` times that bound.
    """
    n_max = max(shape)
    return [math.ceil(pad * n * (n_max // 2 + 0.5) / n_max) for n in shape]


def spectrum_shape(shape: tuple[int, ...], pad: int) -> tuple[int, ...]:
    """
    Shape of the spectrum :func:`prepare_spectrum` returns for a template of ``shape``.

    Parameters
    ----------
    shape : tuple of int
        Template shape.
    pad : int
        Padding factor.

    Returns
    -------
    tuple of int
    """
    reach = _reach(shape, pad)
    return tuple(2 * r + 1 for r in reach[:-1]) + (reach[-1] + 1,)


def prepare_spectrum(template: Array, pad: int, center: Sequence[float]) -> Array:
    """
    Padded spectrum a Fourier rotation samples.

    The template is gridding corrected, padded, centred and transformed, then
    stored at unwrapped frequencies, symmetric on the leading axes and
    non-negative on the half axis.

    Parameters
    ----------
    template : Array
        Template density with compact support inside its box.
    pad : int
        Padding factor.
    center : sequence of float
        Rotation centre in voxels. :func:`rotate` turns about ``N // 2``.

    Returns
    -------
    Array
        Complex64 spectrum (:func:`spectrum_shape`).
    """
    shape = tuple(int(n) for n in template.shape)
    center = tuple(float(c) for c in center)

    density = jnp.asarray(template, dtype=jnp.float32) / gridding_correction(shape, pad)

    padded_shape = tuple(pad * n for n in shape)
    offset = [(pad * n - n) // 2 for n in shape]
    padded = jnp.pad(
        density, [(s, p - n - s) for s, p, n in zip(offset, padded_shape, shape)]
    )

    spectrum = rfftn_at(padded, padded_shape)

    stored_shape = spectrum_shape(shape, pad)
    lead = [np.arange(n) - n // 2 for n in stored_shape[:-1]]
    last = np.arange(stored_shape[-1])
    half = padded_shape[-1] // 2
    stored = last[last <= half]
    # Past the stored half the value is the conjugate of the mirrored frequency.
    mirror = padded_shape[-1] - last[last > half]
    spectrum = jnp.concatenate(
        [
            spectrum[np.ix_(*[k % p for k, p in zip(lead, padded_shape)], stored)],
            jnp.conj(
                spectrum[np.ix_(*[-k % p for k, p in zip(lead, padded_shape)], mirror)]
            ),
        ],
        axis=-1,
    )

    # Centre at the origin, so the gather rotates about it.
    for axis, k in enumerate(lead + [last]):
        view = [1] * len(shape)
        view[axis] = k.size
        phase = np.exp(
            2j * np.pi * (offset[axis] + center[axis]) * k / padded_shape[axis]
        )
        spectrum = spectrum * jnp.asarray(phase.reshape(view), dtype=jnp.complex64)

    return spectrum


def _gather(spectrum: Array, coords: Sequence[Array], origin: tuple[int, ...]) -> Array:
    """d-linear sample of a spectrum stored at unwrapped frequencies.

    ``coords`` holds one array of shape ``(npoints,)`` per axis.
    """
    # The spectrum is Hermitian, so one flip per sample keeps all corners stored.
    flip = coords[-1] < 0
    coords = [jnp.where(flip, -c, c) for c in coords]
    base = [jnp.floor(c) for c in coords]
    frac = [c - b for c, b in zip(coords, base)]
    base = [b.astype(jnp.int32) + o for b, o in zip(base, origin)]
    strides = [math.prod(spectrum.shape[axis + 1 :]) for axis in range(spectrum.ndim)]
    table = spectrum.reshape(-1)

    out = jnp.zeros(flip.shape, dtype=spectrum.dtype)
    for corner in product((0, 1), repeat=len(coords)):
        weight, index = 1.0, 0
        for axis, step in enumerate(corner):
            weight = weight * (frac[axis] if step else 1 - frac[axis])
            # Reads past the table are out of range or carry zero weight.
            row = jnp.clip(base[axis] + step, 0, spectrum.shape[axis] - 1)
            index = index + row * strides[axis]
        out = out + weight * table.at[index].get(mode="promise_in_bounds")
    return jnp.where(flip, jnp.conj(out), out)


def half_grid(shape: tuple[int, ...]) -> np.ndarray:
    """
    Integer indices of the rfft grid in raster order.

    Parameters
    ----------
    shape : tuple of int
        Shape of the real input array.

    Returns
    -------
    np.ndarray
        Int32 indices of shape ``(n, d)``. The half axis is last and the
        leading axes follow ``fftfreq`` order.
    """
    axes = [np.fft.fftfreq(n, 1 / n) for n in shape[:-1]]
    axes.append(np.arange(shape[-1] // 2 + 1))
    grid = np.meshgrid(*axes, indexing="ij")
    return np.stack(grid, axis=-1).reshape(-1, len(shape)).astype(np.int32)


def in_range(index: Array, shape: tuple[int, ...]) -> Array:
    """
    Whether frequencies lie inside the range a Fourier rotation samples.

    The rule is ``round(N_max * |nu|) <= N_max // 2`` with ``N_max`` the
    largest axis. On a cubic box it is RELION's shell rule.

    Parameters
    ----------
    index : Array
        Integer frequency indices of shape ``(..., d)``, numpy or traced.
    shape : tuple of int
        Shape of the real input array.

    Returns
    -------
    Array
        Boolean array of shape ``(...)``.
    """
    n_max = max(shape)
    radius = n_max * jnp.sqrt(jnp.sum(physical(index, shape) ** 2, axis=-1))
    # The radius is non-negative, so half-away rounding is floor(x + 0.5).
    return jnp.floor(radius + 0.5) <= n_max // 2


def rotate_spectrum(
    spectrum: Array,
    rotation: Array,
    shape: tuple[int, ...],
    pad: int,
    center: Sequence[float],
    index: Array | None = None,
) -> Array:
    """
    Spectrum of the rotated template at half-grid frequencies of its box.

    Matches :func:`rotate` about ``center``, limited to :func:`in_range`.

    Parameters
    ----------
    spectrum : Array
        Output of :func:`prepare_spectrum`.
    rotation : Array
        Rotation matrix of shape ``(d, d)``.
    shape : tuple of int
        Template shape.
    pad : int
        Padding factor ``spectrum`` was prepared with.
    center : sequence of float
        Rotation centre in voxels ``spectrum`` was prepared with.
    index : Array, optional
        Integer half-grid indices of shape ``(n, d)`` on the template box,
        numpy or traced. Defaults to the whole half grid.

    Returns
    -------
    Array
        Complex64 coefficients (``(n,)``, or the rfft shape of the box without
        ``index``), zero outside the range.
    """
    whole = index is None
    if whole:
        index = half_grid(shape)

    periods = tuple(pad * n for n in shape)
    stored = spectrum_shape(shape, pad)
    if spectrum.shape[-len(shape) :] != stored:
        raise ValueError("The spectrum was not prepared at this shape and pad.")
    origin = tuple(n // 2 for n in stored[:-1]) + (0,)

    nu = physical(index, shape)

    rotation = jnp.asarray(rotation, dtype=jnp.float32)
    coords = [
        period * sum(rotation[i, j] * nu[:, j] for j in range(len(shape)))
        for i, period in enumerate(periods)
    ]
    values = _gather(spectrum, coords, origin)

    # Reducing each term by whole turns keeps the float32 phase accurate at any N.
    size = jnp.asarray(shape, dtype=jnp.float32)
    center = jnp.asarray(center, dtype=jnp.float32)
    turns = jnp.sum(
        jnp.mod(jnp.asarray(index, dtype=jnp.float32) * center, size) / size, axis=-1
    )
    values = values * jnp.exp(-2j * jnp.pi * (turns - jnp.round(turns)))
    values = jnp.where(in_range(index, shape), values, 0).astype(jnp.complex64)
    if whole:
        values = values.reshape(rfft_shape(shape))
    return values


def _mirror_pad(coeffs: Array) -> Array:
    """Extend ``coeffs`` by one sample below and two above with reflection."""
    return jnp.pad(coeffs, ((1, 2),) * coeffs.ndim, mode="reflect")


def _cubic_rows(coeffs: Array, coords: Array, gradient: bool = False) -> Array:
    """
    Cubic B-spline ``coeffs`` at ``coords`` of shape ``(ndim, npoints)``.

    With ``gradient``, the samples are followed by their derivative along each
    axis, ``(1 + ndim, npoints)``.
    """
    ndim = coeffs.ndim
    base = jnp.floor(coords)
    offset = coords - base
    weights = spline_weights(offset)
    base = base.astype(jnp.int32)

    rows = [[weights[tap, axis] for tap in range(4)] for axis in range(ndim)]
    if gradient:
        _, slopes = jax.jvp(spline_weights, (offset,), (jnp.ones_like(offset),))
        rows = [
            [
                jnp.stack(
                    [weights[tap, axis]]
                    + [
                        (slopes if d == axis else weights)[tap, axis]
                        for d in range(ndim)
                    ]
                )
                for tap in range(4)
            ]
            for axis in range(ndim)
        ]

    padded = _mirror_pad(coeffs)

    # Out-of-bounds coordinates are zeroed by resample regardless.
    taps = [
        [jnp.clip(base[axis], 0, coeffs.shape[axis] - 1) + tap for tap in range(4)]
        for axis in range(ndim)
    ]

    terms = []
    for taps_used in product(range(4), repeat=ndim):
        weight = rows[0][taps_used[0]]
        for axis in range(1, ndim):
            weight = weight * rows[axis][taps_used[axis]]
        terms.append(
            weight * padded[tuple(taps[a][t] for a, t in enumerate(taps_used))]
        )

    while len(terms) > 1:
        terms = [
            terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
            for i in range(0, len(terms), 2)
        ]
    return terms[0]


@jax.custom_jvp
def _cubic_sample(coeffs: Array, coords: Array) -> Array:
    """Evaluate cubic B-spline ``coeffs`` at ``coords`` of shape ``(ndim, npoints)``."""
    return _cubic_rows(coeffs, coords)


@partial(_cubic_sample.defjvp, symbolic_zeros=True)
def _cubic_sample_jvp(primals: tuple, tangents: tuple) -> tuple[Array, Array]:
    """Samples and their tangent from one pass over the taps."""
    coeffs, coords = primals
    coeffs_dot, coords_dot = tangents
    moves = not isinstance(coords_dot, SymbolicZero)

    if moves:
        rows = _cubic_rows(coeffs, coords, gradient=True)
        values, tangent = rows[0], jnp.sum(rows[1:] * coords_dot, axis=0)
    else:
        values = _cubic_rows(coeffs, coords)
        tangent = jnp.zeros_like(values)

    # The samples are linear in the coefficients.
    if not isinstance(coeffs_dot, SymbolicZero):
        tangent = tangent + _cubic_sample(coeffs_dot, coords)
    return values, tangent
