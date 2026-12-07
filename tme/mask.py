"""
Geometric and data-derived masks

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence

import numpy as np

__all__ = [
    "core_mask",
    "elliptical_mask",
    "envelope_mask",
    "soft_edge",
    "tube_mask",
]


def soft_edge(
    mask: np.ndarray,
    *,
    soft_edge_width: float = 0,
    extend: float = 0,
) -> np.ndarray:
    """
    Optionally dilate a binary mask, then apply a raised cosine soft edge.

    Parameters
    ----------
    mask : np.ndarray
        Mask whose values > 0.5 are interior.
    soft_edge_width : float, optional
        Width of the cosine falloff in voxels, starting half a voxel outside the
        outermost interior voxel. Values <= 0 return the binary mask.
    extend : float, optional
        Isotropic dilation in voxels applied before the soft edge.

    Returns
    -------
    np.ndarray
        float32 mask, 1 inside and falling to 0 over ``soft_edge_width`` voxels.
    """
    from scipy.ndimage import distance_transform_edt

    binary = np.asarray(mask) > 0.5
    # The distance transform of an empty mask is undefined.
    if not binary.any():
        return binary.astype(np.float32)

    if extend > 0:
        dist_out = distance_transform_edt(~binary)
        binary = dist_out <= extend

    if soft_edge_width <= 0:
        return binary.astype(np.float32)

    dist = distance_transform_edt(~binary)

    # The mask surface lies half a voxel beyond the last interior voxel,
    # so an exterior voxel at distance d is (d - 0.5) past it.
    max_dist = soft_edge_width + 0.5

    out = binary.astype(np.float32)
    transition = (~binary) & (dist <= max_dist)
    out[transition] = 0.5 * (
        1.0 + np.cos(np.pi * (dist[transition] - 0.5) / soft_edge_width)
    )

    return out


def _otsu(data: np.ndarray, nbins: int = 256) -> float:
    """Otsu's threshold"""
    counts, edges = np.histogram(np.asarray(data).ravel(), bins=nbins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    weight_low = np.cumsum(counts)
    weight_high = weight_low[-1] - weight_low
    moment_low = np.cumsum(counts * centers)
    moment_high = moment_low[-1] - moment_low

    valid = (weight_low > 0) & (weight_high > 0)
    variance = np.zeros(nbins, dtype=np.float64)
    variance[valid] = (
        weight_low[valid]
        * weight_high[valid]
        * (
            moment_low[valid] / weight_low[valid]
            - moment_high[valid] / weight_high[valid]
        )
        ** 2
    )
    return float(centers[np.argmax(variance)])


def _largest_connected_component(binary: np.ndarray) -> np.ndarray:
    from scipy.ndimage import label

    labels, n_labels = label(binary)
    if n_labels <= 1:
        return binary

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def envelope_mask(
    data: np.ndarray,
    *,
    threshold: float | None = None,
    lowpass: float | None = None,
    spacing: tuple[float, ...] | float = 1.0,
) -> np.ndarray:
    """
    Outline of the density above a threshold, the largest connected body with
    holes filled.

    Use :func:`soft_edge` for dilation and a soft edge.

    Parameters
    ----------
    data : np.ndarray
        Input density map.
    threshold : float, optional
        Lowest density inside the envelope. Defaults to Otsu's threshold.
    lowpass : float, optional
        Lowpass cutoff in units of ``spacing``, typically Å, applied before
        the threshold. Recommended for noisy maps.
    spacing : tuple of float or float, optional
        Spacing of ``data``, only used by ``lowpass``. Defaults to 1.

    Returns
    -------
    np.ndarray
        float32 binary mask.
    """
    from scipy.ndimage import binary_fill_holes

    data = np.asarray(data)
    if lowpass is not None:
        from .filters import apply_lowpass

        data = apply_lowpass(data, lowpass, spacing)

    if threshold is None:
        threshold = _otsu(data)

    binary = _largest_connected_component(data >= threshold)
    return binary_fill_holes(binary).astype(np.float32)


def _ramps(start: np.ndarray, stop: np.ndarray, center: np.ndarray) -> list[np.ndarray]:
    """1-D coordinate ramps over ``start`` to ``stop``, shaped to broadcast."""
    n = len(center)
    return [
        (np.arange(a, b, dtype=np.float32) - np.float32(c)).reshape(
            (-1,) + (1,) * (n - 1 - axis)
        )
        for axis, (a, b, c) in enumerate(zip(start, stop, center))
    ]


def _ellipsoid_distance(
    shape: np.ndarray,
    radius: np.ndarray,
    center: np.ndarray,
    axes: np.ndarray,
) -> tuple[tuple[slice, ...], np.ndarray]:
    """Ellipsoid bounding box and the distance in semi-axis units, 1 on the surface."""
    n = shape.size
    half = np.sqrt((axes**2 * radius**2).sum(axis=1))

    start = np.maximum(np.floor(center - half) - 1, 0).astype(int)
    stop = np.maximum(np.minimum(np.ceil(center + half) + 2, shape), start).astype(int)
    box = tuple(slice(a, b) for a, b in zip(start, stop))
    ramps = _ramps(start, stop, center)

    weights = (axes * (1.0 / radius**2)) @ axes.T
    dist = np.zeros(
        tuple(stop - start), dtype=np.result_type(weights.dtype, np.float32)
    )
    for i in range(n):
        for j in range(i, n):
            weight = weights[i, j] if i == j else 2.0 * weights[i, j]
            # Cross terms are zero for axis-aligned orientations, so skip the pass
            # over the volume.
            if weight == 0.0:
                continue
            dist += (weight * ramps[i]) * ramps[j]
    return box, np.sqrt(dist, out=dist)


def elliptical_mask(
    shape: tuple[int, ...],
    radius: Sequence[float] | np.ndarray | float,
    *,
    center: tuple[float, ...] | None = None,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """
    Create an ellipsoidal mask.

    Parameters
    ----------
    shape : tuple of int
        Shape of the mask.
    radius : float or tuple of float
        Semi-axes in voxels, one value or one per axis.
    center : tuple of float, optional
        Center in voxels, one value or one per axis. Defaults to ``shape // 2``.
    rotation : np.ndarray, optional
        Rotation matrix of shape ``(d, d)``. Semi-axis ``k`` lies along
        ``R.T @ e_k``.

    Returns
    -------
    np.ndarray
        float32 mask, 1 inside the ellipsoid.

    Raises
    ------
    ValueError
        If the length of ``center`` or ``radius`` is neither one nor that of
        ``shape``.
    """
    from .core.geometry import anchor
    from .filters.utils import pad_to_length

    shape = np.asarray(shape).astype(int)
    if center is None:
        center = anchor(shape)

    radius = pad_to_length(radius, shape.size)
    center = pad_to_length(np.asarray(center, dtype=np.float32), shape.size)

    # Columns of the transpose are the semi-axes.
    axes = np.eye(shape.size) if rotation is None else np.asarray(rotation).T

    box, dist = _ellipsoid_distance(shape, radius, center, axes)
    mask = np.zeros(tuple(shape), dtype=np.float32)
    mask[box] = dist <= 1

    return mask


def tube_mask(
    shape: tuple[int, ...],
    symmetry_axis: int,
    center: tuple[int, ...],
    inner_radius: float,
    outer_radius: float,
    height: int,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """
    Create a hollow cylinder mask.

    Parameters
    ----------
    shape : tuple of int
        Shape of the mask.
    symmetry_axis : int
        Axis the tube runs along before ``rotation`` is applied.
    center : tuple of int
        Center in voxels.
    inner_radius : float
        Inner radius in voxels, exclusive. Zero gives a solid cylinder.
    outer_radius : float
        Outer radius in voxels, inclusive.
    height : int
        Length along the tube axis in voxels, centered on ``center``.
    rotation : np.ndarray, optional
        Rotation matrix of shape ``(d, d)``. The tube axis lies along
        ``R.T @ e_k``, where ``k`` is ``symmetry_axis``.

    Returns
    -------
    np.ndarray
        float32 mask, 1 inside the tube.

    Raises
    ------
    ValueError
        If ``symmetry_axis`` is out of bounds, ``inner_radius`` exceeds
        ``outer_radius``, or ``center`` and ``shape`` differ in length.
    """
    if symmetry_axis >= len(shape):
        raise ValueError(f"symmetry_axis has to be smaller than {len(shape)}.")

    if inner_radius > outer_radius:
        raise ValueError("inner_radius should be smaller than outer_radius.")

    if len(center) != len(shape):
        raise ValueError("shape and center need to have the same length.")

    shape = tuple(int(x) for x in shape)
    n = len(shape)
    rotation = np.eye(n) if rotation is None else np.asarray(rotation)

    axis = rotation[symmetry_axis]
    ramps = _ramps(np.zeros(n, dtype=int), shape, np.asarray(center, np.float32))

    axial = sum(axis[i] * ramps[i] for i in range(n))
    radial_sq = sum(ramp * ramp for ramp in ramps) - axial * axial

    mask = radial_sq <= outer_radius**2
    if inner_radius > 0:
        mask &= radial_sq > inner_radius**2

    mask &= (axial >= -height / 2) & (axial < height / 2)
    return mask.astype(np.float32)


def core_mask(data: np.ndarray) -> np.ndarray:
    """
    Erosion depth of each element of ``data`` [1]_.

    References
    ----------
    .. [1] Gydo Zundert and Alexandre Bonvin (2015) AIMS Biophysics 2:73-87.
    """
    from scipy.ndimage import binary_erosion

    ret = np.zeros(data.shape)
    eroded = data > 0
    while eroded.sum() > 0:
        ret += eroded
        eroded = binary_erosion(eroded)
    return ret
