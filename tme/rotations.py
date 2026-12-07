"""
Rotation sampling, Euler conversions and point-group symmetry helpers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import warnings
from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .utils.karney import sample_quaternions as _sample_quaternions

__all__ = [
    "align_to_axis",
    "align_vectors",
    "euler_from_matrix",
    "euler_to_matrix",
    "get_symmetry_matrices",
    "reduce_rotations_by_symmetry",
    "sample_rotations",
]


def euler_to_matrix(
    angles: Sequence[float] | np.ndarray, seq: str = "ZYZ"
) -> np.ndarray:
    """
    Convert Euler angles to rotation matrices.

    Parameters
    ----------
    angles : tuple of float
        Euler angles in degrees, shape ``(3,)`` or ``(n, 3)``.
    seq : str, optional
        Euler angle convention, intrinsic ZYZ by default.

    Returns
    -------
    np.ndarray
        Float64 rotation matrices of shape ``(3, 3)`` or ``(n, 3, 3)``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rotation = Rotation.from_euler(seq=seq, angles=angles, degrees=True)
        return rotation.as_matrix()


def euler_from_matrix(rotation_matrix: np.ndarray, seq: str = "ZYZ") -> np.ndarray:
    """
    Convert rotation matrices to Euler angles.

    Parameters
    ----------
    rotation_matrix : np.ndarray
        Rotation matrices of shape ``(3, 3)`` or ``(n, 3, 3)``.
    seq : str, optional
        Euler angle convention, intrinsic ZYZ by default.

    Returns
    -------
    np.ndarray
        Euler angles in degrees, shape ``(3,)`` or ``(n, 3)``.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Rotation.from_matrix(rotation_matrix).as_euler(seq=seq, degrees=True)


def sample_rotations(angular_sampling: float, ndim: int) -> tuple[np.ndarray, float]:
    """
    Sample rotation matrices covering SO(``ndim``) at roughly uniform spacing.

    2D uses uniform steps around the circle. 3D uses the smallest certified
    Karney covering whose radius meets ``angular_sampling``, or an uncertified C48
    grid for finer requests.

    Parameters
    ----------
    angular_sampling : float
        Maximum covering radius in degrees, approximate for uncertified grids.
    ndim : int
        2 or 3.

    Returns
    -------
    tuple of np.ndarray and float
        Rotation matrices ``(n, ndim, ndim)`` and the achieved spacing in degrees.

    Raises
    ------
    ValueError
        If ``angular_sampling`` is not positive and finite, or ``ndim`` is not 2
        or 3.
    """
    if not np.isfinite(angular_sampling) or angular_sampling <= 0:
        raise ValueError("angular_sampling must be positive and finite")

    if ndim == 2:
        n_steps = max(round(360.0 / angular_sampling), 1)
        theta = np.linspace(0.0, 2 * np.pi, n_steps, endpoint=False)
        c, s = np.cos(theta), np.sin(theta)
        matrices = np.stack(
            [np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2
        )
        return matrices, 360.0 / n_steps

    if ndim != 3:
        raise ValueError("Only 2D and 3D rotations are supported.")

    # The constructors use scalar-first (w,x,y,z); scipy expects scalar-last.
    quat, realised = _sample_quaternions(angular_sampling)
    matrices = Rotation.from_quat(quat[:, (1, 2, 3, 0)]).as_matrix()
    return matrices, realised


def align_vectors(
    base: Sequence[float] | np.ndarray,
    target: Sequence[float] | np.ndarray = (0, 0, 1),
) -> np.ndarray:
    """
    Shortest rotation aligning ``base`` with ``target``.

    For unit vectors, each returned matrix ``R`` satisfies ``R.T @ base == target``.

    Parameters
    ----------
    base : array_like
        Vector or batch of vectors of shape ``(3,)`` or ``(n, 3)``.
    target : array_like, optional
        Direction or batch of directions to map onto, shape ``(3,)`` or ``(n, 3)``.
        A single vector on either side broadcasts over the other side.

    Returns
    -------
    np.ndarray
        Float64 rotation matrices. Two unbatched vectors give shape ``(3, 3)``.
        If either input is batched the shape is ``(n, 3, 3)``.

    Raises
    ------
    ValueError
        If the shapes are incompatible or a vector is zero or non-finite.
    """
    base, target = (
        np.asarray(base, dtype=np.float64),
        np.asarray(target, dtype=np.float64),
    )
    if any(v.ndim not in (1, 2) or v.shape[-1] != 3 for v in (base, target)):
        raise ValueError("Alignment vectors must have shape (3,) or (n, 3).")
    unbatched = base.ndim == target.ndim == 1
    base, target = np.broadcast_arrays(np.atleast_2d(base), np.atleast_2d(target))
    base_norm = np.linalg.norm(base, axis=-1, keepdims=True)
    target_norm = np.linalg.norm(target, axis=-1, keepdims=True)
    if any(np.any((n == 0) | ~np.isfinite(n)) for n in (base_norm, target_norm)):
        raise ValueError("Alignment vectors must be finite and nonzero.")
    if not len(base):
        return np.empty((0, 3, 3), dtype=np.float64)

    base, target = base / base_norm, target / target_norm
    axis = np.cross(base, target)
    sine = np.linalg.norm(axis, axis=1)
    cosine = np.sum(base * target, axis=1)

    # Exact antiparallel vectors can turn about any perpendicular axis.
    opposite = (sine == 0) & (cosine < 0)
    if np.any(opposite):
        vectors = base[opposite]
        basis = np.where(np.abs(vectors[:, :1]) < 0.9, [1, 0, 0], [0, 1, 0])
        axis[opposite] = np.cross(vectors, basis)

    norm = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, cosine)
    scale = np.divide(angle, norm, out=np.zeros_like(angle), where=norm > 0)
    rotation = Rotation.from_rotvec(axis * scale[:, None]).as_matrix()
    rotation = np.swapaxes(rotation, 1, 2)
    return rotation[0] if unbatched else rotation


def align_to_axis(
    coordinates: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    axis: int = 2,
    flip: bool = False,
    eigenvector_index: int = 0,
) -> np.ndarray:
    """
    Rotation aligning a point cloud's principal axis with a coordinate axis.

    Parameters
    ----------
    coordinates : np.ndarray
        Point cloud of shape ``(n, 3)``.
    weights : np.ndarray, optional
        Coordinate weighting factors of shape ``(n,)``.
    axis : int, optional
        Target axis, 2 by default.
    flip : bool, optional
        Align with the negative direction of the axis.
    eigenvector_index : int, optional
        Eigenvector to align, sorted by descending eigenvalue. Defaults to 0.

    Returns
    -------
    np.ndarray
        Float64 rotation matrix of shape ``(3, 3)``.

    Raises
    ------
    ValueError
        If ``coordinates`` has the wrong shape or an index falls outside 0 to 2.
    """
    axis = int(axis)
    coordinates = np.asarray(coordinates)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(f"Expected (n, 3) coordinates, got {coordinates.shape}.")

    ndim = coordinates.shape[1]
    if not 0 <= axis < ndim:
        raise ValueError(f"axis must be between 0 and {ndim - 1}.")
    if not 0 <= eigenvector_index < ndim:
        raise ValueError(f"eigenvector_index must be between 0 and {ndim - 1}.")

    alignment_axis = np.zeros(ndim)
    alignment_axis[axis] = -1 if flip else 1
    avg = np.average(coordinates, axis=0, weights=weights)
    cov_matrix = np.cov((coordinates - avg).T, aweights=weights)

    # eigh returns ascending eigenvalues, so index from the back
    _, eigenvectors = np.linalg.eigh(cov_matrix)
    return align_vectors(eigenvectors[:, -(eigenvector_index + 1)], alignment_axis)


def _close_group(generators: list[np.ndarray]) -> np.ndarray:
    """Close rotation matrices under products, identity first."""
    elements = [np.eye(3)]
    for element in elements:
        for generator in generators:
            product = element @ generator
            distance = np.abs(np.asarray(elements) - product).max(axis=(1, 2))
            if distance.min() > 1e-6:
                elements.append(product)

    return np.stack(elements)


def get_symmetry_matrices(
    symmetry: str, axis: tuple[float, ...] = (0, 0, 1)
) -> np.ndarray:
    """
    Get rotation matrices describing point group symmetries in RELION's setting.

    Parameters
    ----------
    symmetry : str
        Type of symmetry, case insensitive. Supported groups are cyclic
        (``Cn``) about z, dihedral (``Dn``) with the n-fold on z and a 2-fold
        on x, tetrahedral (``T``), octahedral (``O``), and icosahedral
        (``I1`` to ``I4``, with ``I`` equal to ``I2``).
    axis : tuple of float, optional
        Direction the z axis of the setting is turned onto, as (x, y, z).

    Returns
    -------
    np.ndarray
        Float64 rotation matrices of shape ``(n, 3, 3)``, identity first.
    """
    symmetry = symmetry.upper()
    if symmetry == "I":
        symmetry = "I2"

    # Fold and axis of each generator, as RELION lists them.
    generators = {
        "T": [(3, (0, 0, 1)), (2, (0, 0.816496, 0.577350))],
        "O": [(3, (0.5773502, 0.5773502, 0.5773502)), (4, (0, 0, 1))],
        "I1": [
            (2, (1, 0, 0)),
            (5, (0.8506508, 0, -0.5257311)),
            (3, (0.9341724, 0.3568221, 0)),
        ],
        "I2": [
            (2, (0, 0, 1)),
            (5, (0.525731114, 0, 0.850650807)),
            (3, (0, 0.356822076, 0.934172364)),
        ],
        "I3": [
            (5, (0, 0, 1)),
            (2, (-0.5257311, 0, 0.8506508)),
            (3, (-0.4911235, 0.3568221, 0.7946545)),
        ],
        "I4": [
            (2, (0.5257311, 0, 0.8506508)),
            (5, (0.8944272, 0, 0.4472136)),
            (3, (0.4911235, 0.3568221, 0.7946545)),
        ],
    }

    if symmetry in generators:
        matrices = []
        for fold, direction in generators[symmetry]:
            direction = np.asarray(direction, dtype=np.float64)
            direction = direction / np.linalg.norm(direction)
            rotation = Rotation.from_rotvec(direction * 2 * np.pi / fold)
            matrices.append(rotation.as_matrix())
        group = Rotation.from_matrix(_close_group(matrices))
    else:
        group = Rotation.create_group(symmetry, axis="Z")

    # Conjugation needs the rotation that takes z to the axis as A @ z.
    axis_rotation = Rotation.from_matrix(align_vectors((0, 0, 1), axis).T)
    group = axis_rotation * group * axis_rotation.inv()
    return group.as_matrix()


def reduce_rotations_by_symmetry(
    rotations: np.ndarray, symmetry: str = "C1", *, axis: tuple[float, ...] = (0, 0, 1)
) -> np.ndarray:
    """
    Reduce rotation matrices to a point-group fundamental domain.

    Keeps the member of each orbit ``{S_k R}`` closest to a fixed rotation.
    Left multiplication applies the symmetry in the template frame.

    Parameters
    ----------
    rotations : np.ndarray
        Rotation matrices of shape ``(n, 3, 3)``.
    symmetry : str, optional
        Point-group symmetry accepted by :func:`get_symmetry_matrices`.
    axis : tuple of float, optional
        Symmetry axis as (x, y, z).

    Returns
    -------
    np.ndarray
        Rotation matrices of shape ``(m, 3, 3)``, m <= n.
    """
    rotations = np.asarray(rotations)
    sym_ops = get_symmetry_matrices(symmetry, axis=axis)
    if sym_ops.shape[0] <= 1:
        return rotations

    # Unrelated to any symmetry axis, so orbit members only tie on the boundary.
    reference = np.array([0.183, 0.417, 0.295, 0.841])
    reference /= np.linalg.norm(reference)

    # Any fixed row picks one member per orbit. A tie keeps both.
    orbit = np.stack([Rotation.from_matrix(op @ rotations).as_quat() for op in sym_ops])
    closeness = np.abs(orbit @ reference)

    return rotations[closeness[0] >= closeness.max(axis=0) - 1e-6]
