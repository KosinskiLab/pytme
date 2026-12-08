"""
Lie-algebra parameterisation of rotations for 2D and 3D.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
from jax import Array

from .types import Poses

__all__ = ["exp_so", "retract", "rotation_dof"]


def _hat(w: Array) -> Array:
    """Skew-symmetric cross-product matrix of a 3-vector."""
    return jnp.asarray(
        [
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ]
    )


def exp_so(w: Array, ndim: int) -> Array:
    """
    Exponential map from a tangent vector to a rotation matrix.

    Parameters
    ----------
    w : Array
        Tangent vector, one element in 2D and three in 3D.
    ndim : int
        2 or 3.

    Returns
    -------
    Array
        Rotation matrix of shape ``(ndim, ndim)``.

    Raises
    ------
    ValueError
        If ``ndim`` is not 2 or 3.
    """
    if ndim == 2:
        c, s = jnp.cos(w[0]), jnp.sin(w[0])
        return jnp.asarray([[c, -s], [s, c]])

    if ndim != 3:
        raise ValueError("Only 2D and 3D rotations are supported.")

    theta2 = jnp.sum(w * w)
    small = theta2 < 1e-8

    # The unselected branch must also stay finite at theta=0.
    theta2_safe = jnp.maximum(theta2, 1e-12)
    theta = jnp.sqrt(theta2_safe)
    a = jnp.where(small, 1.0 - theta2 / 6.0, jnp.sin(theta) / theta)
    b = jnp.where(small, 0.5 - theta2 / 24.0, (1.0 - jnp.cos(theta)) / theta2_safe)
    K = _hat(w)
    return jnp.eye(3) + a * K + b * (K @ K)


def rotation_dof(ndim: int) -> int:
    """Number of rotation parameters in ``ndim`` dimensions, 1 in 2D and 3 in 3D."""
    return ndim * (ndim - 1) // 2


def retract(pose: Poses, delta: Array) -> Poses:
    """
    Apply a tangent-space update to ``pose``.

    The rotation update is left-multiplied, ``exp_so(delta) @ pose.rotation``.

    Parameters
    ----------
    pose : Poses
        Pose to update.
    delta : Array
        Concatenation of the rotation tangent and translation update, one
        rotation element in 2D and three in 3D followed by ``ndim``
        translation elements.

    Returns
    -------
    Poses
        Updated pose.
    """
    ndim = pose.rotation.shape[0]
    n_rot = rotation_dof(ndim)
    return Poses(
        rotation=exp_so(delta[:n_rot], ndim) @ pose.rotation,
        translation=pose.translation + delta[n_rot:],
    )
