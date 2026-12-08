"""
Core value types.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass
from enum import Enum

import jax
from jax import Array

__all__ = ["MaskPolicy", "Poses", "Specimen"]


class MaskPolicy(Enum):
    """
    How a score uses the template mask.

    Attributes
    ----------
    BOX
        Ignore the template mask and use the whole template box.
    STATIC
        Use the template mask in its original orientation for every rotation.
    ROTATED
        Rotate the template mask together with the template.
    """

    BOX = "box"
    STATIC = "static"
    ROTATED = "rotated"


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Poses:
    """
    A single pose or batched poses.

    Parameters
    ----------
    rotation : Array
        Rotation matrix ``(ndim, ndim)`` or batched matrices ``(n, ndim, ndim)``.
    translation : Array or None, optional
        Position ``(ndim,)`` or batched positions ``(n, ndim)`` in the caller's
        coordinates.
    """

    rotation: Array
    translation: Array | None = None

    def __len__(self) -> int:
        """Number of poses, one for an unbatched pose."""
        shape = self.rotation.shape
        return 1 if len(shape) == 2 else shape[0]

    def validate(
        self,
        *,
        batched: bool | None = None,
        require_translation: bool = False,
        allow_empty: bool = True,
    ) -> None:
        """
        Check shapes and required fields. ``batched`` selects batched poses
        (True) or a single pose (False). None accepts either.

        Raises
        ------
        ValueError
            On malformed shapes, a missing required translation, or an empty batch
            when ``allow_empty`` is False.
        """
        rotation_shape = getattr(self.rotation, "shape", ())
        if (
            len(rotation_shape) not in (2, 3)
            or rotation_shape[-2] != rotation_shape[-1]
        ):
            raise ValueError("Pose rotations must have shape (d, d) or (n, d, d).")

        is_batch = len(rotation_shape) == 3
        if batched is not None and is_batch != batched:
            expected = "batched poses" if batched else "a single pose"
            raise ValueError(f"Expected {expected}.")

        if not allow_empty and len(self) == 0:
            raise ValueError("Batched poses need at least one rotation.")

        if require_translation and self.translation is None:
            raise ValueError("Each pose needs a translation.")

        if self.translation is not None:
            translation_shape = getattr(self.translation, "shape", ())
            if translation_shape != rotation_shape[:-1]:
                raise ValueError(
                    f"Expected translations of shape {rotation_shape[:-1]}, "
                    f"got {translation_shape}."
                )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Specimen:
    """
    Template density with an optional mask and Fourier filter.

    Parameters
    ----------
    data : Array
        Real-space template density.
    mask : Array or None, optional
        Real-space template mask, used according to the score's ``MaskPolicy``.
    filter : Array or None, optional
        Multiplicative filter in Fourier space.
    """

    data: Array
    mask: Array | None = None
    filter: Array | None = None
