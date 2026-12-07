"""
Shape and padding arithmetic.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["Geometry", "anchor", "next_fast_len", "rfft_shape", "target_padding"]


def anchor(shape: Sequence[int]) -> tuple[int, ...]:
    """
    Reference voxel of a box, ``shape // 2`` as in ``fftshift``.

    Scores are reported at ``corner + anchor``, templates are placed with this
    voxel on the particle, and boxes are cut with it nearest the position, see
    :func:`~tme.runtime.reader.box_origin`.
    """
    return tuple(int(s) // 2 for s in shape)


def next_fast_len(n: int) -> int:
    """
    Smallest 7-smooth integer not less than ``n``, that is ``2^a 3^b 5^c 7^d``.

    This is cuFFT's fast set. Radices 11 and 13 are excluded because cuFFT has no
    native kernel for them.

    Parameters
    ----------
    n : int
        Lower bound.

    Returns
    -------
    int
        Transform-friendly length, never less than ``n``.
    """
    if n <= 1:
        return 1
    best = 2 * n
    p7 = 1
    while p7 < best:
        p5 = p7
        while p5 < best:
            p3 = p5
            while p3 < best:
                p2 = p3
                while p2 < n:
                    p2 *= 2
                best = min(best, p2)
                p3 *= 3
            p5 *= 5
        p7 *= 7
    return best


def _conv_shape(
    target_shape: tuple[int, ...], template_shape: tuple[int, ...], pad_target: bool
) -> tuple[int, ...]:
    """Full linear correlation length per axis."""
    if pad_target:
        return tuple(a + b - 1 for a, b in zip(target_shape, template_shape))
    return tuple(max(a, b) for a, b in zip(target_shape, template_shape))


def target_padding(
    template_shape: tuple[int, ...], pad_target: bool
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    Padding before and after a box to reach the full convolution shape.

    Parameters
    ----------
    template_shape : tuple of int
        Shape of the template box.
    pad_target : bool
        Whether to pad. False returns zero padding.

    Returns
    -------
    tuple of tuple of int
        Padding before and after each axis, summing to ``t - 1`` for template
        length ``t``. The odd voxel goes before, as the template reaches ``t // 2``
        below its anchor.
    """
    if not pad_target:
        return (0,) * len(template_shape), (0,) * len(template_shape)

    low = anchor(template_shape)
    return low, tuple(t - 1 - x for t, x in zip(template_shape, low))


def rfft_shape(shape: Sequence[int]) -> tuple[int, ...]:
    """Shape of the real-input transform of ``shape``."""
    return (*shape[:-1], shape[-1] // 2 + 1)


@dataclass(frozen=True, slots=True)
class Geometry:
    """
    Shapes and offsets a matching job is evaluated at.

    Attributes
    ----------
    target_shape : tuple of int
        Shape of the target as supplied, before any edge padding.
    template_shape : tuple of int
        Shape of the template box.
    fast_shape : tuple of int
        Transform size, 7-smooth. See :meth:`build`.
    pad_target : bool
        Whether the caller pads the target by ``template_shape - 1``.
    """

    target_shape: tuple[int, ...]
    template_shape: tuple[int, ...]
    fast_shape: tuple[int, ...]
    pad_target: bool = False

    @classmethod
    def build(
        cls,
        target_shape: tuple[int, ...],
        template_shape: tuple[int, ...],
        *,
        pad_target: bool = False,
    ):
        """
        Derive a geometry from the two shapes and the padding choice.

        With ``pad_target`` false, the transform is sized to
        ``max(target_shape, template_shape)`` and the correlation wraps, so scores
        within a template radius of the boundary are contaminated by the opposite
        edge. This suits heavily zero padded targets such as averaged maps, but
        typically not tomograms. With ``pad_target`` true, the caller pads the
        target by ``template_shape - 1``, the transform covers the full linear
        correlation, and the crop to the target removes the padded margin.

        Parameters
        ----------
        target_shape : tuple of int
            Shape of the target before any edge padding.
        template_shape : tuple of int
            Shape of the template box.
        pad_target : bool
            Whether the target is edge padded to the full convolution length.

        Returns
        -------
        Geometry

        Raises
        ------
        ValueError
            If the shapes differ in rank or are not 2D or 3D.
        """
        target_shape = tuple(int(x) for x in target_shape)
        template_shape = tuple(int(x) for x in template_shape)
        if len(target_shape) != len(template_shape):
            raise ValueError("target and template must have equal rank.")
        if len(target_shape) not in (2, 3):
            raise ValueError("Only 2D and 3D matching is supported.")

        conv = _conv_shape(target_shape, template_shape, pad_target)
        fast = tuple(next_fast_len(x) for x in conv)
        return cls(target_shape, template_shape, fast, pad_target)

    @property
    def rfft_shape(self) -> tuple[int, ...]:
        """Shape of a real-input transform at ``fast_shape``."""
        return rfft_shape(self.fast_shape)

    @property
    def anchor(self) -> tuple[int, ...]:
        """Reference voxel of the template box, see :func:`anchor`."""
        return anchor(self.template_shape)

    @property
    def crop_start(self) -> tuple[int, ...]:
        """
        Offset of the crop to :attr:`target_shape` within the correlation.

        Relative to a score volume that reports at the anchor.
        ``crop_start`` plus :attr:`target_shape` never exceeds ``fast_shape``.
        """
        return target_padding(self.template_shape, self.pad_target)[0]

    @property
    def ndim(self) -> int:
        """Number of spatial axes."""
        return len(self.target_shape)
