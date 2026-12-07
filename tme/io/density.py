"""
Density arrays with their spacing and origin.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import dataclasses
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import fft, ndimage

from ..core.geometry import anchor
from ..utils import usable_cores
from ..utils.tile import bounding_box, box_shape, clip_box, grow, tile
from .density_formats import _read, _write

__all__ = ["Density"]


def _axes(value: float | Sequence[float] | np.ndarray, ndim: int) -> tuple[float, ...]:
    ret = np.atleast_1d(np.asarray(value, dtype=np.float64)).ravel()
    if ret.size == 1:
        ret = np.repeat(ret, ndim)
    if ret.size != ndim:
        raise ValueError(f"Expected 1 or {ndim} values, got {ret.size}.")
    return tuple(float(x) for x in ret)


def _fourier_resample(data: np.ndarray, size: int, axis: int) -> np.ndarray:
    """:obj:`scipy.signal.resample` of a real array along ``axis``, on every core."""
    workers = usable_cores()
    n = data.shape[axis]
    spectrum = fft.rfft(data, axis=axis, workers=workers)

    shape = list(spectrum.shape)
    shape[axis] = size // 2 + 1
    resized = np.zeros(shape, spectrum.dtype)

    kept = min(size, n)
    region = [slice(None)] * data.ndim
    region[axis] = slice(0, kept // 2 + 1)
    resized[tuple(region)] = spectrum[tuple(region)]

    # The Nyquist bin of the shorter grid holds both signs of its frequency.
    if kept % 2 == 0 and size != n:
        region[axis] = slice(kept // 2, kept // 2 + 1)
        resized[tuple(region)] *= 2.0 if size < n else 0.5

    out = fft.irfft(resized, size, axis=axis, workers=workers, overwrite_x=True)
    out *= size / n
    return out


def _scratch(
    shape: tuple[int, ...], dtype: np.dtype, budget: int | None, directory: str | None
) -> np.ndarray:
    """An array in memory if it fits ``budget``, else in a temporary file."""
    if budget is None or np.dtype(dtype).itemsize * int(np.prod(shape)) <= budget:
        return np.empty(shape, dtype)
    with tempfile.TemporaryFile(dir=directory) as handle:
        return np.memmap(handle, dtype, "w+", shape=shape)


def _linear_axis(step: float) -> Callable[[np.ndarray, int, int], np.ndarray]:
    """Linear spline resampling along one axis, as ``Density.resample``."""

    def op(block: np.ndarray, size: int, axis: int) -> np.ndarray:
        scale = np.ones(block.ndim)
        scale[axis] = step
        offset = np.zeros(block.ndim)
        offset[axis] = anchor((block.shape[axis],))[0] - anchor((size,))[0] * step
        shape = list(block.shape)
        shape[axis] = size
        return ndimage.affine_transform(
            block, np.diag(scale), offset=offset, output_shape=tuple(shape), order=1
        )

    return op


def _resample_blocks(
    data: np.ndarray,
    shape: tuple[int, ...],
    budget: int | None,
    *,
    padded: tuple[int, ...] | None = None,
    op: Callable[[np.ndarray, int, int], np.ndarray] = _fourier_resample,
    scratch_dir: str | None = None,
) -> np.ndarray:
    """
    Resample ``data`` to ``shape`` one axis at a time, in blocks within ``budget`` bytes.

    Parameters
    ----------
    data : np.ndarray
        Input, read a block at a time, so a memory map is never loaded whole.
    shape : tuple of int
        Output shape.
    budget : int or None
        Bytes the resampling may hold in memory at once. ``None`` resamples each
        axis of the whole array in memory.
    padded : tuple of int, optional
        Extent each axis is edge padded to before it is resampled.
    op : callable, optional
        ``op(block, size, axis)`` resampling ``block`` along ``axis`` to ``size``.
    scratch_dir : str, optional
        Directory of the temporary files for intermediates that do not fit.

    Returns
    -------
    np.ndarray
        Resampled data, a memory map if it does not fit.
    """
    dtype = np.result_type(data.dtype, np.float32)
    # Input, output and one block each get a third of the budget.
    share = None if budget is None else budget // 3
    padded = data.shape if padded is None else tuple(padded)
    for axis, size in enumerate(shape):
        pad = [(0, 0)] * data.ndim
        pad[axis] = (0, padded[axis] - data.shape[axis])
        out_shape = (*data.shape[:axis], int(size), *data.shape[axis + 1 :])
        out = None if share is None else _scratch(out_shape, dtype, share, scratch_dir)

        extent, others = list(data.shape), [a for a in range(data.ndim) if a != axis]
        if share is not None and others:
            # Cut along the largest stride to keep reads long.
            outer = max(others, key=lambda a: data.strides[a])
            # A block needs about six times its size.
            work = 6 * np.dtype(dtype).itemsize * int(np.prod(data.shape))
            count = -(-work // max(share, 1))
            extent[outer] = -(-data.shape[outer] // count)

        for box in tile(data.shape, tuple(extent)):
            block = np.asarray(data[box], dtype)
            if pad[axis][1]:
                block = np.pad(block, pad, mode="edge")
            block = op(block, int(size), axis)
            if out is None:
                out = block
            else:
                out[(*box[:axis], slice(None), *box[axis + 1 :])] = block
        data = out
    return data


@dataclass(frozen=True, eq=False)
class Density:
    """
    Density array with spacing and origin.

    Parameters
    ----------
    data : np.ndarray
        Density values.
    origin : tuple of float
        Coordinate system reference, i.e. the position of element zero.
    spacing : tuple of float
        Spatial length per array element along each axis.
    metadata : dict
        Free-form supplementary information, e.g. MRC header statistics.
    """

    data: np.ndarray
    origin: tuple[float, ...] = (0.0,)
    spacing: tuple[float, ...] = (1.0,)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        # asanyarray to avoid materializing np.memmap.
        data = np.asanyarray(self.data)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "spacing", _axes(self.spacing, data.ndim))
        object.__setattr__(self, "origin", _axes(self.origin, data.ndim))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def __repr__(self):
        return (
            f"Density(shape={self.shape}, spacing={self.spacing}, "
            f"origin={self.origin}, metadata={sorted(self.metadata)})"
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of ``data``."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Number of axes of ``data``."""
        return self.data.ndim

    def replace(self, **kwargs) -> "Density":
        """Return a copy of this :class:`Density` with the given fields replaced."""
        return dataclasses.replace(self, **kwargs)

    def copy(self) -> "Density":
        """Return a copy of this :class:`Density`."""
        return self.replace(data=self.data.copy())

    def empty(self) -> "Density":
        """Create an empty :class:`Density` on the same grid."""
        return self.replace(
            data=np.zeros_like(self.data),
            metadata={"min": 0, "max": 0, "mean": 0, "std": 0},
        )

    @classmethod
    def from_file(
        cls,
        filename: str,
        *,
        use_memmap: bool = False,
    ) -> "Density":
        """
        Read a density from disk.

        Parameters
        ----------
        filename : str
            Path to a 3D CCP4/MRC file (``.mrc``, ``.mrcs``, ``.map``, ``.ccp4``,
            ``.rec``, ``.st``, ``.ali``) or, with ``pytme[images]``, a TIFF or
            PNG file. A gzipped file ends in ``.gz``.
        use_memmap : bool, optional
            Attempt to memory map the data instead of reading it. Gzip
            compressed files do not support this and are read into memory.

        Returns
        -------
        Density
            Density with the file's data, origin, spacing, and metadata.

        Raises
        ------
        ValueError
            If the suffix names no supported format, the file cannot be read,
            or gzip content and a ``.gz`` suffix disagree.
        """
        data, origin, spacing, metadata = _read(filename, use_memmap=use_memmap)
        return cls(data, origin, spacing, metadata)

    def to_file(self, filename: str, *, gzip: bool = False) -> None:
        """
        Write the density to disk.

        Parameters
        ----------
        filename : str
            Path to write to. The suffix determines the format, see
            :py:meth:`Density.from_file`.
        gzip : bool, optional
            Gzip compress the output, adding a ``.gz`` suffix if absent. A
            ``.gz`` filename requires ``gzip=True``.

        Raises
        ------
        ValueError
            If the suffix names no supported format, or MRC is given non-3D
            data, or the filename ends in ``.gz`` with ``gzip=False``.
        """
        _write(filename, self, gzip)

    def adjust_box(
        self, box: tuple[slice, ...], pad_kwargs: dict | None = None
    ) -> "Density":
        """
        Slice the data to ``box`` and shift the origin accordingly.

        Parameters
        ----------
        box : tuple of slice
            Unit-step slices. Negative starts and stops exceeding the array
            shape extend the box by padding.
        pad_kwargs : dict, optional
            Passed to :obj:`numpy.pad`.

        Returns
        -------
        Density
            Density in the requested box with the original spacing.

        Raises
        ------
        ValueError
            If the box rank differs from the density, a slice has a nonunit
            step, or a stop precedes its start.
        """
        pad_kwargs = {} if pad_kwargs is None else pad_kwargs
        if len(box) != self.ndim:
            raise ValueError("Box must match density rank.")

        shape = box_shape(box)
        if any(b.stop < b.start for b in box):
            raise ValueError("Box stops must not precede starts.")

        src, _, missing = clip_box([b.start for b in box], shape, self.shape)
        ret = np.pad(self.data[src], missing, **pad_kwargs)

        left_shift = np.array([-b.start for b in box])
        origin = np.subtract(self.origin, np.multiply(left_shift, self.spacing))
        return self.replace(data=ret, origin=tuple(origin))

    def resize_box(
        self,
        new_shape: tuple[int, ...],
        *,
        center: bool = True,
        padding_value: float = 0,
    ) -> "Density":
        """
        Crop or pad to ``new_shape``, preserving voxel spacing.

        Parameters
        ----------
        new_shape : tuple of int
            Desired shape of the output.
        center : bool, optional
            Keep the center voxel (``shape // 2``) at the same physical position
            by adjusting the origin. With False, resize at the high end of each
            axis and keep the origin.
        padding_value : float, optional
            Value to pad with.

        Returns
        -------
        Density
            Density with the requested shape and the original spacing.

        Raises
        ------
        ValueError
            If ``new_shape`` does not match the dimensionality of the data.
        """
        if len(new_shape) != self.data.ndim:
            raise ValueError(
                f"new_shape has dimension {len(new_shape)} but expected was "
                f"{self.data.ndim}."
            )

        box = tuple(slice(0, stop) for stop in new_shape)
        if center:
            # The old anchor lands on the new one.
            low = np.subtract(anchor(new_shape), anchor(self.shape))
            box = tuple(slice(-int(l), int(n - l)) for l, n in zip(low, new_shape))

        return self.adjust_box(box, pad_kwargs={"constant_values": padding_value})

    def centered(self, *, cutoff: float = 0.0, order: int = 1) -> "Density":
        """
        Shift the center of mass to the center of a box at least as large as the input.

        Parameters
        ----------
        cutoff : float, optional
            Magnitude threshold for centering and sizing the box for rotation.
            Increased by machine epsilon times the peak magnitude for floats.
        order : int, optional
            Spline interpolation order.

        Returns
        -------
        Density
            Centered density with its origin adjusted for the shift.
        """
        if np.issubdtype(self.data.dtype, np.floating):
            peak = np.nanmax(np.abs(self.data), initial=0)
            cutoff = cutoff + np.finfo(self.data.dtype).eps * peak

        center = self.center_of_mass(cutoff=cutoff)
        coordinates = np.argwhere(np.abs(self.data) > cutoff)
        radius = np.linalg.norm(coordinates - center, axis=1).max()

        # Odd boxes put the rounded center of mass on the anchor voxel.
        half = np.maximum(int(np.ceil(radius)) + 1, np.floor_divide(self.shape, 2))
        start = np.rint(center).astype(int) - half
        ret = self.adjust_box(
            tuple(slice(s, s + 2 * h + 1) for s, h in zip(start, half))
        )

        shift = np.rint(center) - center
        ret = ret.rigid_transform(
            rotation=np.eye(ret.data.ndim),
            translation=shift,
            order=order,
        )
        origin = np.subtract(ret.origin, np.multiply(shift, ret.spacing))
        return ret.replace(origin=tuple(origin))

    def resample(
        self,
        new_spacing: tuple[float, ...] | float,
        *,
        method: str = "spline",
        order: int = 1,
        shape: tuple[int, ...] | None = None,
    ) -> "Density":
        """
        Resample the data to ``new_spacing``.

        Parameters
        ----------
        new_spacing : tuple of float or float
            Target spacing per axis. A scalar applies to all axes.
        method : str, optional
            ``spline`` aligns centers at the requested spacing. ``fourier`` keeps
            the field of view and derives spacing from the rounded shape.
        order : int, optional
            Spline interpolation order.
        shape : tuple of int, optional
            Spline output shape. Defaults to the input extent at the new spacing.

        Returns
        -------
        Density
            Resampled density, with floating-point data for integer inputs.

        Raises
        ------
        ValueError
            If ``method`` is not supported, or ``shape`` is given for ``fourier``.
        """
        _supported_methods = ("spline", "fourier")
        if method not in _supported_methods:
            raise ValueError(
                f"Expected method to be one of {_supported_methods}, got '{method}'."
            )

        new_spacing = np.array(_axes(new_spacing, self.data.ndim))
        step = np.divide(new_spacing, self.spacing)
        if shape is not None and method != "spline":
            raise ValueError("shape is only supported by spline resampling.")
        if shape is None:
            shape = tuple(int(round(n / s)) for n, s in zip(self.shape, step))

        data = np.asarray(self.data, dtype=np.result_type(self.data.dtype, np.float32))
        origin = np.asarray(self.origin, dtype=float)
        if method == "spline":
            # Output voxel j reads input position anchor_in + (j - anchor_out) * step.
            offset = np.subtract(anchor(self.shape), np.multiply(anchor(shape), step))
            ret = ndimage.affine_transform(
                data,
                np.diag(step),
                offset=offset,
                output_shape=tuple(shape),
                order=order,
            )
            origin = origin + offset * np.asarray(self.spacing)
        else:
            ret = _resample_blocks(data, tuple(shape), None)
            new_spacing = np.multiply(self.spacing, np.divide(self.shape, shape))

        return self.replace(data=ret, origin=tuple(origin), spacing=tuple(new_spacing))

    def rigid_transform(
        self,
        rotation: np.ndarray,
        translation: np.ndarray = None,
        *,
        order: int = 3,
    ) -> "Density":
        """
        Rotate about voxel ``shape // 2`` and translate within the box.

        Parameters
        ----------
        rotation : np.ndarray
            Rotation to apply. Data transform as ``rotation.T @ coordinates``.
        translation : np.ndarray, optional
            Translation in voxels, applied after rotation.
        order : int, optional
            Spline interpolation order in range 0-5.

        Returns
        -------
        Density
            Transformed density on the original grid with empty metadata.
        """
        array = self.data
        if not np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32)

        rotated = ndimage.affine_transform(
            input=array,
            matrix=_transform_matrix(rotation, translation, array.shape),
            mode="constant",
            order=order,
            prefilter=True,
        )
        return self.replace(data=rotated, metadata={})

    def center_of_mass(self, cutoff: float | None = None) -> np.ndarray:
        """
        Center of mass of ``abs(data)`` in array indices.

        Parameters
        ----------
        cutoff : float, optional
            Ignore elements whose magnitude does not exceed ``cutoff``.

        Returns
        -------
        np.ndarray
            Center of mass with shape ``(data.ndim,)``.
        """
        array = np.abs(self.data)
        if cutoff is not None:
            array = np.where(array > cutoff, array, 0)

        denominator = array.sum()
        ret = []
        for i, size in enumerate(array.shape):
            shape = tuple(size if i == t else 1 for t in range(array.ndim))
            coords = np.arange(size, dtype=np.float64).reshape(shape)
            ret.append(np.sum((array * coords) / denominator))
        return np.array(ret)

    def align_to_axis(
        self,
        *,
        axis: int = 2,
        flip: bool = False,
        threshold: float = 0.0,
        eigenvector_index: int = 0,
    ) -> np.ndarray:
        """
        Rotation aligning a principal axis with a coordinate axis.

        Parameters
        ----------
        axis : int, optional
            Target axis, 2 by default.
        flip : bool, optional
            Align with the negative direction of the axis.
        threshold : float, optional
            Only elements larger than this contribute.
        eigenvector_index : int, optional
            Eigenvector to align, sorted by descending eigenvalue.

        Returns
        -------
        np.ndarray
            Rotation matrix ``(3, 3)`` in convention of :meth:`rigid_transform`.
        """
        from ..rotations import align_to_axis as _align_to_axis

        mask = self.data > threshold
        return _align_to_axis(
            np.argwhere(mask),
            weights=self.data[mask],
            axis=axis,
            flip=flip,
            eigenvector_index=eigenvector_index,
        )

    def trim_box(self, cutoff: float, margin: int = 0) -> tuple[slice, ...]:
        """
        Smallest box enclosing all elements larger than ``cutoff``.

        Parameters
        ----------
        cutoff : float
            Elements larger than this are enclosed.
        margin : int, optional
            Voxels added on each side, clipped to the array.

        Returns
        -------
        tuple of slice
            Box suitable for :py:meth:`Density.adjust_box`.

        Raises
        ------
        ValueError
            If ``cutoff`` is larger than or equal to the maximum of the data.
        """
        array = self.data
        if cutoff >= array.max():
            raise ValueError(f"Cutoff exceeds data range ({cutoff} >= {array.max()}).")

        return grow(bounding_box(array, cutoff), margin, array.shape)


def _transform_matrix(
    rotation: np.ndarray, translation: np.ndarray, shape: tuple[int, ...]
) -> np.ndarray:
    ndim = rotation.shape[0]
    rotation = np.asarray(rotation, dtype=np.float64)
    center = np.asarray(anchor(shape))

    # affine_transform pulls, so the translation applied after rotation is rotated back.
    moved = center if translation is None else np.add(center, translation)
    matrix = np.eye(ndim + 1, dtype=np.float64)
    matrix[:ndim, :ndim] = rotation
    matrix[:ndim, ndim] = np.subtract(center, np.matmul(rotation, moved))
    return matrix
