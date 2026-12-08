"""
Particle pose tables and STAR file I/O.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import dataclasses
import warnings
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ..core.types import Poses
from ..rotations import euler_from_matrix, euler_to_matrix
from .parser import parse_column
from .star import read_star, write_star

__all__ = ["Frame", "PoseTable"]

_VOXEL_COLUMNS = tuple(f"_rlnCoordinate{axis}" for axis in "XYZ")
_ANGSTROM_COLUMNS = tuple(f"_rlnCenteredCoordinate{axis}Angst" for axis in "XYZ")
_ANGLE_COLUMNS = tuple(f"_rlnAngle{angle}" for angle in ("Rot", "Tilt", "Psi"))


def _relion_centre(shape: Sequence[int]) -> np.ndarray:
    """Voxel RELION 5 centres coordinates on, unrounded, see tomogram_set.cpp."""
    return np.divide(np.asarray(shape, np.float64), 2)


def _require_star(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    dropped = {
        ".tbl": "the Dynamo table format",
        ".tsv": "pytme's tab-separated format",
    }
    if suffix in dropped:
        raise ValueError(
            f"Support for {dropped[suffix]} ('{suffix}') was DROPPED in version 1.0."
        )
    if suffix != ".star":
        raise ValueError(f"star is the only supported format, got '{filename}'.")


@dataclass(frozen=True)
class Frame:
    """
    The target grid coordinates refer to.

    Parameters
    ----------
    shape : sequence of int
        Target shape in voxels.
    spacing : float or sequence of float
        Target spacing in Å per voxel, per axis or one for all.
    origin : float or sequence of float, optional
        Target origin in Å, zero by default.
    """

    shape: tuple[int, ...]
    spacing: tuple[float, ...]
    origin: tuple[float, ...] = 0.0

    def __post_init__(self):
        shape = tuple(int(x) for x in self.shape)
        for name in ("spacing", "origin"):
            value = np.broadcast_to(np.asarray(getattr(self, name), float), len(shape))
            object.__setattr__(self, name, tuple(float(x) for x in value))
        object.__setattr__(self, "shape", shape)

    def to_block(self) -> dict:
        """The ``data_pytme`` STAR block, with axis 0 as X."""
        block = {}
        for key, values in (
            ("_pytmeTargetOrigin", self.origin),
            ("_pytmeTargetSize", self.shape),
            ("_pytmeTargetSpacing", self.spacing),
        ):
            for axis, value in zip("XYZ", values):
                block[f"{key}{axis}"] = value
        return block

    @classmethod
    def from_block(cls, block: dict) -> "Frame":
        """
        Read a :class:`Frame` from a ``data_pytme`` block in a STAR file or from
        :meth:`to_block`.
        """
        ndim = sum(f"_pytmeTargetSize{axis}" in block for axis in "XYZ")
        keys = ("_pytmeTargetOrigin", "_pytmeTargetSize", "_pytmeTargetSpacing")
        names = {key: [f"{key}{axis}" for axis in "XYZ"[:ndim]] for key in keys}
        missing = [x for key in keys for x in names[key] if x not in block]
        if not ndim or missing:
            raise ValueError(f"data_pytme lacks {', '.join(missing) or 'a size'}.")

        values = {
            key: [float(np.asarray(block[x]).item()) for x in names[key]]
            for key in keys
        }
        return cls(
            shape=values["_pytmeTargetSize"],
            spacing=values["_pytmeTargetSpacing"],
            origin=values["_pytmeTargetOrigin"],
        )


@dataclass(frozen=True, eq=False)
class PoseTable:
    """
    Particle poses and STAR metadata.

    Parameters
    ----------
    poses : Poses
        Table of 3D rotation matrices and translations, stored as supplied.
        Use :meth:`from_arrays` to supply Euler angles.
    columns : dict, optional
        Extra STAR columns with one entry per pose, indexed with the poses.
    frame : Frame, optional
        Grid the coordinates refer to.
    blocks : dict, optional
        Extra STAR blocks keyed by name.
    space : {"voxel", "centered_angstroms"}, optional
        ``"voxel"`` (default) uses indices from the first voxel (RELION 4).
        ``"centered_angstroms"`` uses Å from the target center (RELION 5).
    """

    poses: Poses
    _: KW_ONLY
    columns: dict = field(default_factory=dict)
    frame: Frame | None = None
    blocks: dict = field(default_factory=dict)
    space: Literal["voxel", "centered_angstroms"] = "voxel"

    def __post_init__(self):
        if self.space not in ("voxel", "centered_angstroms"):
            raise ValueError("space must be 'voxel' or 'centered_angstroms'.")

        poses = self.poses
        if not isinstance(poses, Poses):
            raise ValueError("poses must be a Poses instance.")

        poses.validate(batched=True, require_translation=True)
        n = len(poses)
        if poses.rotation.shape[1:] != (3, 3):
            raise ValueError("PoseTable needs 3D poses.")

        columns = {} if self.columns is None else self.columns
        blocks = {} if self.blocks is None else self.blocks
        if not isinstance(columns, dict):
            raise ValueError("columns must be a dict.")
        if not isinstance(blocks, dict):
            raise ValueError("blocks must be a dict.")
        if self.frame is not None and not isinstance(self.frame, Frame):
            raise ValueError("frame must be a Frame.")

        columns = {key: np.asarray(value) for key, value in columns.items()}
        columns.setdefault("_pytmeScore", np.zeros(n, np.float32))
        columns.setdefault("_rlnClassNumber", np.ones(n, int))
        for key, value in columns.items():
            if value.ndim < 1 or value.shape[0] != n:
                raise ValueError(f"Column {key} needs one entry per pose, {n}.")

        # Written by PoseTable itself.
        reserved = ("data_particles", "data_pytme")
        for name in blocks:
            if not name.startswith("data_") or name in reserved:
                raise ValueError(
                    f"Block name {name!r} must start with data_ and not be one of "
                    f"{', '.join(reserved)}."
                )

        # Copies, because dataclasses.replace passes the source's mappings.
        object.__setattr__(self, "columns", columns)
        object.__setattr__(
            self,
            "blocks",
            {
                name: {k: [v] if np.ndim(v) == 0 else list(v) for k, v in block.items()}
                for name, block in blocks.items()
            },
        )

    @classmethod
    def from_arrays(
        cls, translations: np.ndarray, angles: np.ndarray, **kwargs
    ) -> "PoseTable":
        """
        Construct poses from position and Euler-angle arrays.

        Parameters
        ----------
        translations : array_like
            Positions ``(n, 3)`` in ``space``.
        angles : array_like
            Intrinsic ZYZ Euler angles ``(n, 3)`` in degrees.
        **kwargs
            ``columns``, ``frame``, ``blocks`` and ``space``,
            passed to :py:class:`PoseTable`.

        Returns
        -------
        PoseTable
            Particle table with the supplied positions and rotations.
        """
        # scipy<1.17 refuses an empty batch.
        angles = np.asarray(angles, dtype=np.float32)
        if len(angles):
            rotation = euler_to_matrix(angles).astype(np.float32)
        else:
            rotation = np.empty((0, 3, 3), np.float32)

        poses = Poses(
            rotation=rotation,
            translation=np.array(translations, dtype=np.float32),
        )
        return cls(poses=poses, **kwargs)

    @property
    def translations(self):
        """Translations from ``poses``, in ``space``."""
        return self.poses.translation

    @property
    def angles(self) -> np.ndarray:
        """Intrinsic ZYZ Euler angles in degrees, computed from ``poses``."""
        if not len(self):
            return np.empty((0, 3), np.float32)
        return euler_from_matrix(np.asarray(self.poses.rotation)).astype(np.float32)

    @property
    def scores(self) -> np.ndarray:
        """Per-particle score, i.e. ``columns['_pytmeScore']``."""
        return self.columns["_pytmeScore"]

    def __len__(self) -> int:
        return self.translations.shape[0]

    def __getitem__(
        self, index: int | slice | Sequence[int] | np.ndarray
    ) -> "PoseTable":
        """
        Subset of poses at ``index``.

        Parameters
        ----------
        index : int, slice, sequence of int or array_like
            Any numpy index along the particle axis, including a boolean mask.
            An integer yields a single-particle :py:class:`PoseTable`.

        Returns
        -------
        PoseTable
        """
        indices = np.atleast_1d(np.arange(len(self))[index])
        return self.__class__(
            poses=Poses(
                rotation=self.poses.rotation[indices].copy(),
                translation=self.translations[indices].copy(),
            ),
            columns={key: val[indices].copy() for key, val in self.columns.items()},
            frame=self.frame,
            blocks=self.blocks,
            space=self.space,
        )

    def copy(self) -> "PoseTable":
        """Return a full copy of this :class:`PoseTable`."""
        return self[np.arange(len(self))]

    def replace(self, **kwargs) -> "PoseTable":
        """Copy this :class:`PoseTable` with fields or translations replaced."""
        if "translations" in kwargs:
            if "poses" in kwargs:
                raise ValueError("Use poses or translations, not both.")
            translation = np.array(kwargs.pop("translations"), dtype=np.float32)
            kwargs["poses"] = dataclasses.replace(self.poses, translation=translation)
        return dataclasses.replace(self, **kwargs)

    def _conversion_frame(self, frame: Frame | None) -> Frame:
        frame = self.frame if frame is None else frame
        if frame is None:
            raise ValueError("Converting coordinates needs a frame.")
        return frame

    def rescale(self, frame: Frame) -> "PoseTable":
        """
        The table on another target, voxel coordinates at the same physical
        positions. Centered Ångstrom coordinates keep their values.

        Parameters
        ----------
        frame : Frame
            Target the result refers to.

        Returns
        -------
        PoseTable
            Particle table on the destination grid.

        Raises
        ------
        ValueError
            If the table has no frame.
        """
        if self.frame is None:
            raise ValueError("Rescaling needs the frame the coordinates refer to.")

        translations = np.asarray(self.translations, np.float64)
        if self.space == "voxel":
            scale = np.divide(self.frame.spacing, frame.spacing)
            offset = np.divide(
                np.subtract(self.frame.origin, frame.origin), frame.spacing
            )
            translations = translations * scale + offset
        return self.replace(translations=translations, frame=frame)

    def to_voxels(self, frame: Frame | None = None) -> "PoseTable":
        """
        Convert to voxel coordinates on ``frame``. A table that records its grid
        keeps its physical positions.

        Parameters
        ----------
        frame : Frame, optional
            Target to convert for, ``frame`` by default.

        Returns
        -------
        PoseTable
            Particle table with positions in voxels.

        Raises
        ------
        ValueError
            If centered Å coordinates have neither ``frame`` nor a table frame.
        """
        table = self
        if self.space != "voxel":
            # Centered Å refer to the recorded grid when the table has one.
            own = self._conversion_frame(self.frame or frame)
            translations = np.asarray(self.translations, np.float64) / np.asarray(
                own.spacing, np.float64
            ) + _relion_centre(own.shape)
            table = self.replace(translations=translations, space="voxel", frame=own)

        if frame is None or frame == table.frame:
            return table.copy()
        if table.frame is None:
            return table.replace(frame=frame)
        return table.rescale(frame)

    def to_centered_angstroms(self, frame: Frame | None = None) -> "PoseTable":
        """
        Convert to RELION 5 centered coordinates in Å on ``frame``. A table
        that records its grid keeps its physical positions.

        Parameters
        ----------
        frame : Frame, optional
            Destination grid, using the table's grid by default.

        Returns
        -------
        PoseTable
            Particle table with positions in centered Ångstroms.

        Raises
        ------
        ValueError
            If voxel coordinates have neither ``frame`` nor a table frame.
        """
        if self.space == "centered_angstroms" and (
            frame is None or self.frame is None or frame == self.frame
        ):
            return self.copy() if frame is None else self.replace(frame=frame)

        frame = self._conversion_frame(frame)
        table = self
        if self.frame is not None and frame != self.frame:
            table = self.to_voxels(frame)

        translations = (
            np.asarray(table.translations, np.float64) - _relion_centre(frame.shape)
        ) * np.asarray(frame.spacing, np.float64)
        return table.replace(
            translations=translations, space="centered_angstroms", frame=frame
        )

    def to_file(self, filename: str, source_path: str | None = None) -> None:
        """
        Write to a STAR file.

        Parameters
        ----------
        filename : str
            Path to write to, with a ``.star`` extension.
        source_path : str, optional
            Image path written to every row as ``_rlnMicrographName``, or
            ``_rlnTomoName`` for centered Å coordinates.

        Raises
        ------
        ValueError
            If ``filename`` is not a STAR file.
        """
        _require_star(filename)
        angstrom = self.space == "centered_angstroms"
        coordinates = _ANGSTROM_COLUMNS if angstrom else _VOXEL_COLUMNS
        particle_data = dict(
            zip(coordinates + _ANGLE_COLUMNS, (*self.translations.T, *self.angles.T))
        )
        if source_path is not None:
            target_identifier = "_rlnTomoName" if angstrom else "_rlnMicrographName"
            particle_data[target_identifier] = [source_path] * len(self)
        for key, values in self.columns.items():
            particle_data.setdefault(key, values)

        star_data = {}
        for name, block in self.blocks.items():
            rows = max((len(v) for v in block.values()), default=0)
            star_data[name] = {
                k: v * rows if len(v) == 1 else v for k, v in block.items()
            }
        star_data["data_particles"] = particle_data

        if self.frame is not None:
            star_data["data_pytme"] = self.frame.to_block()
        write_star(filename, star_data)

    @classmethod
    def from_file(cls, filename: str, delimiter: str | None = None) -> "PoseTable":
        """
        Read from a STAR file.

        Parameters
        ----------
        filename : str
            Path to read from, with a ``.star`` extension.
        delimiter : str, optional
            Column separator, whitespace by default.

        Returns
        -------
        PoseTable

        Raises
        ------
        ValueError
            If ``filename`` is not a STAR file, has no particle block or
            coordinates, or carries RELION subtomogram orientations.
        """
        _require_star(filename)
        data = read_star(filename, delimiter=delimiter)

        # data_ holds the particles only when data_particles does not, as in Warp.
        ret = data.pop("data_particles", None)
        if ret is None:
            ret = data.pop("data_", None)
        if ret is None:
            raise ValueError(
                f"{filename} has neither a data_particles nor a data_ block."
            )

        has_v4 = all(key in ret for key in _VOXEL_COLUMNS)
        has_v5 = all(key in ret for key in _ANGSTROM_COLUMNS)
        if has_v4 and has_v5:
            warnings.warn(
                "STAR file contains both coordinate conventions; using voxel "
                "coordinates and dropping centered Angstrom coordinates.",
                stacklevel=2,
            )
        if has_v4:
            keys = _VOXEL_COLUMNS
            space = "voxel"
        elif has_v5:
            keys = _ANGSTROM_COLUMNS
            space = "centered_angstroms"
        else:
            raise ValueError(
                f"File format not recognized. Need either {_VOXEL_COLUMNS} or {_ANGSTROM_COLUMNS}."
            )
        translation = np.vstack(tuple(ret[x] for x in keys)).astype(np.float32).T

        subtomogram = [
            ret.get(f"_rlnTomoSubtomogram{x}", [0]) for x in ("Rot", "Tilt", "Psi")
        ]
        if np.any(np.asarray(np.concatenate(subtomogram), dtype=float)):
            raise ValueError(
                f"{filename} has RELION subtomogram orientations, which pytme does "
                "not support."
            )

        # RELION keeps refined shifts apart from the coordinate.
        consumed = set()
        origin = [f"_rlnOrigin{x}Angst" for x in "XYZ"]
        if all(key in ret for key in origin):
            shift = np.vstack([ret[key] for key in origin]).astype(np.float32).T
            if space == "centered_angstroms":
                translation, consumed = translation - shift, set(origin)
            elif np.any(shift):
                warnings.warn(
                    f"{filename} has _rlnOrigin shifts, which are not applied to "
                    "RELION 4 coordinates.",
                    stacklevel=2,
                )

        default_angle = np.zeros(translation.shape[0], dtype=np.float32)
        angles = np.asarray(
            [ret.get(key, default_angle) for key in _ANGLE_COLUMNS], dtype=np.float32
        ).T

        consumed_keys = (
            set(_VOXEL_COLUMNS + _ANGSTROM_COLUMNS + _ANGLE_COLUMNS) | consumed
        )
        columns = {
            key: parse_column(val)
            for key, val in ret.items()
            if key not in consumed_keys
        }

        frame = data.pop("data_pytme", None)
        if frame is not None:
            frame = Frame.from_block(frame)

        return cls.from_arrays(
            translation,
            angles,
            columns=columns,
            frame=frame,
            blocks=data,
            space=space,
        )
