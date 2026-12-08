"""
Acquisition geometry and per-tilt metadata for tomographic filters.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import dataclasses
import warnings
from dataclasses import KW_ONLY, dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["AXES", "TiltGeometry", "TiltSeries"]

AXES = {"x": 0, "y": 1, "z": 2}
_OPTICS = ("acceleration_voltage", "spherical_aberration", "amplitude_contrast")

# Held in degrees, converted to rad by :py:meth:`TiltSeries.ctf_parameters`.
_CTF_ANGLES = ("astigmatism_angle", "phase_shift")
_CTF_COLUMNS = ("defocus", "defocus_delta") + _CTF_ANGLES
_PER_TILT = ("exposure", "use_tilt") + _CTF_COLUMNS


def _column(
    value: ArrayLike | None, name: str, *, dtype: type = np.float32
) -> np.ndarray | None:
    if value is None:
        return None
    value = np.atleast_1d(np.asarray(value, dtype=dtype))
    if value.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {value.shape}")
    return value


def _either(name: str, mine: ArrayLike | None, theirs: ArrayLike | None):
    """Return non-None value; raise if both are provided and differ."""
    if mine is None:
        return theirs
    if theirs is not None and not np.allclose(
        np.asarray(mine, dtype=np.float64),
        np.asarray(theirs, dtype=np.float64),
        atol=1e-6,
    ):
        raise ValueError(f"'{name}' is set in both inputs and they disagree")
    return mine


def _axis_index(name: str) -> int:
    if name not in AXES:
        raise ValueError(f"Unknown axis '{name}', expected one of {sorted(AXES)}")
    return AXES[name]


def _rot_about_axis(axis: int, angle: float) -> np.ndarray:
    """Rotation matrix about a coordinate axis, angle in degrees."""
    from ..rotations import euler_to_matrix

    angles = tuple(0 if i != axis else angle for i in range(3))
    return euler_to_matrix(angles, seq="xyz")


@dataclass(frozen=True, eq=False)
class TiltGeometry:
    """
    Per-tilt acquisition geometry.

    Parameters
    ----------
    angles : np.ndarray, optional
        Tilt angles in degrees. None until a file states them.
    tilt_axis : str, optional
        Array axis the specimen rotates about, ``"y"`` by default.
    beam : str, optional
        Array axis the beam travels along at zero tilt, ``"z"`` by default.
    axis_angle : np.ndarray, optional
        In-plane rotation of the tilt axis in the micrograph, in degrees per tilt.
        None when no file states it.
    level_x : float, optional
        Stage levelling about the sweep axis in degrees.
    level_y : float, optional
        Stage levelling about the tilt axis in degrees.
    angle_offset : float, optional
        AreTomo3's AlphaOffset in degrees, already contained in ``angles``.
    defocus_handedness : float, optional
        1 or -1, the sign relating a position along the beam to its defocus.
        None when no file states it.
    """

    angles: np.ndarray | None = None
    _: KW_ONLY
    tilt_axis: str = "y"
    beam: str = "z"
    axis_angle: np.ndarray | None = None
    level_x: float = 0.0
    level_y: float = 0.0
    angle_offset: float = 0.0
    defocus_handedness: float | None = None

    def __post_init__(self):
        if _axis_index(self.tilt_axis) == _axis_index(self.beam):
            raise ValueError("tilt_axis and beam must be distinct")

        object.__setattr__(self, "level_x", float(self.level_x))
        object.__setattr__(self, "level_y", float(self.level_y))
        object.__setattr__(self, "angle_offset", float(self.angle_offset))

        object.__setattr__(self, "angles", _column(self.angles, "angles"))
        object.__setattr__(self, "axis_angle", _column(self.axis_angle, "axis_angle"))

        if self.defocus_handedness is not None:
            object.__setattr__(
                self, "defocus_handedness", float(self.defocus_handedness)
            )
            if self.defocus_handedness not in (1.0, -1.0):
                raise ValueError(
                    f"defocus_handedness must be 1 or -1, got "
                    f"{self.defocus_handedness}. It is a sign, not a scale."
                )

        # Either may be unset, so lengths are only compared when both are set.
        has_angles = self.angles is not None and self.axis_angle is not None
        if has_angles and self.axis_angle.size != self.angles.size:
            raise ValueError(
                f"axis_angle has length {self.axis_angle.size}, "
                f"expected {self.angles.size}"
            )

    @property
    def n_tilts(self) -> int:
        """Number of tilts, 0 without angles."""
        return 0 if self.angles is None else int(self.angles.size)

    @property
    def beam_axis(self) -> int:
        """Array axis the beam travels along."""
        return _axis_index(self.beam)

    @property
    def rotation_axis(self) -> int:
        """Array axis the specimen rotates about."""
        return _axis_index(self.tilt_axis)

    @property
    def sweep_axis(self) -> int:
        """Array axis the beam direction sweeps toward as the specimen tilts."""
        return min(i for i in range(3) if i not in (self.rotation_axis, self.beam_axis))

    @property
    def sweep_sense(self) -> float:
        """Sign relating a positive tilt to motion toward ``+sweep_axis``."""
        unit = np.eye(3)
        cross = np.cross(unit[self.rotation_axis], unit[self.beam_axis])
        return float(cross[self.sweep_axis])

    def defocus_sign(self) -> float:
        """Sign of the defocus change per position along the beam."""
        # Warp calls this ``AreAnglesInverted``, AreTomo3 ``m_iHandedness``.
        if self.defocus_handedness is None:
            return 1.0
        return self.defocus_handedness

    def tilt_angles(self) -> np.ndarray:
        """
        Acquisition tilt angles in degrees, without ``level_y``.

        Raises
        ------
        ValueError
            If the geometry holds no angles.
        """
        if self.angles is None:
            raise ValueError(
                "TiltGeometry has no tilt angles. "
                "Merge it with a record containing them."
            )
        return np.asarray(self.angles, dtype=np.float64)

    def rotations(self) -> np.ndarray:
        """
        Slice-to-volume rotations with shape ``(n, 3, 3)``, applied as ``R @ v``.

        Physical, with ``level_x`` and ``level_y`` included. Assumes the
        reconstruction has aligned the tilt axis, so ``axis_angle`` is not applied.
        """
        angles = self.tilt_angles() + self.level_y
        sense = self.sweep_sense
        rotations = np.stack(
            [_rot_about_axis(self.rotation_axis, sense * angle) for angle in angles]
        )
        # Apply inverse leveling after the tilt to map slice coordinates into the volume.
        return _rot_about_axis(self.sweep_axis, -sense * self.level_x) @ rotations

    def replace(self, **kwargs) -> "TiltGeometry":
        """Copy this :class:`TiltGeometry` with the specified fields replaced."""
        return dataclasses.replace(self, **kwargs)


def _merge_geometry(
    mine: TiltGeometry | None, theirs: TiltGeometry | None, use_tilt: np.ndarray | None
) -> TiltGeometry | None:
    """Combine the geometries of two records of the same acquisition."""
    if mine is None or theirs is None:
        return mine if mine is not None else theirs

    # The result keeps the reference's angles, those with a stated offset if any.
    mine, theirs = sorted(
        (mine, theirs), key=lambda g: (g.angles is None, not g.angle_offset)
    )

    if mine.angles is not None and theirs.angles is not None:
        mine_angles, their_angles = mine.tilt_angles(), theirs.tilt_angles()
        if mine_angles.size != their_angles.size:
            raise ValueError(
                f"Tilt angle counts differ, {mine_angles.size} against "
                f"{their_angles.size}, the two files do not describe the same "
                "acquisition"
            )

        # Unused tilts, such as AreTomo3 dark views, need not agree.
        if use_tilt is not None and use_tilt.any():
            mine_angles, their_angles = mine_angles[use_tilt], their_angles[use_tilt]

        # Ctfplotter and mdoc round to 0.01 degrees, _TLT.txt omits the offset.
        candidates = (mine_angles, mine_angles - mine.angle_offset)
        if not any(np.allclose(x, their_angles, atol=0.05) for x in candidates):
            # Warp meeting IMOD angles.
            if any(np.allclose(-x, their_angles, atol=0.05) for x in candidates):
                raise ValueError(
                    "Tilt angles agree only up to sign. Negate those of the file "
                    "that does not belong to the reconstruction"
                )

            # AreTomo3's IMOD export adds its AlphaOffset to _st.tlt but not _ctf.txt.
            shift = their_angles - mine_angles
            if np.ptp(shift) <= 0.1:
                raise ValueError(
                    f"Tilt angles differ by a constant {np.mean(shift):.2f} degrees, "
                    "an angle offset applied in only one file"
                )
            raise ValueError(
                "Tilt angles differ, the two files do not describe the same acquisition"
            )

    stated = {
        name: _either(name, getattr(mine, name), getattr(theirs, name))
        for name in ("axis_angle", "defocus_handedness")
    }

    # These default to zero. During merging, we treat zero as unspecified.
    for name in ("level_x", "level_y", "angle_offset"):
        level = _either(
            name, getattr(mine, name) or None, getattr(theirs, name) or None
        )
        stated[name] = level or 0.0
    return mine.replace(**stated)


@dataclass(frozen=True, kw_only=True, eq=False)
class TiltSeries:
    """
    Per-tilt CTF and exposure record, and the geometry it was acquired with.

    Per-tilt columns are one-dimensional. Every field is optional, None
    meaning no file stated it.

    Parameters
    ----------
    geometry : TiltGeometry, optional
        Acquisition geometry.
    exposure : np.ndarray, optional
        Exposure accumulated before each tilt in e/Å^2.
    use_tilt : np.ndarray, optional
        Whether each tilt is used.
    defocus : np.ndarray, optional
        Mean defocus per tilt in Å, positive for underfocus.
    defocus_delta : np.ndarray, optional
        Half the difference of the two defocus values per tilt in Å.
    astigmatism_angle : np.ndarray, optional
        Direction of the larger defocus per tilt in degrees, in the micrograph.
    phase_shift : np.ndarray, optional
        Phase shift per tilt in degrees.
    acceleration_voltage : float, optional
        Acceleration voltage in kV.
    spherical_aberration : float, optional
        Spherical aberration in Å.
    amplitude_contrast : float, optional
        Amplitude contrast as a fraction.
    """

    geometry: TiltGeometry | None = None
    exposure: np.ndarray | None = None
    use_tilt: np.ndarray | None = None
    defocus: np.ndarray | None = None
    defocus_delta: np.ndarray | None = None
    astigmatism_angle: np.ndarray | None = None
    phase_shift: np.ndarray | None = None
    acceleration_voltage: float | None = None
    spherical_aberration: float | None = None
    amplitude_contrast: float | None = None

    def __post_init__(self):
        # Without a geometry, e.g. a CTFFIND4-only record, the present columns
        # still have to agree with each other.
        n = None
        if self.geometry is not None and self.geometry.angles is not None:
            n = self.geometry.n_tilts

        for name in _PER_TILT:
            dtype = bool if name == "use_tilt" else np.float32
            value = _column(getattr(self, name), name, dtype=dtype)
            if value is None:
                continue

            if n is None:
                n = value.size
            elif value.size != n:
                raise ValueError(
                    f"Column '{name}' has length {value.size}, expected {n}"
                )
            object.__setattr__(self, name, value)

    def _astigmatic(self) -> bool:
        # An angle of zero is a direction too, so the delta decides.
        return self.defocus_delta is not None and bool(np.any(self.defocus_delta))

    def astigmatism_unplaceable(self) -> bool:
        """Whether astigmatism is stated without a tilt axis angle to place it."""
        if not self._astigmatic():
            return False
        return self.geometry is None or self.geometry.axis_angle is None

    def astigmatism_volume_frame(self) -> np.ndarray | None:
        """
        Astigmatism angle in degrees, rotated from the detector into the volume frame.

        None without astigmatism or without a tilt axis angle, see
        :py:meth:`astigmatism_unplaceable`.
        """
        if self.astigmatism_angle is None or not self._astigmatic():
            return None
        if self.astigmatism_unplaceable():
            return None
        return self.astigmatism_angle - self.geometry.axis_angle

    def ctf_parameters(self) -> dict:
        """
        Keyword arguments for :py:class:`~tme.filters.ctf.CTF`, angles in radians.

        Unplaceable astigmatism is dropped with a warning.

        Raises
        ------
        ValueError
            If the record has no tilt angles.
        """
        self.require_complete()

        parameters = {name: getattr(self, name) for name in _CTF_COLUMNS}
        parameters["astigmatism_angle"] = self.astigmatism_volume_frame()
        if self.astigmatism_unplaceable():
            # defocus holds the mean, dropping delta leaves an isotropic CTF.
            parameters["defocus_delta"] = None
            warnings.warn(
                "Astigmatism was estimated but no file states the tilt axis "
                "angle it would be placed with, so the defocus pair is "
                "averaged and astigmatism is not modelled. Results degrade "
                "with the strength of the astigmatism. Add a file carrying "
                "the tilt axis angle, an AreTomo3 .aln or a Warp/M XML.",
                stacklevel=2,
            )
        parameters.update({name: getattr(self, name) for name in _OPTICS})
        parameters = {k: v for k, v in parameters.items() if v is not None}

        for name in _CTF_ANGLES:
            if name in parameters:
                parameters[name] = np.radians(parameters[name])
        return parameters

    def require_complete(self) -> None:
        """Raise if this record has no tilt angles."""
        if self.geometry is None or self.geometry.angles is None:
            raise ValueError(
                "TiltSeries has no tilt angles. Add an angle file to --tilt-file, "
                "or merge with a record containing angles."
            )

    @property
    def n_tilts(self) -> int:
        """Number of tilts, 0 without a geometry."""
        return self.geometry.n_tilts if self.geometry is not None else 0

    def used(self) -> "TiltSeries":
        """Return a :class:`TiltSeries` with the tilts selected by ``use_tilt``."""
        if self.use_tilt is None:
            return self
        keep = np.asarray(self.use_tilt, dtype=bool)
        columns = {
            name: np.asarray(getattr(self, name))[keep]
            for name in _PER_TILT
            if getattr(self, name) is not None
        }
        columns["use_tilt"] = None

        geometry = self.geometry
        if geometry is not None and geometry.angles is not None:
            axis = geometry.axis_angle
            geometry = geometry.replace(
                angles=geometry.angles[keep],
                axis_angle=None if axis is None else axis[keep],
            )
        return self.replace(geometry=geometry, **columns)

    @classmethod
    def from_file(cls, filename: str) -> "TiltSeries":
        """
        Read a tilt series from a metadata file.

        Supported formats are:

            +-------+---------------------------------------------------------+
            | .star | Warp tomostar, RELION or STOPGAP wedgelist              |
            +-------+---------------------------------------------------------+
            | .xml  | Warp/M XML                                              |
            +-------+---------------------------------------------------------+
            | .*    | AreTomo3 .aln, _TLT.txt or _CTF.txt, IMOD defocus,      |
            |       | plain text angles, '# fields:' tables or CTFFIND4/5,    |
            |       | detected by content                                     |
            +-------+---------------------------------------------------------+

        Returns
        -------
        TiltSeries
            Tilt metadata read from the file.
        """
        from .tilts_formats import read

        return read(filename)

    def merge(self, other: "TiltSeries") -> "TiltSeries":
        """
        Combine two records of the same acquisition, e.g., angles and CTF files.

        Parameters
        ----------
        other : TiltSeries
            Record to merge with this one.

        Returns
        -------
        TiltSeries
            Combined tilt metadata.

        Raises
        ------
        ValueError
            If both records set a value and they disagree.
        """
        merged = {
            name: _either(name, getattr(self, name), getattr(other, name))
            for name in _PER_TILT + _OPTICS
        }

        geometries = [self.geometry, other.geometry]
        axes = [None if x is None else x.axis_angle for x in geometries]
        stating = [x.astigmatism_angle is not None for x in (self, other)]
        disagree = all(x is not None for x in axes) and not np.allclose(
            *axes, atol=1e-6
        )

        # The axis angle only orients the astigmatism, measured in its file's frame.
        if disagree and any(stating):
            warnings.warn(
                "Tilt axis angles differ between the inputs, using those of the "
                "file stating the astigmatism.",
                stacklevel=2,
            )
            drop = 1 if all(stating) else stating.index(False)
            geometries[drop] = geometries[drop].replace(axis_angle=None)

        merged["geometry"] = _merge_geometry(*geometries, use_tilt=merged["use_tilt"])
        return TiltSeries(**merged)

    def replace(self, **kwargs) -> "TiltSeries":
        """Copy this :class:`TiltSeries` with the specified fields replaced."""
        return dataclasses.replace(self, **kwargs)
