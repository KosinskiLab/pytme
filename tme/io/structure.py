"""
Atomic structures and their discretization onto a grid.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import dataclasses
import re
import warnings
from collections import namedtuple
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import groupby
from os.path import basename, splitext

import numpy as np

from ..core.geometry import anchor
from ..core.interpolate import splat
from ._files import quote, strip_gz
from .density import Density
from .parser import GROParser, MMCIFParser, PDBParser

__all__ = ["Structure", "is_structure_file"]


@dataclass(frozen=True, repr=False, eq=False)
class Structure:
    """
    Atomic coordinates and annotations for a molecular structure.

    Each row of ``atom_coordinate`` gives the position of one atom. The same
    index in the other arrays gives its name, element, residue, chain, and
    other annotations. Use these arrays to select subsets of atoms, or use
    :meth:`to_density` to map the structure onto a regular grid.

    :meth:`from_file` and :meth:`to_file` support PDB (``.pdb``), PDBx/mmCIF
    (``.cif``), and GROMACS (``.gro``) files.

    Parameters
    ----------
    record_type : np.ndarray
        Record type per atom such as ATOM, ``(n,)``.
    atom_serial_number : np.ndarray
        Serial number per atom, ``(n,)``.
    atom_name : np.ndarray
        Atom name per atom, ``(n,)``.
    atom_coordinate : np.ndarray
        Atom coordinates, ``(n, d)``.
    alternate_location_indicator : np.ndarray
        Alternate location per atom, ``(n,)``.
    residue_name : np.ndarray
        Residue name per atom, ``(n,)``.
    chain_identifier : np.ndarray
        Chain per atom, ``(n,)``.
    residue_sequence_number : np.ndarray
        Residue number per atom, ``(n,)``.
    code_for_residue_insertion : np.ndarray
        Insertion code per atom, ``(n,)``.
    occupancy : np.ndarray
        Occupancy per atom, ``(n,)``.
    temperature_factor : np.ndarray
        B-factor per atom, ``(n,)``.
    segment_identifier : np.ndarray
        Segment per atom, ``(n,)``.
    element_symbol : np.ndarray
        Element per atom, ``(n,)``.
    charge : np.ndarray
        Charge per atom, ``(n,)``.
    metadata : dict
        File-level information.

    References
    ----------
    - `wwPDB PDB format specification
      <https://www.wwpdb.org/documentation/file-format-content/format33/v3.3.html>`__
    - `wwPDB PDBx/mmCIF user guide
      <https://mmcif.wwpdb.org/docs/user-guide/guide.html>`__
    - `GROMACS GRO format documentation
      <https://manual.gromacs.org/current/reference-manual/file-formats.html#gro>`__

    Examples
    --------
    Subset by atom index, index sequence or boolean mask

    >>> from tme.io import Structure
    >>> structure = Structure.from_file("test.pdb")
    >>> first = structure[0]
    >>> pair = structure[(1, 2)]
    >>> carbons = structure[structure.element_symbol == "C"]
    """

    record_type: np.ndarray
    atom_serial_number: np.ndarray
    atom_name: np.ndarray
    atom_coordinate: np.ndarray
    alternate_location_indicator: np.ndarray
    residue_name: np.ndarray
    chain_identifier: np.ndarray
    residue_sequence_number: np.ndarray
    code_for_residue_insertion: np.ndarray
    occupancy: np.ndarray
    temperature_factor: np.ndarray
    segment_identifier: np.ndarray
    element_symbol: np.ndarray
    charge: np.ndarray
    metadata: dict

    def __post_init__(self):
        """
        Raises
        ------
        ValueError
            If an array field does not match the number of atoms.
        """
        for attribute in self.__dict__:
            value = getattr(self, attribute)
            target_type = self.__annotations__.get(attribute, None)
            if target_type == np.ndarray:
                object.__setattr__(self, attribute, np.atleast_1d(np.array(value)))

        n_atoms = self.atom_coordinate.shape[0]
        for attribute in self.__dict__:
            value = getattr(self, attribute)
            if not isinstance(value, np.ndarray):
                continue
            if value.shape[0] != n_atoms:
                raise ValueError(
                    f"Expected shape of {attribute}: {n_atoms}, got {value.shape[0]}."
                )

        # dataclasses.replace passes fields through by reference, so copy before
        # _populate_metadata mutates in place.
        object.__setattr__(
            self, "metadata", self._populate_metadata(dict(self.metadata))
        )

    def __getitem__(
        self, indices: int | np.integer | slice | Sequence[int] | np.ndarray
    ) -> "Structure":
        """
        Subset by atom index, slice, index sequence or boolean mask.

        Metadata is recomputed, so file-level entries such as ``filepath`` are
        dropped.
        """
        if not isinstance(indices, slice):
            indices = np.atleast_1d(indices)

        kwargs = {
            field.name: getattr(self, field.name)[indices]
            for field in dataclasses.fields(self)
            if field.name != "metadata"
        }
        return self.__class__(**kwargs, metadata={})

    def __repr__(self):
        unique_chains = "-".join(
            [
                ",".join([str(x) for x in entity])
                for entity in self.metadata["unique_chains"]
            ]
        )
        min_atom = np.min(self.atom_serial_number)
        max_atom = np.max(self.atom_serial_number)
        n_atom = self.atom_serial_number.size

        min_residue = np.min(self.residue_sequence_number)
        max_residue = np.max(self.residue_sequence_number)
        n_residue = np.unique(self.residue_sequence_number).size

        repr_str = (
            f"Structure object at {id(self)}\n"
            f"Unique Chains: {unique_chains}, "
            f"Atom Range: {min_atom}-{max_atom} [N = {n_atom}], "
            f"Residue Range: {min_residue}-{max_residue} [N = {n_residue}]"
        )
        return repr_str

    def copy(self) -> "Structure":
        """Return a deep copy of this :class:`Structure`."""
        return deepcopy(self)

    def replace(self, **kwargs) -> "Structure":
        """Return a copy of this :class:`Structure` with the given fields replaced."""
        return dataclasses.replace(self, **kwargs)

    def _populate_metadata(self, metadata: dict) -> dict:
        """Add ``weight``, ``chain_weight``, ``unique_chains`` and ``chain_range``."""
        unknown = sorted({str(x) for x in self.element_symbol if x not in _ELEMENTS})
        if unknown:
            warnings.warn(f"Unknown elements {unknown} are given zero weight.")
        metadata["weight"] = np.sum(
            [_ELEMENTS[atype].atomic_weight for atype in self.element_symbol]
        )

        label, idx, chain = np.unique(
            self.chain_identifier, return_inverse=True, return_index=True
        )
        chain_weight = np.bincount(
            chain,
            [_ELEMENTS[atype].atomic_weight for atype in self.element_symbol],
        )
        labels = self.chain_identifier[idx]
        metadata["chain_weight"] = {key: val for key, val in zip(labels, chain_weight)}

        # Group non-unique chains in separate lists in metadata["unique_chains"]
        metadata["unique_chains"], temp = [], {}
        for chain_label in label:
            index = len(metadata["unique_chains"])
            chain_sequence = "".join(
                [
                    str(y)
                    for y in self.element_symbol[
                        np.where(self.chain_identifier == chain_label)
                    ]
                ]
            )
            if chain_sequence not in temp:
                temp[chain_sequence] = index
                metadata["unique_chains"].append([chain_label])
                continue
            idx = temp.get(chain_sequence)
            metadata["unique_chains"][idx].append(chain_label)

        filtered_data = [
            (label, integer)
            for label, integer in zip(
                self.chain_identifier, self.residue_sequence_number
            )
        ]
        filtered_data = sorted(filtered_data, key=lambda x: x[0])
        metadata["chain_range"] = {}
        for label, values in groupby(filtered_data, key=lambda x: x[0]):
            values = [int(x[1]) for x in values]
            metadata["chain_range"][label] = (min(values), max(values))

        return metadata

    @classmethod
    def from_file(
        cls,
        filename: str,
        *,
        keep_non_atom_records: bool = False,
        filter_by_elements: set | None = None,
        filter_by_residues: set | None = None,
    ) -> "Structure":
        """
        Read an atomic structure file.

        Parameters
        ----------
        filename : str
            Input file. Supported extensions are:

            +------+-------------------------------------------------------------+
            | .pdb | Reads a PDB file                                            |
            +------+-------------------------------------------------------------+
            | .cif | Reads an mmCIF file                                         |
            +------+-------------------------------------------------------------+
            | .gro | Reads a Gromos87 formatted file                             |
            +------+-------------------------------------------------------------+

            Each may be gzipped with a further ``.gz``.
        keep_non_atom_records : bool, optional
            Keep records other than ATOM, e.g. HETATM.
        filter_by_elements : set, optional
            Elements to keep. Defaults to all.
        filter_by_residues : set, optional
            Residues to keep. Defaults to all.

        Returns
        -------
        Structure

        Raises
        ------
        ValueError
            If the extension is not supported.
        """
        _, file_extension = splitext(basename(strip_gz(filename).lower()))
        _formats = _readers()
        func = _formats.get(file_extension)
        if func is None:
            formats = ",".join([f"'{x}'" for x in _formats.keys()])
            raise ValueError(
                f"Files with extension {file_extension} are not supported. "
                f"Supported filetypes are {formats}."
            )

        data = func(filename)
        keep = np.ones(data["element_symbol"].size, dtype=bool)
        if filter_by_elements:
            keep = np.logical_and(
                keep,
                np.isin(data["element_symbol"], np.array(list(filter_by_elements))),
            )
        if filter_by_residues:
            keep = np.logical_and(
                keep, np.isin(data["residue_name"], np.array(list(filter_by_residues)))
            )
        if not keep_non_atom_records:
            keep = np.logical_and(keep, data["record_type"] == "ATOM")

        for key in data:
            if keep.sum() == keep.size:
                break

            if key == "metadata":
                continue
            if isinstance(data[key], np.ndarray):
                data[key] = data[key][keep]
            else:
                data[key] = [x for x, flag in zip(data[key], keep) if flag]

        data["metadata"]["filepath"] = filename

        return cls(**data)

    def to_file(self, filename: str) -> None:
        """
        Write the structure to disk.

        Parameters
        ----------
        filename : str
            Output path. Supported extensions are

            +------+-------------------------------------------------------------+
            | .pdb | Creates a PDB file                                          |
            +------+-------------------------------------------------------------+
            | .cif | Creates an mmCIF file                                       |
            +------+-------------------------------------------------------------+
            | .gro | Creates a Gromos87 file                                     |
            +------+-------------------------------------------------------------+

        Raises
        ------
        ValueError
            If the extension is not supported.
        """
        _, file_extension = splitext(basename(filename.lower()))
        _formats = {
            ".pdb": _to_pdb,
            ".cif": _to_mmcif,
            ".gro": _to_gro,
        }
        func = _formats.get(file_extension)
        if func is None:
            formats = ",".join([f"'{x}'" for x in _formats.keys()])
            raise ValueError(
                f"Supported filetypes are {formats} - got {file_extension}."
            )

        if np.any(np.vectorize(len)(self.chain_identifier) > 1) and func == _to_pdb:
            warnings.warn("Chain identifiers longer than one will be shortened.")

        with open(filename, mode="w", encoding="utf-8") as ofile:
            _ = ofile.write(func(self))

    def subset_by_chain(self, chain: str | None = None) -> "Structure":
        """
        Atoms of ``chain``.

        Parameters
        ----------
        chain : str, optional
            Chain identifier, or several separated by commas, e.g. ``'A,B,CE'``.
            Defaults to all chains.

        Returns
        -------
        Structure
        """
        chain = np.unique(self.chain_identifier) if chain is None else chain.split(",")
        keep = np.isin(self.chain_identifier, chain)
        return self[keep]

    def subset_by_range(
        self,
        start: int,
        stop: int,
        chain: str | None = None,
    ) -> "Structure":
        """
        Atoms with residue sequence numbers in ``[start, stop]``.

        Parameters
        ----------
        start : int
            First residue sequence number.
        stop : int
            Last residue sequence number, inclusive.
        chain : str, optional
            Chain identifier, or several separated by commas. Defaults to all chains.

        Returns
        -------
        Structure
        """
        ret = self.subset_by_chain(chain=chain)
        keep = np.logical_and(
            ret.residue_sequence_number >= start, ret.residue_sequence_number <= stop
        )
        return ret[keep]

    def center_of_mass(self, weight_type: str = "atomic_weight") -> np.ndarray:
        """
        Center of mass in units of :py:attr:`Structure.atom_coordinate`.

        Parameters
        ----------
        weight_type : str, optional
            ``atomic_weight``, ``atomic_number`` or ``equal``.

        Returns
        -------
        np.ndarray
            Center of mass with shape ``(d,)``.

        Raises
        ------
        ValueError
            If ``weight_type`` is not supported.
        """
        weights = self._get_atom_weights(self.element_symbol, weight_type)
        return np.dot(self.atom_coordinate.T, weights) / np.sum(weights)

    def rigid_transform(
        self,
        rotation: np.ndarray,
        translation: np.ndarray = None,
    ) -> "Structure":
        """
        Rotate about the center of mass and translate the atom coordinates.

        Parameters
        ----------
        rotation : np.ndarray
            Rotation to apply. Coordinates transform as
            ``rotation.T @ coordinates``.
        translation : np.ndarray, optional
            Translation applied after rotation, zero by default.

        Returns
        -------
        Structure
        """
        # to_density(center) puts center at shape // 2, so this agrees with matching.
        center = self.center_of_mass()
        shift = center if translation is None else np.add(center, translation)
        coordinates = (self.atom_coordinate - center) @ np.asarray(rotation)

        return self.replace(
            atom_coordinate=(coordinates + shift).astype(self.atom_coordinate.dtype)
        )

    def _position_to_vdw_sphere(
        self,
        positions: Sequence[float] | np.ndarray,
        atoms: Sequence[str] | np.ndarray,
        spacing: Sequence[float] | np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Add binary van der Waals spheres of ``atoms`` at ``positions`` to ``out``."""
        index_dict, vdw_rad, shape = {}, {}, out.shape
        for atom_index, atom_position in enumerate(positions):
            atom_type = atoms[atom_index]
            if atom_type not in index_dict.keys():
                atom_vdwr = np.ceil(
                    np.divide(_ELEMENTS[atom_type].vdwr, (spacing * 100))
                ).astype(int)

                vdw_rad[atom_type] = atom_vdwr
                atom_slice = tuple(slice(-k, k + 1) for k in atom_vdwr)
                distances = np.linalg.norm(
                    np.divide(
                        np.mgrid[atom_slice],
                        atom_vdwr.reshape((-1,) + (1,) * out.ndim),
                    ),
                    axis=0,
                )
                index_dict[atom_type] = (distances <= 1).astype(out.dtype)

            footprint = index_dict[atom_type]
            start = np.maximum(np.subtract(atom_position, vdw_rad[atom_type]), 0)
            stop = np.minimum(np.add(atom_position, vdw_rad[atom_type]) + 1, shape)
            out_slice = tuple(slice(*coord) for coord in zip(start, stop))

            start_index = np.maximum(-np.subtract(atom_position, vdw_rad[atom_type]), 0)
            stop_index = np.add(
                footprint.shape,
                np.minimum(
                    np.subtract(shape, np.add(atom_position, vdw_rad[atom_type]) + 1), 0
                ),
            )
            index_slice = tuple(slice(*coord) for coord in zip(start_index, stop_index))
            out[out_slice] += footprint[index_slice]

    def _get_atom_weights(
        self,
        atoms: Sequence[str] | np.ndarray | None = None,
        weight_type: str = "atomic_weight",
    ) -> Sequence[float] | np.ndarray:
        atoms = self.element_symbol if atoms is None else atoms
        match weight_type:
            case "atomic_weight":
                weight = [_ELEMENTS[atom].atomic_weight for atom in atoms]
            case "atomic_number":
                weight = [_ELEMENTS[atom].atomic_number for atom in atoms]
            case "equal":
                weight = np.ones(len(atoms))
            case _:
                raise ValueError(
                    "weight_type can be 'atomic_weight', 'atomic_number' or 'equal'."
                )
        return weight

    def to_density(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        spacing: tuple[float, ...] | None = None,
        origin: tuple[float, ...] | None = None,
        chain: str | None = None,
        weight_type: str = "atomic_weight",
        center: bool = False,
    ) -> Density:
        """
        Discretize the class instance on a grid.

        Parameters
        ----------
        shape : tuple of int, optional
            Output shape in xyz order. Defaults to extending from ``origin``
            to the largest atom coordinate along each axis. If omitted, atoms
            below ``origin`` along any axis raise a ValueError. With an explicit
            shape, out-of-bounds atoms are excluded with a warning.
        spacing : tuple of float, optional
            Grid spacing in units of :py:attr:`Structure.atom_coordinate`.
            Defaults to 1.
        origin : tuple of float, optional
            Coordinate of grid index zero in xyz order. Defaults to the minimum
            atom coordinate.
        chain : str, optional
            Chain identifier, or several separated by commas. Defaults to all.
        weight_type : str, optional
            Weight given to individual atoms. Supported weights are:

            +----------------------------+---------------------------------------+
            | atomic_weight              | Element weight, trilinear point mass  |
            +----------------------------+---------------------------------------+
            | atomic_number              | Atomic number, trilinear point mass   |
            +----------------------------+---------------------------------------+
            | van_der_waals_radius       | Binary van der Waals spheres          |
            +----------------------------+---------------------------------------+
        center : bool, optional
            Put the center of mass on the center voxel of a box holding every
            rotation. Derives ``shape`` and ``origin``, which must then be None.

        Returns
        -------
        Density
            Density of the selected atoms on the requested or inferred grid.

        Raises
        ------
        ValueError
            If ``weight_type`` is not supported, ``center`` is combined with
            ``shape`` or ``origin``, ``spacing`` does not match the coordinate
            dimension, or ``shape`` is omitted and atoms lie below ``origin``.

        Examples
        --------
        Pass ``spacing`` and ``origin`` of a map, e.g. from EMDB, to align
        the output with it.

        >>> from tme.io import Density, Structure
        >>> structure = Structure.from_file("5khe.cif")
        >>> emdb = Density.from_file("emd_map.mrc")
        >>> density = structure.to_density(spacing=emdb.spacing, origin=emdb.origin)
        """
        _weight_types = {
            "atomic_weight",
            "atomic_number",
            "van_der_waals_radius",
        }
        _weight_string = ",".join([f"'{x}'" for x in _weight_types])
        if weight_type not in _weight_types:
            raise ValueError(f"weight_type needs to be in {_weight_string}")

        if spacing is None:
            spacing = np.ones(self.atom_coordinate.shape[1])
        spacing = np.asarray(spacing, dtype=np.float64)
        if spacing.size == 1:
            spacing = np.repeat(spacing, self.atom_coordinate.shape[1])
        elif spacing.size != self.atom_coordinate.shape[1]:
            raise ValueError(
                "spacing should be a single value or an array of size "
                f"{self.atom_coordinate.shape[1]}."
            )

        temp = self.subset_by_chain(chain=chain)
        if center:
            if shape is not None or origin is not None:
                raise ValueError(
                    "center derives shape and origin, so neither can be given."
                )
            shape, origin = _centered_box(temp, spacing)

        positions, valid, _shape, origin = _coordinate_to_position(
            coordinates=temp.atom_coordinate,
            shape=shape,
            spacing=spacing,
            origin=origin,
        )
        positions = positions[valid]
        atoms = temp.element_symbol[valid]
        if weight_type in ("atomic_weight", "atomic_number"):
            weights = np.array(
                temp._get_atom_weights(atoms=atoms, weight_type=weight_type)
            )
            out = np.array(splat(positions, weights, _shape))
        else:
            out = np.zeros(_shape, dtype=np.float32)
            self._position_to_vdw_sphere(
                np.rint(positions).astype(int), atoms, spacing, out
            )
        return Density(
            data=out,
            spacing=tuple(spacing),
            origin=tuple(origin),
        )

    def align_to_axis(
        self,
        *,
        coordinates: np.ndarray = None,
        axis: int = 2,
        flip: bool = False,
        eigenvector_index: int = 0,
    ):
        """
        Rotation aligning a principal axis with a coordinate axis.

        Parameters
        ----------
        coordinates : np.ndarray, optional
            Point cloud of shape ``(n, 3)``, the atom coordinates by default.
        axis : int, optional
            Target axis, 2 by default.
        flip : bool, optional
            Align with the negative direction of the axis.
        eigenvector_index : int, optional
            Eigenvector to align, sorted by descending eigenvalue.

        Returns
        -------
        np.ndarray
            Rotation matrix of shape ``(3, 3)``, usable directly in
            :meth:`rigid_transform`.
        """
        from ..rotations import align_to_axis as _align_to_axis

        if coordinates is None:
            coordinates = self.atom_coordinate
        return _align_to_axis(
            coordinates, axis=axis, flip=flip, eigenvector_index=eigenvector_index
        )


def _centered_box(
    structure: "Structure", spacing: np.ndarray
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Odd box centered on the center of mass that holds every rotation."""
    com = structure.center_of_mass()
    coordinates = structure.atom_coordinate

    radius = np.linalg.norm(np.subtract(coordinates, com), axis=1).max()
    half = np.divide(radius, spacing)

    # Odd, so the center of mass lands on a whole voxel.
    shape = np.add(np.multiply(np.ceil(half), 2), 3).astype(int)
    center = np.asarray(anchor(shape))
    origin = np.subtract(com, np.multiply(center, spacing))
    return tuple(int(x) for x in shape), tuple(float(x) for x in origin)


def _coordinate_to_position(
    coordinates: np.ndarray,
    shape: tuple[int, ...] | None,
    spacing: Sequence[float] | np.ndarray | float,
    origin: Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[float, ...]]:
    """
    Map coordinates onto a grid.

    Parameters
    ----------
    coordinates : np.ndarray
        Coordinates of shape ``(n, d)``.
    shape : tuple of int, optional
        Grid shape. Defaults to reaching the largest coordinate from ``origin``.
        If omitted, coordinates below ``origin`` along any axis raise a
        ValueError. With an explicit shape, out-of-bounds coordinates are
        excluded with a warning.
    spacing : float or sequence of float
        Grid spacing in units of ``coordinates``.
    origin : sequence of float, optional
        Coordinate of grid index zero. Defaults to the minimum of ``coordinates``.

    Returns
    -------
    tuple
        Fractional grid positions ``(n, d)``, indices of the positions inside the
        grid, the grid shape and the origin.
    """
    origin = coordinates.min(axis=0) if origin is None else origin
    positions = (coordinates - origin) / spacing

    if shape is None:
        if np.any(positions < 0):
            raise ValueError(
                "Cannot infer shape: atoms lie below origin along at least one "
                "axis. Choose an origin at or below the minimum atom coordinate "
                "along each axis, or provide an explicit shape to allow cropping."
            )
        shape = np.maximum(np.ceil(positions.max(axis=0)) + 1, 1)

    valid_positions = (
        np.sum(np.logical_and(positions < shape, positions >= 0), axis=1)
        == positions.shape[1]
    )

    n_mapped = valid_positions.sum()
    if n_mapped != coordinates.shape[0]:
        out_of_bounds = coordinates.shape[0] - n_mapped
        warnings.warn(
            f"{out_of_bounds}/{coordinates.shape[0]} atoms were out of bounds."
        )

    shape = tuple(int(x) for x in shape)
    origin = tuple(float(x) for x in origin)
    return positions, np.where(valid_positions)[0], shape, origin


def _convert_dtypes(data: dict[str, list], mapping: dict):
    """
    Cast parser columns to typed arrays.

    Parameters
    ----------
    data : dict
        Column name to list of values.
    mapping : dict
        Output name to ``(column name, dtype)``. ``"base-36"`` decodes hybrid-36
        serial numbers.

    Returns
    -------
    dict
        Output name to array. Missing columns and columns that fail to cast are
        filled with ``"."`` for str and 0 otherwise.
    """
    out = {}
    max_len = max([len(t) for t in data.values() if hasattr(t, "__len__")])

    missing_keys = set()
    for out_key, (inner_key, dtype) in mapping.items():
        default = "." if dtype is str else 0
        if inner_key in data:
            continue
        missing_keys.add(inner_key)
        out[out_key] = np.repeat(default, max_len).astype(dtype)

    if len(missing_keys):
        msg = ", ".join([f"'{x}'" for x in missing_keys])
        warnings.warn(f"Missing keys: ({msg}) in data - filling with default value.")

    for out_key, (inner_key, dtype) in mapping.items():
        default = "." if dtype is str else 0

        # Missing keys were already filled with defaults above.
        if inner_key in missing_keys:
            continue

        out_data = data[inner_key]
        if isinstance(data[inner_key][0], str):
            out_data = [str(x).strip() for x in data[inner_key]]

        out_data = np.asarray(out_data)
        if dtype is int:
            out_data = np.where(out_data == ".", "0", out_data)
        elif dtype == "base-36":
            dtype = int
            base36_offset = int("A0000", 36) - 100000
            out_data = np.where(
                np.char.isdigit(out_data),
                out_data,
                np.vectorize(lambda x: int(x, 36) - base36_offset)(out_data),
            )
        try:
            out[out_key] = np.asarray(out_data, dtype=dtype)
        except ValueError:
            warnings.warn(
                f"Converting {out_key} to {dtype} failed. Setting {out_key} to {default}."
            )
            out[out_key] = np.repeat(default, max_len).astype(dtype)
    return out


# Structure field to mmCIF atom_site column and type, shared by reader and writer.
_MMCIF_ATOM_SITE = {
    "record_type": ("group_PDB", str),
    "atom_serial_number": ("id", int),
    "element_symbol": ("type_symbol", str),
    "atom_name": ("label_atom_id", str),
    "alternate_location_indicator": ("label_alt_id", str),
    "residue_name": ("label_comp_id", str),
    "chain_identifier": ("auth_asym_id", str),
    "segment_identifier": ("label_entity_id", str),
    "residue_sequence_number": ("auth_seq_id", int),
    "code_for_residue_insertion": ("pdbx_PDB_ins_code", str),
    "occupancy": ("occupancy", float),
    "temperature_factor": ("B_iso_or_equiv", float),
    "charge": ("pdbx_formal_charge", str),
}


def _readers() -> dict:
    """Structure reader per file suffix."""
    return {".pdb": _parse_pdb, ".cif": _parse_mmcif, ".gro": _parse_gro}


def is_structure_file(filename: str) -> bool:
    """Whether ``filename``, gzipped or not, has a suffix :meth:`Structure.from_file` reads."""
    return splitext(strip_gz(filename).lower())[1] in _readers()


def _parse_mmcif(filename: str) -> dict:
    """Read an mmCIF file into :py:class:`Structure` fields and ``metadata``."""
    result = MMCIFParser(filename)

    # Author chains and numbers, as in PDB files and ChimeraX.
    site = dict(result["atom_site"])
    for author, label in (
        ("auth_asym_id", "label_asym_id"),
        ("auth_seq_id", "label_seq_id"),
    ):
        if author not in site and label in site:
            site[author] = site[label]
    out = _convert_dtypes(site, _MMCIF_ATOM_SITE)
    number_entries = len(max(out.values(), key=len))
    for key, value in out.items():
        if value.size != 1:
            continue
        out[key] = np.repeat(value, number_entries // value.size)

    out["metadata"] = {}
    out["atom_coordinate"] = np.transpose(
        np.array(
            [
                result["atom_site"]["Cartn_x"],
                result["atom_site"]["Cartn_y"],
                result["atom_site"]["Cartn_z"],
            ],
            dtype=np.float32,
        )
    )

    detail_mapping = {
        "resolution": ("em_3d_reconstruction", "resolution", np.nan),
        "resolution_method": ("em_3d_reconstruction", "resolution_method", np.nan),
        "method": ("exptl", "method", np.nan),
        "electron_source": ("em_imaging", "electron_source", np.nan),
        "illumination_mode": ("em_imaging", "illumination_mode", np.nan),
        "microscope_model": ("em_imaging", "microscope_model", np.nan),
    }
    for out_key, (base_key, inner_key, default) in detail_mapping.items():
        if base_key not in result:
            continue
        out["metadata"][out_key] = result[base_key].get(inner_key, default)

    return out


def _parse_pdb(filename: str) -> dict:
    """Read a PDB file into :py:class:`Structure` fields and ``metadata``."""
    result = PDBParser(filename)

    atom_site_mapping = {
        "record_type": ("record_type", str),
        "atom_serial_number": ("atom_serial_number", "base-36"),
        "atom_name": ("atom_name", str),
        "alternate_location_indicator": ("alternate_location_indicator", str),
        "residue_name": ("residue_name", str),
        "chain_identifier": ("chain_identifier", str),
        "residue_sequence_number": ("residue_sequence_number", int),
        "code_for_residue_insertion": ("code_for_residue_insertion", str),
        "occupancy": ("occupancy", float),
        "temperature_factor": ("temperature_factor", float),
        "segment_identifier": ("segment_identifier", str),
        "element_symbol": ("element_symbol", str),
        "charge": ("charge", str),
    }

    out = _convert_dtypes(result, atom_site_mapping)

    out["metadata"] = result["details"]
    out["atom_coordinate"] = np.array(result["atom_coordinate"], dtype=np.float32)

    return out


def _parse_gro(filename: str):
    result = GROParser(filename)

    atom_site_mapping = {
        "record_type": ("record_type", str),
        "atom_serial_number": ("atom_number", int),
        "atom_name": ("atom_name", str),
        "alternate_location_indicator": ("label_alt_id", str),
        "residue_name": ("residue_name", str),
        "chain_identifier": ("segment_identifier", str),
        "residue_sequence_number": ("residue_number", int),
        "code_for_residue_insertion": ("pdbx_PDB_ins_code", str),
        "occupancy": ("occupancy", float),
        "temperature_factor": ("B_iso_or_equiv", float),
        "segment_identifier": ("segment_identifier", str),
        "element_symbol": ("type_symbol", str),
        "charge": ("pdbx_formal_charge", str),
    }

    out = _convert_dtypes(result, atom_site_mapping)

    unique_chains = np.unique(out["segment_identifier"])
    if len(unique_chains) > 1:
        warnings.warn(
            "Multiple GRO files detected - treating them as a single Structure. "
            "GRO file number is given by segment_identifier according to the "
            "input file. Note: You need to subset the Structure to operate on "
            "individual GRO files."
        )

    # GRO has no element column. Single-atom residues such as CA are ions.
    letters = [re.sub("[^A-Za-z]", "", x) for x in out["atom_name"]]
    out["element_symbol"] = np.asarray(
        [x if x == res else x[:1] for x, res in zip(letters, out["residue_name"])]
    )

    mkeys = ("title", "time", "box_vectors")
    out["metadata"] = {key: result.get(key) for key in mkeys}
    # GRO stores nm, Structure holds Å.
    out["atom_coordinate"] = 10 * np.asarray(result["atom_coordinate"], np.float32)
    return out


def _to_pdb(structure: Structure) -> str:
    def _encode(atom_num: int) -> str:
        if atom_num >= 10**5:
            # int("A0000", 36) - 100000
            return f"{np.base_repr(16696160 + atom_num, 36)}"
        return str(atom_num)

    def _name(name: str, element: str) -> str:
        # Columns 13-14 hold the element, so one letter elements start in 14.
        if len(name) < 4 and len(element.strip()) < 2:
            name = f" {name}"
        return f"{name:<4}"

    rows = zip(
        structure.record_type,
        structure.atom_serial_number,
        structure.atom_name,
        structure.alternate_location_indicator,
        structure.residue_name,
        structure.chain_identifier,
        structure.residue_sequence_number,
        structure.code_for_residue_insertion,
        structure.atom_coordinate,
        structure.occupancy,
        structure.temperature_factor,
        structure.segment_identifier,
        structure.element_symbol,
        structure.charge,
    )
    lines = [
        f"{rec:<6}{_encode(num):>5} {_name(name, element)}{alt:<1}{res:<3} {chain[:1]:<1}"
        f"{seq:>4}{ins:<1}   {x:>8.3f}{y:>8.3f}{z:>8.3f}{occ:>6.2f}{b:>6.2f}"
        f"      {seg:<4}{element:>2}{charge:>2}"
        for rec, num, name, alt, res, chain, seq, ins, (
            x,
            y,
            z,
        ), occ, b, seg, element, charge in rows
    ]
    return "\n".join([*lines, "END"])


def _to_mmcif(structure: Structure) -> str:
    site = {}
    for field, (column, dtype) in _MMCIF_ATOM_SITE.items():
        template = "{:.2f}" if dtype is float else "{}"
        site[column] = [template.format(x) for x in getattr(structure, field)]
    for axis, column in enumerate(("Cartn_x", "Cartn_y", "Cartn_z")):
        site[column] = [f"{x:.3f}" for x in structure.atom_coordinate[:, axis]]

    site["label_seq_id"] = site["auth_seq_id"]
    site["label_asym_id"] = site["auth_asym_id"]
    site["auth_comp_id"] = site["label_comp_id"]
    site["auth_atom_id"] = site["label_atom_id"]
    site["pdbx_PDB_model_num"] = ["1"] * len(site["id"])

    output_data = {"atom_site": site}
    try:
        source = dict(MMCIFParser(structure.metadata.get("filepath", "")).items())
    except Exception:
        source = {}

    # The source keeps what Structure does not hold, such as author numbering.
    source_site = source.get("atom_site", {})
    rows = {atom_id: row for row, atom_id in enumerate(source_site.get("id", ()))}
    if source_site and all(atom_id in rows for atom_id in site["id"]):
        merged = {k: [v[rows[i]] for i in site["id"]] for k, v in source_site.items()}
        written = [column for column, _ in _MMCIF_ATOM_SITE.values()]
        merged.update({k: site[k] for k in (*written, "Cartn_x", "Cartn_y", "Cartn_z")})
        output_data = {**source, "atom_site": merged}

    name = splitext(basename(strip_gz(structure.metadata.get("filepath", ""))))[0]
    name = re.sub(r"\s", "_", name) or "pytme"
    ret = f"data_{name}\n"
    for category, subdict in output_data.items():
        if not len(subdict):
            continue

        ret += "#\n"
        is_loop = isinstance(subdict[list(subdict.keys())[0]], list)
        if not is_loop:
            for k in subdict:
                ret += f"_{category}.{k}\t{subdict[k]}\n"
            continue

        ret += "loop_\n"
        ret += "".join([f"_{category}.{k}\n" for k in subdict])
        columns = [[_format_string(str(x)) for x in v] for v in subdict.values()]
        widths = [max(map(len, column), default=0) + 1 for column in columns]
        ret += "".join(
            "".join(value.ljust(width) for value, width in zip(row, widths)) + "\n"
            for row in zip(*columns)
        )
    return ret


def _to_gro(structure: Structure) -> str:
    ret = ""
    gro_files = np.unique(structure.segment_identifier)
    for index, gro_file in enumerate(gro_files):
        subset = structure[structure.segment_identifier == gro_file]

        # A GRO read stores one title and box per file, other formats none.
        titles = structure.metadata.get("title") or []
        boxes = structure.metadata.get("box_vectors") or []
        title = titles[index] if index < len(titles) else "Missing title"
        box_vectors = boxes[index] if index < len(boxes) else [0.0, 0.0, 0.0]

        num_atoms = subset.atom_coordinate.shape[0]
        lines = [title, f"{num_atoms}"]
        for i in range(num_atoms):
            res_num = subset.residue_sequence_number[i]
            res_name = subset.residue_name[i]
            atom_name = subset.atom_name[i]
            atom_num = subset.atom_serial_number[i]

            x, y, z = subset.atom_coordinate[i] / 10
            coord = f"{atom_num % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}"
            line = f"{res_num % 100000:5d}{res_name:5s}{atom_name:5s}{coord}"
            lines.append(line)

        lines.append(" ".join(f"{v:.5f}" for v in box_vectors))
        ret += "\n".join(lines) + "\n"
    return ret


@dataclass(frozen=True, repr=True)
class _Elements:
    """Lookup table for chemical elements."""

    Atom = namedtuple(
        "Atom",
        [
            "atomic_number",
            "atomic_radius",
            "lattice_constant",
            "lattice_structure",
            "vdwr",
            "covalent_radius_bragg",
            "atomic_weight",
        ],
    )
    _default = Atom(0, 0, 0, "Atom does not exist in ressource.", 0, 0, 0)
    _elements = {
        "H": Atom(1, 25, 3.75, "HEX", 110, np.nan, 1.008),
        "HE": Atom(2, 120, 3.57, "HEX", 140, np.nan, 4.002602),
        "LI": Atom(3, 145, 3.49, "BCC", 182, 150, 6.94),
        "BE": Atom(4, 105, 2.29, "HEX", 153, 115, 9.0121831),
        "B": Atom(5, 85, 8.73, "TET", 192, np.nan, 10.81),
        "C": Atom(6, 70, 3.57, "DIA", 170, 77, 12.011),
        "N": Atom(7, 65, 4.039, "HEX", 155, 65, 14.007),
        "O": Atom(8, 60, 6.83, "CUB", 152, 65, 15.999),
        "F": Atom(9, 50, np.nan, "MCL", 147, 67, 18.998403163),
        "NE": Atom(10, 160, 4.43, "FCC", 154, np.nan, 20.1797),
        "NA": Atom(11, 180, 4.23, "BCC", 227, 177, 22.98976928),
        "MG": Atom(12, 150, 3.21, "HEX", 173, 142, 24.305),
        "AL": Atom(13, 125, 4.05, "FCC", 184, 135, 26.9815385),
        "SI": Atom(14, 110, 5.43, "DIA", 210, 117, 28.085),
        "P": Atom(15, 100, 7.17, "CUB", 180, np.nan, 30.973761998),
        "S": Atom(16, 100, 10.47, "ORC", 180, 102, 32.06),
        "CL": Atom(17, 100, 6.24, "ORC", 175, 105, 35.45),
        "AR": Atom(18, 71, 5.26, "FCC", 188, np.nan, 39.948),
        "K": Atom(19, 220, 5.23, "BCC", 275, 207, 39.0983),
        "CA": Atom(20, 180, 5.58, "FCC", 231, 170, 40.078),
        "SC": Atom(21, 160, 3.31, "HEX", 215, np.nan, 44.955908),
        "TI": Atom(22, 140, 2.95, "HEX", 211, 140, 47.867),
        "V": Atom(23, 135, 3.02, "BCC", 207, np.nan, 50.9415),
        "CR": Atom(24, 140, 2.88, "BCC", 206, 140, 51.9961),
        "MN": Atom(25, 140, 8.89, "CUB", 205, 147, 54.938044),
        "FE": Atom(26, 140, 2.87, "BCC", 204, 140, 55.845),
        "CO": Atom(27, 135, 2.51, "HEX", 200, 137, 58.933194),
        "NI": Atom(28, 135, 3.52, "FCC", 197, 135, 58.6934),
        "CU": Atom(29, 135, 3.61, "FCC", 196, 137, 63.546),
        "ZN": Atom(30, 135, 2.66, "HEX", 201, 132, 65.38),
        "GA": Atom(31, 130, 4.51, "ORC", 187, np.nan, 69.723),
        "GE": Atom(32, 125, 5.66, "DIA", 211, np.nan, 72.63),
        "AS": Atom(33, 115, 4.13, "RHL", 185, 126, 74.921595),
        "SE": Atom(34, 115, 4.36, "HEX", 190, 117, 78.971),
        "BR": Atom(35, 115, 6.67, "ORC", 185, 119, 79.904),
        "KR": Atom(36, np.nan, 5.72, "FCC", 202, np.nan, 83.798),
        "RB": Atom(37, 235, 5.59, "BCC", 303, 225, 85.4678),
        "SR": Atom(38, 200, 6.08, "FCC", 249, 195, 87.62),
        "Y": Atom(39, 180, 3.65, "HEX", 232, np.nan, 88.90584),
        "ZR": Atom(40, 155, 3.23, "HEX", 223, np.nan, 91.224),
        "NB": Atom(41, 145, 3.3, "BCC", 218, np.nan, 92.90637),
        "MO": Atom(42, 145, 3.15, "BCC", 217, np.nan, 95.95),
        "TC": Atom(43, 135, 2.74, "HEX", 216, np.nan, 97.90721),
        "RU": Atom(44, 130, 2.7, "HEX", 213, np.nan, 101.07),
        "RH": Atom(45, 135, 3.8, "FCC", 210, np.nan, 102.9055),
        "PD": Atom(46, 140, 3.89, "FCC", 210, np.nan, 106.42),
        "AG": Atom(47, 160, 4.09, "FCC", 211, 177, 107.8682),
        "CD": Atom(48, 155, 2.98, "HEX", 218, 160, 112.414),
        "IN": Atom(49, 155, 4.59, "TET", 193, np.nan, 114.818),
        "SN": Atom(50, 145, 5.82, "TET", 217, 140, 118.71),
        "SB": Atom(51, 145, 4.51, "RHL", 206, 140, 121.76),
        "TE": Atom(52, 140, 4.45, "HEX", 206, 133, 127.6),
        "I": Atom(53, 140, 7.72, "ORC", 198, 140, 126.90447),
        "XE": Atom(54, np.nan, 6.2, "FCC", 216, np.nan, 131.293),
        "CS": Atom(55, 260, 6.05, "BCC", 343, 237, 132.90545196),
        "BA": Atom(56, 215, 5.02, "BCC", 268, 210, 137.327),
        "LA": Atom(57, 195, 3.75, "HEX", 243, np.nan, 138.90547),
        "CE": Atom(58, 185, 5.16, "FCC", 242, np.nan, 140.116),
        "PR": Atom(59, 185, 3.67, "HEX", 240, np.nan, 140.90766),
        "ND": Atom(60, 185, 3.66, "HEX", 239, np.nan, 144.242),
        "PM": Atom(61, 185, np.nan, "", 238, np.nan, 144.91276),
        "SM": Atom(62, 185, 9, "RHL", 236, np.nan, 150.36),
        "EU": Atom(63, 185, 4.61, "BCC", 235, np.nan, 151.964),
        "GD": Atom(64, 180, 3.64, "HEX", 234, np.nan, 157.25),
        "TB": Atom(65, 175, 3.6, "HEX", 233, np.nan, 158.92535),
        "DY": Atom(66, 175, 3.59, "HEX", 231, np.nan, 162.5),
        "HO": Atom(67, 175, 3.58, "HEX", 230, np.nan, 164.93033),
        "ER": Atom(68, 175, 3.56, "HEX", 229, np.nan, 167.259),
        "TM": Atom(69, 175, 3.54, "HEX", 227, np.nan, 168.93422),
        "YB": Atom(70, 175, 5.49, "FCC", 226, np.nan, 173.045),
        "LU": Atom(71, 175, 3.51, "HEX", 224, np.nan, 174.9668),
        "HF": Atom(72, 155, 3.2, "HEX", 223, np.nan, 178.49),
        "TA": Atom(73, 145, 3.31, "BCC", 222, np.nan, 180.94788),
        "W": Atom(74, 135, 3.16, "BCC", 218, np.nan, 183.84),
        "RE": Atom(75, 135, 2.76, "HEX", 216, np.nan, 186.207),
        "OS": Atom(76, 130, 2.74, "HEX", 216, np.nan, 190.23),
        "IR": Atom(77, 135, 3.84, "FCC", 213, np.nan, 192.217),
        "PT": Atom(78, 135, 3.92, "FCC", 213, np.nan, 195.084),
        "AU": Atom(79, 135, 4.08, "FCC", 214, np.nan, 196.966569),
        "HG": Atom(80, 150, 2.99, "RHL", 223, np.nan, 200.592),
        "TL": Atom(81, 190, 3.46, "HEX", 196, 190, 204.38),
        "PB": Atom(82, 180, 4.95, "FCC", 202, np.nan, 207.2),
        "BI": Atom(83, 160, 4.75, "RHL", 207, 148, 208.9804),
        "PO": Atom(84, 190, 3.35, "SC", 197, np.nan, 209),
        "AT": Atom(85, np.nan, np.nan, "", 202, np.nan, 210),
        "RN": Atom(86, np.nan, np.nan, "FCC", 220, np.nan, 222),
        "FR": Atom(87, np.nan, np.nan, "BCC", 348, np.nan, 223),
        "RA": Atom(88, 215, np.nan, "", 283, np.nan, 226),
        "AC": Atom(89, 195, 5.31, "FCC", 247, np.nan, 227),
        "TH": Atom(90, 180, 5.08, "FCC", 245, np.nan, 232.0377),
        "PA": Atom(91, 180, 3.92, "TET", 243, np.nan, 231.03588),
        "U": Atom(92, 175, 2.85, "ORC", 241, np.nan, 238.02891),
        "NP": Atom(93, 175, 4.72, "ORC", 239, np.nan, 237),
        "PU": Atom(94, 175, np.nan, "MCL", 243, np.nan, 244),
        "AM": Atom(95, 175, np.nan, "", 244, np.nan, 243),
        "CM": Atom(96, np.nan, np.nan, "", 245, np.nan, 247),
        "BK": Atom(97, np.nan, np.nan, "", 244, np.nan, 247),
        "CF": Atom(98, np.nan, np.nan, "", 245, np.nan, 251),
        "ES": Atom(99, np.nan, np.nan, "", 245, np.nan, 252),
        "FM": Atom(100, np.nan, np.nan, "", 245, np.nan, 257),
        "MD": Atom(101, np.nan, np.nan, "", 246, np.nan, 258),
        "NO": Atom(102, np.nan, np.nan, "", 246, np.nan, 259),
        "LR": Atom(103, np.nan, np.nan, "", 246, np.nan, 262),
        "RF": Atom(104, np.nan, np.nan, "", np.nan, np.nan, 267),
        "DB": Atom(105, np.nan, np.nan, "", np.nan, np.nan, 268),
        "SG": Atom(106, np.nan, np.nan, "", np.nan, np.nan, 271),
        "BH": Atom(107, np.nan, np.nan, "", np.nan, np.nan, 274),
        "HS": Atom(108, np.nan, np.nan, "", np.nan, np.nan, 269),
        "MT": Atom(109, np.nan, np.nan, "", np.nan, np.nan, 276),
        "DS": Atom(110, np.nan, np.nan, "", np.nan, np.nan, 281),
        "RG": Atom(111, np.nan, np.nan, "", np.nan, np.nan, 281),
        "CN": Atom(112, np.nan, np.nan, "", np.nan, np.nan, 285),
        "NH": Atom(113, np.nan, np.nan, "", np.nan, np.nan, 286),
        "FL": Atom(114, np.nan, np.nan, "", np.nan, np.nan, 289),
        "MC": Atom(115, np.nan, np.nan, "", np.nan, np.nan, 288),
        "LV": Atom(116, np.nan, np.nan, "", np.nan, np.nan, 293),
        "TS": Atom(117, np.nan, np.nan, "", np.nan, np.nan, 294),
        "OG": Atom(118, np.nan, np.nan, "", np.nan, np.nan, 294),
    }

    def __getitem__(self, key: str):
        """Atom record of element ``key``, or a zeroed default if unknown."""
        return self._elements.get(key.upper(), self._default)

    def __contains__(self, key: str) -> bool:
        return key.upper() in self._elements


# Stateless lookup table, shared by every Structure.
_ELEMENTS = _Elements()


def _format_string(string: str) -> str:
    """``string`` as one mmCIF value, ``.`` when empty."""
    if not string:
        return "."
    try:
        return quote(string)
    except ValueError:
        return f"\n;{string}\n;\n"
