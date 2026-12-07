"""
Tests for atomic structures, their file formats and their discretization.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import numpy as np
import pytest

from tme.io import Density, Structure
from tme.rotations import euler_to_matrix

STRUCTURES = Path(__file__).resolve().parents[1] / "data" / "Structures"
CIF, PDB = str(STRUCTURES / "5khe.cif"), str(STRUCTURES / "5khe.pdb")

ATTRIBUTES = [
    "record_type",
    "atom_serial_number",
    "atom_name",
    "atom_coordinate",
    "alternate_location_indicator",
    "residue_name",
    "chain_identifier",
    "residue_sequence_number",
    "code_for_residue_insertion",
    "occupancy",
    "temperature_factor",
    "segment_identifier",
    "element_symbol",
    "charge",
    "metadata",
]


@pytest.fixture(scope="module")
def structure():
    return Structure.from_file(CIF)


def compare_structures(first, second, exclude_attributes=()):
    for attribute in ATTRIBUTES:
        if attribute in exclude_attributes:
            continue
        value, comparison = getattr(first, attribute), getattr(second, attribute)
        if isinstance(value, np.ndarray):
            assert np.all(value == comparison)
        else:
            assert value == comparison


@pytest.mark.parametrize("attribute", [a for a in ATTRIBUTES if a != "metadata"])
def test_initialization_errors(structure, attribute):
    kwargs = {attr: getattr(structure, attr) for attr in ATTRIBUTES}
    kwargs[attribute] = getattr(structure, attribute)[:1]

    with pytest.raises(ValueError):
        Structure(**kwargs)


def test_getitem(structure):
    compare_structures(structure[1], structure[[1]])
    compare_structures(structure[np.int64(1)], structure[[1]])
    compare_structures(structure[:2], structure[[0, 1]])

    ret = structure[structure.record_type == "ATOM"]
    assert np.all(ret.record_type == "ATOM")

    ret = structure[structure.element_symbol == "C"]
    assert np.all(ret.element_symbol == "C")


def test_from_file_agrees_between_formats():
    assert np.allclose(
        Structure.from_file(CIF).atom_coordinate,
        Structure.from_file(PDB).atom_coordinate,
    )


def test_read_rejects_unsupported_format():
    with pytest.raises(ValueError):
        Structure.from_file("madeup.extension")


def test_read_filters_elements_and_residues():
    ret = Structure.from_file(CIF, filter_by_elements={"C"})
    assert np.all(ret.element_symbol == "C")

    ret = Structure.from_file(CIF, filter_by_residues={"GLY"})
    assert np.all(ret.residue_name == "GLY")


@pytest.mark.parametrize("file_format", ("cif", "pdb", "gro"))
def test_to_file(structure, tmp_path, file_format):
    path = str(tmp_path / f"out.{file_format}")
    structure.to_file(path)
    read = Structure.from_file(path)

    if file_format == "gro":
        np.testing.assert_allclose(
            read.atom_coordinate, structure.atom_coordinate, atol=0.006
        )
    else:
        compare_structures(structure, read, exclude_attributes=["metadata"])


def test_gro_element_inference(tmp_path):
    path = tmp_path / "three.gro"
    path.write_text(
        "title\n    3\n"
        "    1ALA      N    1   1.000   1.000   1.000\n"
        "    1ALA     CA    2   1.100   1.000   1.000\n"
        "    2CA      CA    3   1.300   1.000   1.000\n"
        "   5.00000   5.00000   5.00000\n"
    )
    structure = Structure.from_file(str(path))

    assert list(structure.element_symbol) == ["N", "C", "CA"]
    assert structure.to_density().data.sum() == pytest.approx(
        14.007 + 12.011 + 40.078, rel=1e-3
    )


def test_gro_coordinates_are_nanometers(tmp_path):
    path = tmp_path / "one.gro"
    path.write_text(
        "title\n    1\n    1ALA      N    1   1.000   2.000   3.000\n"
        "   5.00000   5.00000   5.00000\n"
    )
    np.testing.assert_allclose(
        Structure.from_file(str(path)).atom_coordinate, [[10, 20, 30]]
    )


def test_pdb_cif_chain_and_residue_numbering():
    pdb = Structure.from_file(str(STRUCTURES / "5khe.pdb"))
    cif = Structure.from_file(str(STRUCTURES / "5khe.cif"))

    np.testing.assert_array_equal(pdb.chain_identifier, cif.chain_identifier)
    np.testing.assert_array_equal(
        pdb.residue_sequence_number, cif.residue_sequence_number
    )


def test_blank_pdb_fields_cif_roundtrip(tmp_path):
    source = Structure.from_file(str(STRUCTURES / "5khe.pdb"))
    source.to_file(str(tmp_path / "out.cif"))
    read = Structure.from_file(str(tmp_path / "out.cif"))

    np.testing.assert_allclose(read.atom_coordinate, source.atom_coordinate)
    np.testing.assert_array_equal(read.atom_name, source.atom_name)
    np.testing.assert_array_equal(read.temperature_factor, source.temperature_factor)


def test_cif_rows_follow_atom_ids_with_a_gap(tmp_path):
    lines = open(CIF).read().splitlines(keepends=True)
    fifth_atom = [i for i, line in enumerate(lines) if line.startswith("ATOM")][4]
    gapped = tmp_path / "gapped.cif"
    gapped.write_text("".join(lines[:fifth_atom] + lines[fifth_atom + 1 :]))

    source = Structure.from_file(str(gapped))
    source.to_file(str(tmp_path / "out.cif"))
    compare_structures(
        source, Structure.from_file(str(tmp_path / "out.cif")), ["metadata"]
    )


def test_cif_roundtrip_preserves_edits(structure, tmp_path):
    chains = np.full(structure.atom_coordinate.shape[0], "Z")
    structure.replace(chain_identifier=chains).to_file(str(tmp_path / "out.cif"))
    read = Structure.from_file(str(tmp_path / "out.cif"))
    assert np.all(read.chain_identifier == "Z")


def test_write_rejects_unsupported_format(structure, tmp_path):
    with pytest.raises(ValueError):
        structure.to_file(str(tmp_path / "out.RAISERROR"))


def test_subset_by_chain(structure):
    ret = structure.subset_by_chain(chain="A")
    assert np.all(ret.chain_identifier == "A")


def test_unspecified_chain_keeps_all_atoms(structure):
    assert len(structure.subset_by_chain().atom_coordinate) == len(
        structure.atom_coordinate
    )


def test_residue_range_filters_within_chain(structure):
    start, stop = 0, 20
    ret = structure.subset_by_range(chain="A", start=start, stop=stop)
    assert np.all(ret.chain_identifier == "A")
    assert np.all(ret.residue_sequence_number >= start)
    assert np.all(ret.residue_sequence_number <= stop)


def test_center_of_mass(structure):
    center = structure.center_of_mass()
    assert center.shape[0] == structure.atom_coordinate.shape[1]
    assert np.allclose(center, [-0.89391639, 29.94908928, -2.64736741])


def test_copy_is_independent(structure):
    clone = structure.copy()
    clone.atom_coordinate[0] = -1
    assert not np.allclose(clone.atom_coordinate, structure.atom_coordinate)


def test_rigid_transform_translation(structure):
    translation = (3.0, -1.0, 2.0)
    moved = structure.rigid_transform(np.eye(3), translation)
    assert np.allclose(
        moved.atom_coordinate, structure.atom_coordinate + translation, atol=1e-3
    )


def test_rigid_transform_uses_transposed_matrix(structure):
    rotation = euler_to_matrix((20.0, -10.0, 45.0)).astype(np.float64)
    center = structure.center_of_mass()

    moved = structure.rigid_transform(rotation=rotation)
    expected = rotation.T @ (structure.atom_coordinate - center).T

    assert np.allclose(moved.atom_coordinate, expected.T + center, atol=1e-2)


def test_structure_replace_preserves_source_metadata(structure):
    before_weight = structure.metadata["weight"]
    new_symbols = np.full(structure.element_symbol.shape, "C")
    structure.replace(element_symbol=new_symbols)
    assert structure.metadata["weight"] == before_weight


def test_structure_replace_copies_metadata(structure):
    other = structure.replace(atom_coordinate=structure.atom_coordinate.copy())
    assert other.metadata is not structure.metadata
    other.metadata["marker"] = True
    assert "marker" not in structure.metadata


def test_rigid_transform_preserves_source(structure):
    before = structure.atom_coordinate.copy()
    structure.rigid_transform(rotation=euler_to_matrix((10.0, 0.0, 0.0)))
    assert np.allclose(structure.atom_coordinate, before)


@pytest.mark.parametrize("axis", (0, 1, 2))
def test_align_to_axis_uses_principal_axis(structure, axis):
    rotation = structure.align_to_axis(axis=axis)
    rotated = structure.rigid_transform(rotation).atom_coordinate
    assert np.argmax(rotated.std(axis=0)) == axis


def test_to_density_returns_a_density(structure):
    density = structure.to_density()

    assert isinstance(density, Density)
    assert density.data.shape == (54, 35, 59)
    assert density.spacing == (1.0, 1.0, 1.0)
    assert np.allclose(density.origin, structure.atom_coordinate.min(axis=0))


def test_structure_density_writes_mrc(structure, tmp_path):
    density = structure.to_density()
    density.to_file(str(tmp_path / "density.mrc"))
    np.testing.assert_array_equal(
        Density.from_file(str(tmp_path / "density.mrc")).data, density.data
    )


def test_to_density_spacing_scales_the_shape(structure):
    reference = structure.to_density()
    density = structure.to_density(spacing=(2.2, 1.0, 3.0))

    assert density.spacing == (2.2, 1.0, 3.0)
    assert np.allclose(density.origin, reference.origin)
    assert density.data.shape == (25, 35, 21)


def test_to_density_honors_shape(structure):
    density = structure.to_density(shape=(50, 40, 30))
    assert density.data.shape == (50, 40, 30)


def test_to_density_atom_grid_positions():
    structure = Structure(
        record_type=["ATOM"],
        atom_serial_number=[1],
        atom_name=["C"],
        atom_coordinate=[[11.0, 20.0, 31.0]],
        alternate_location_indicator=["."],
        residue_name=["GLY"],
        chain_identifier=["A"],
        residue_sequence_number=[1],
        code_for_residue_insertion=["?"],
        occupancy=[1.0],
        temperature_factor=[0.0],
        segment_identifier=["1"],
        element_symbol=["C"],
        charge=["?"],
        metadata={},
    )
    density = structure.to_density(
        shape=(20, 20, 20), origin=(5.0, 10.0, -3.0), spacing=2.0
    )
    position = np.divide(
        np.subtract(structure.atom_coordinate[0], density.origin),
        density.spacing,
    )
    assert density.origin == (5.0, 10.0, -3.0)
    assert np.allclose(position, (3.0, 5.0, 17.0))
    assert np.allclose(
        np.array(np.unravel_index(density.data.argmax(), density.data.shape)),
        position,
    )


def test_to_density_conserves_mass(structure):
    density = structure.to_density(weight_type="atomic_weight")
    assert np.allclose(density.data.sum(), structure.metadata["weight"], rtol=1e-4)


def test_to_density_chain_subset(structure):
    full = structure.to_density(shape=(60, 60, 60), origin=(-40.0, 0.0, -40.0))
    chain = structure.to_density(
        shape=(60, 60, 60), origin=(-40.0, 0.0, -40.0), chain="A"
    )
    assert chain.data.sum() < full.data.sum()


@pytest.mark.parametrize(
    "weight_type",
    ("atomic_weight", "atomic_number", "van_der_waals_radius"),
)
def test_to_density_weight_types(structure, weight_type):
    density = structure[np.arange(30)].to_density(weight_type=weight_type)
    assert density.data.sum() > 0


def test_to_density_spacing_error(structure):
    with pytest.raises(ValueError):
        structure.to_density(spacing=(1.0, 2.0))


def test_to_density_filters_via_from_file():
    a = Structure.from_file(CIF, filter_by_elements={"C"}).to_density(spacing=2.0)
    b = Structure.from_file(CIF).to_density(spacing=2.0)
    assert a.data.sum() < b.data.sum()


@pytest.mark.parametrize(
    "weight_type", ("atomic_weight", "atomic_number", "van_der_waals_radius")
)
@pytest.mark.parametrize("spacing", (1.0, 2.0, 3.7, 4.0))
def test_center_aligns_mass_to_box_center(spacing, weight_type):
    density = Structure.from_file(CIF).to_density(
        spacing=spacing, center=True, weight_type=weight_type
    )

    center = np.divide(np.subtract(density.data.shape, 1), 2)
    box_center = np.add(density.origin, np.multiply(center, density.spacing))
    assert np.allclose(box_center, Structure.from_file(CIF).center_of_mass())


@pytest.mark.parametrize("spacing", (1.0, 2.0, 3.7))
def test_center_keeps_every_atom_in_the_box(spacing, recwarn):
    density = Structure.from_file(CIF).to_density(spacing=spacing, center=True)
    reference = Structure.from_file(CIF).to_density(spacing=spacing)

    assert not recwarn.list
    assert np.allclose(density.data.sum(), reference.data.sum(), rtol=1e-5)
    assert all(x % 2 for x in density.data.shape)


def _lopsided():
    """5khe cut so its centers of mass and geometry differ by about 7 Angstrom."""
    structure = Structure.from_file(CIF)
    x = structure.atom_coordinate[:, 0]
    return structure[(x <= np.quantile(x, 0.55)) | (x >= np.quantile(x, 0.995))]


@pytest.mark.parametrize("spacing", (1.0, 2.0, 3.7))
@pytest.mark.parametrize("model", ("whole", "lopsided"))
def test_rotation_preserves_center_of_mass(model, spacing):
    structure = Structure.from_file(CIF) if model == "whole" else _lopsided()
    density = structure.to_density(spacing=spacing, center=True)

    coordinates, com = structure.atom_coordinate, structure.center_of_mass()
    radius = np.linalg.norm(coordinates - com, axis=1).max()
    half = np.multiply(
        np.divide(np.subtract(density.data.shape, 1), 2), density.spacing
    )
    assert np.all(half >= radius), (
        f"half widths {np.round(half, 2)} against a radius of {radius:.2f}; the "
        "model leaves the box at some angle"
    )

    extent = np.maximum(com - coordinates.min(axis=0), coordinates.max(axis=0) - com)
    assert np.any(extent < radius), "this model is a ball; the case proves nothing"

    if model == "lopsided":
        mid = (coordinates.min(axis=0) + coordinates.max(axis=0)) / 2
        assert np.linalg.norm(coordinates - mid, axis=1).max() < radius - spacing


def test_centered_model_rotation_preserves_mass():
    import jax.numpy as jnp

    from tme.core.transform import rotate

    structure = Structure.from_file(CIF)
    data = jnp.asarray(
        np.asarray(structure.to_density(spacing=4.0, center=True).data, np.float32)
    )

    rng = np.random.default_rng(0)
    angles = rng.uniform(-180, 180, size=(64, 3))
    angles[:, 1] = np.degrees(np.arccos(rng.uniform(-1, 1, size=64)))
    matrices = euler_to_matrix(angles, seq="ZYZ").astype(np.float32)

    total = float(data.sum())
    kept = np.array(
        [float(rotate(data, jnp.asarray(m), 1).sum()) / total for m in matrices]
    )
    # Interpolation loses under 1 percent, a clipping box loses 4.
    assert kept.min() > 0.99, f"worst rotation retained {kept.min():.3f} of the mass"


@pytest.mark.parametrize(
    "kwargs", ({"shape": (60, 60, 60)}, {"origin": (0.0, 0.0, 0.0)})
)
def test_center_rejects_explicit_box(kwargs):
    with pytest.raises(ValueError):
        Structure.from_file(CIF).to_density(center=True, **kwargs)


@pytest.mark.parametrize(
    "method,weight_type",
    (
        ("to_density", "gaussian"),
        ("to_density", "scattering_factors"),
        ("to_density", "lowpass_scattering_factors"),
        ("to_density", "RAISEERROR"),
        ("center_of_mass", "RAISEERROR"),
    ),
)
def test_unsupported_weight_type_rejected(structure, method, weight_type):
    with pytest.raises(ValueError):
        getattr(structure, method)(weight_type=weight_type)


def test_to_density_honors_origin_without_shape(structure):
    reference = structure.to_density()
    origin = tuple(np.subtract(reference.origin, (4.0, 0.0, 8.0)))
    density = structure.to_density(origin=origin)

    assert np.allclose(density.origin, origin)
    assert density.data.shape == tuple(np.add(reference.data.shape, (4, 0, 8)))
    assert np.allclose(density.data[4:, :, 8:], reference.data, atol=1e-4)


@pytest.mark.parametrize("axis", (0, 1, 2))
@pytest.mark.parametrize("exclude_all", (False, True))
def test_to_density_rejects_truncating_inferred_shape(structure, axis, exclude_all):
    origin = structure.atom_coordinate.min(axis=0).copy()
    coordinates = structure.atom_coordinate[:, axis]
    origin[axis] = coordinates.max() + 1 if exclude_all else coordinates.mean()

    with pytest.raises(ValueError):
        structure.to_density(origin=origin)


def test_to_density_allows_explicit_cropping(structure):
    origin = structure.atom_coordinate.min(axis=0).copy()
    origin[0] = structure.atom_coordinate[:, 0].mean()

    with pytest.warns(UserWarning):
        density = structure.to_density(origin=origin, shape=(60, 60, 60))

    assert density.origin == tuple(origin)
    assert density.data.shape == (60, 60, 60)
    assert 0 < density.data.sum() < structure.metadata["weight"]


def test_element_symbols_are_read_in_any_case(structure):
    upper = structure.replace(
        element_symbol=np.full(len(structure.element_symbol), "FE")
    )
    mixed = structure.replace(
        element_symbol=np.full(len(structure.element_symbol), "Fe")
    )
    assert mixed.metadata["weight"] == upper.metadata["weight"] > 0


def test_unknown_element_warns(structure):
    symbols = structure.element_symbol.copy()
    symbols[0] = "Xx"
    with pytest.warns(UserWarning):
        structure.replace(element_symbol=symbols)


def test_pdb_chain_truncation_warns(structure, tmp_path):
    chains = np.full(structure.atom_coordinate.shape[0], "AB")
    with pytest.warns(UserWarning):
        structure.replace(chain_identifier=chains).to_file(str(tmp_path / "out.pdb"))


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_gzipped_structure_matches_plain(tmp_path, suffix):
    import gzip

    source = Path(__file__).parents[1] / "data" / "Structures" / f"5khe{suffix}"
    target = tmp_path / f"5khe{suffix}.gz"
    target.write_bytes(gzip.compress(source.read_bytes()))
    np.testing.assert_array_equal(
        Structure.from_file(str(target)).atom_coordinate,
        Structure.from_file(str(source)).atom_coordinate,
    )


def test_pdb_roundtrip_blank_chain_and_segment(tmp_path):
    source = Path(__file__).parents[1] / "data" / "Structures" / "5khe.pdb"
    lines = []
    for line in source.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            line = f"{line[:21]} {line[22:72]:<50}SEG1{line[76:]}"
        lines.append(line)
    path = tmp_path / "blank.pdb"
    path.write_text("\n".join(lines) + "\n")

    structure = Structure.from_file(str(path))
    assert set(structure.segment_identifier) == {"SEG1"}
    structure.to_file(str(tmp_path / "out.pdb"))
    back = Structure.from_file(str(tmp_path / "out.pdb"))
    np.testing.assert_array_equal(back.atom_coordinate, structure.atom_coordinate)


def test_mmcif_write_keeps_quoted_categories(tmp_path):
    from tme.io.parser import MMCIFParser

    source = STRUCTURES / "5khe.cif"
    out = tmp_path / "out.cif"
    Structure.from_file(str(source)).to_file(str(out))
    assert out.read_text().startswith("data_5khe\n")

    before, after = (
        dict(MMCIFParser(str(source)).items()),
        dict(MMCIFParser(str(out)).items()),
    )
    assert before["chem_comp"]["type"][0] == "L-peptide linking"
    for category in ("chem_comp", "audit_author", "entity"):
        assert after[category] == before[category]


def test_pdb_atom_names_follow_the_column_rule(tmp_path):
    structure = Structure.from_file(str(STRUCTURES / "5khe.pdb"))[[0, 1]]
    structure = structure.replace(
        atom_name=np.array(["CA", "FE"]), element_symbol=np.array(["C", "FE"])
    )
    out = tmp_path / "out.pdb"
    structure.to_file(str(out))

    atoms = [x for x in out.read_text().splitlines() if x.startswith("ATOM")]
    assert [x[12:16] for x in atoms] == [" CA ", "FE  "]
    np.testing.assert_array_equal(
        Structure.from_file(str(out)).atom_name, structure.atom_name
    )


def test_mmcif_values_survive_quoting():
    from tme.io._files import quote
    from tme.io.parser import MMCIFParser

    values = ["3'-5' exonuclease", "O5'", "a b", '"x" y', "_x", "#x", "data_x", "C"]
    line = " ".join(quote(x) for x in values)
    assert MMCIFParser._split_line(line) == values
