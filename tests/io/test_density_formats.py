"""
Tests for the density readers and writers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from contextlib import nullcontext
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from tme.io import Density


def test_mrc_roundtrip_preserves_anisotropic_grid(tmp_path):
    a = np.random.default_rng(0).normal(size=(8, 9, 10)).astype(np.float32)
    d = Density(a, spacing=(1.0, 2.0, 4.0), origin=(-3.0, 7.0, 11.0))

    path = str(tmp_path / "v.mrc")
    d.to_file(path)
    ret = Density.from_file(path)

    assert np.allclose(ret.data, a)
    assert np.allclose(ret.spacing, d.spacing)
    assert np.allclose(ret.origin, d.origin)


@pytest.mark.parametrize("mapping", tuple(permutations((1, 2, 3))))
@pytest.mark.parametrize("read_mode", ["read", "memmap", "gzip"])
@pytest.mark.parametrize("origin_from_start", [False, True])
def test_mrc_axis_layouts_preserve_xyz_grid(
    tmp_path: Path,
    mapping: tuple[int, ...],
    read_mode: str,
    origin_from_start: bool,
):
    import mrcfile

    data = np.arange(5 * 7 * 9, dtype=np.float32).reshape(5, 7, 9)
    spacing = np.array([1.5, 2.0, 3.5])
    start_xyz = np.array([2, -3, 4])
    header_origin = np.array([11.0, -7.0, 23.0])
    origin = start_xyz * spacing if origin_from_start else header_origin
    compressed = read_mode == "gzip"
    path = str(tmp_path / ("axes.mrc.gz" if compressed else "axes.mrc"))

    # Construct the on-disk layout independently of Density's writer.
    storage_axes = tuple(axis - 1 for axis in mapping[::-1])
    with mrcfile.new(path, compression="gzip" if compressed else None) as handle:
        handle.set_data(data.transpose(storage_axes).copy())
        handle.header.mapc, handle.header.mapr, handle.header.maps = mapping
        handle.header.mx, handle.header.my, handle.header.mz = data.shape
        handle.voxel_size = tuple(spacing)
        handle.header.origin = tuple(
            np.zeros(3) if origin_from_start else header_origin
        )
        handle.header.nxstart, handle.header.nystart, handle.header.nzstart = start_xyz[
            np.asarray(mapping) - 1
        ]

    warning = pytest.warns(UserWarning) if mapping != (1, 2, 3) else nullcontext()
    with warning:
        result = Density.from_file(path, use_memmap=read_mode == "memmap")

    np.testing.assert_array_equal(result.data, data)
    np.testing.assert_allclose(result.origin, origin)
    np.testing.assert_allclose(result.spacing, spacing)
    assert isinstance(result.data, np.memmap) == (read_mode == "memmap")


@pytest.mark.parametrize("extension", ("mrc", "tiff"))
@pytest.mark.parametrize(
    "gzip,use_memmap", [(True, False), (False, True), (False, False)]
)
def test_density_file_roundtrip(tmp_path, extension, gzip, use_memmap):
    if extension == "tiff":
        pytest.importorskip("imageio")
        pytest.importorskip("tifffile")

    rng = np.random.default_rng(42)
    data = rng.random((50, 50, 50))
    if extension != "mrc":
        data = rng.random((50, 50))
    d = Density(data, spacing=np.ones(data.ndim), origin=np.zeros(data.ndim))

    suffix = f".{extension}.gz" if gzip else f".{extension}"
    path = str(tmp_path / f"density{suffix}")

    d.to_file(path, gzip=gzip)
    ret = Density.from_file(path, use_memmap=use_memmap)

    assert np.allclose(data, ret.data)
    if extension == "mrc":
        assert np.allclose(ret.origin, d.origin)
        assert np.allclose(ret.spacing, d.spacing)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("gzip", [False, True])
def test_png_roundtrip_preserves_integer_values(tmp_path, dtype, gzip):
    pytest.importorskip("imageio")
    data = np.array([[0, 1], [128, np.iinfo(dtype).max]], dtype=dtype)
    path = tmp_path / ("image.png.gz" if gzip else "image.png")

    Density(data).to_file(str(path), gzip=gzip)
    with pytest.warns(UserWarning, match="origin and spacing"):
        result = Density.from_file(str(path))

    np.testing.assert_array_equal(result.data, data)


def test_float_png_points_to_tiff(tmp_path):
    pytest.importorskip("imageio")
    path = tmp_path / "image.png"
    with pytest.raises(ValueError, match="Use TIFF"):
        Density(np.zeros((2, 2), dtype=np.float32)).to_file(str(path))
    assert not path.exists()


@pytest.mark.parametrize("suffix", [".mrc.gz", ".mrc.GZ", ".tiff.gz"])
@pytest.mark.parametrize("kwargs", [{}, {"gzip": False}])
def test_gzip_suffix_requires_explicit_compression(tmp_path, suffix, kwargs):
    path = tmp_path / f"density{suffix}"
    with pytest.raises(ValueError):
        Density(np.zeros((4, 6, 8), np.float32)).to_file(str(path), **kwargs)
    assert not path.exists()


@pytest.mark.parametrize("suffix", [".mrc", ".mrc.gz", ".mrc.GZ"])
def test_explicit_gzip_writes_compressed_density(tmp_path, suffix):
    data = np.ones((4, 6, 8), np.float32)
    path = tmp_path / f"density{suffix}"
    Density(data).to_file(str(path), gzip=True)
    output = path if suffix.lower().endswith(".gz") else Path(f"{path}.gz")
    assert output.read_bytes()[:2] == b"\x1f\x8b"
    np.testing.assert_array_equal(Density.from_file(str(output)).data, data)


def test_image_suffix_selects_format(tmp_path):
    pytest.importorskip("imageio")
    pytest.importorskip("tifffile")
    data = np.random.default_rng(0).random((4, 6, 8)).astype(np.float32)

    path = tmp_path / "density.tif"
    Density(data).to_file(str(path))

    assert path.read_bytes()[:4] in (b"II*\x00", b"MM\x00*")
    np.testing.assert_allclose(Density.from_file(str(path)).data, data)


@pytest.mark.parametrize("name", ["density.h5", "density.HDF5"])
def test_hdf5_densities_are_refused(tmp_path, name):
    with pytest.raises(ValueError):
        Density(np.zeros((4, 4, 4), np.float32)).to_file(str(tmp_path / name))
    (tmp_path / name).write_bytes(b"\x89HDF\r\n\x1a\n")
    with pytest.raises(ValueError):
        Density.from_file(str(tmp_path / name))


def test_from_file_gzipped_memmap_warns(tmp_path):
    data = np.random.default_rng(0).random((10, 11, 12)).astype(np.float32)

    path = str(tmp_path / "density.mrc.gz")
    Density(data).to_file(path, gzip=True)
    with pytest.warns(UserWarning):
        ret = Density.from_file(path, use_memmap=True)

    assert not isinstance(ret.data, np.memmap)


@pytest.mark.parametrize("name", ["density.xyz", "density.mrc"])
def test_unsupported_density_format_rejected(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"not a density\n" * 64)

    with pytest.raises((ValueError, OSError)):
        Density.from_file(str(path))


@pytest.mark.parametrize(
    "suffix", [".mrc", ".mrcs", ".map", ".ccp4", ".rec", ".st", ".ali"]
)
def test_mrc_suffixes_select_mrc_format(tmp_path, suffix):
    data = np.random.default_rng(0).random((4, 6, 8)).astype(np.float32)

    path = tmp_path / f"density{suffix}"
    Density(data).to_file(str(path))

    # The CCP4/MRC stamp sits at byte 208.
    assert path.read_bytes()[208:212] == b"MAP "


@pytest.mark.parametrize("name", ["density.MRC", "density.Map"])
def test_density_suffix_case_preserves_grid(tmp_path, name):
    data = np.random.default_rng(0).random((4, 6, 8)).astype(np.float32)

    path = str(tmp_path / name)
    Density(data, origin=(1, 2, 3), spacing=(2, 2, 2)).to_file(path)
    ret = Density.from_file(path)

    np.testing.assert_array_equal(ret.data, data)
    np.testing.assert_allclose(ret.origin, (1, 2, 3))
    np.testing.assert_allclose(ret.spacing, (2, 2, 2))


@pytest.mark.parametrize("name", ["density.npz", "density.em", "density.h5"])
def test_unsupported_density_suffix_rejected(tmp_path, name):
    path = tmp_path / name
    with pytest.raises(ValueError):
        Density(np.zeros((4, 4, 4), np.float32)).to_file(str(path))
    assert not path.exists()

    path.write_bytes(b"data")
    with pytest.raises(ValueError):
        Density.from_file(str(path))


@pytest.fixture
def no_imageio(monkeypatch):
    import sys

    for name in [m for m in sys.modules if m == "imageio" or m.startswith("imageio.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "imageio", None)
    monkeypatch.setitem(sys.modules, "imageio.v3", None)


def test_structure_template_loads_without_imageio(no_imageio, tmp_path):
    from tme.cli._common import load_template

    pdb = tmp_path / "t.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA A   2       3.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )

    density, structure = load_template(str(pdb), (2.0, 2.0, 2.0))
    assert structure is not None
    assert density.data.ndim == 3


def test_missing_imageio_error_identifies_dependency(no_imageio, tmp_path):
    from tme.cli._common import load_template

    image = tmp_path / "t.tif"
    image.write_bytes(b"II*\x00\x08\x00\x00\x00")

    with pytest.raises(ValueError):
        load_template(str(image), (2.0, 2.0, 2.0))


def test_unreadable_file_error_without_imageio(no_imageio, tmp_path):
    junk = tmp_path / "t.mrc"
    junk.write_bytes(b"not an mrc")

    with pytest.raises(ValueError) as excinfo:
        Density.from_file(str(junk))

    assert not isinstance(excinfo.value, ImportError)


@pytest.mark.parametrize("use_memmap", [False, True])
def test_truncated_mrc_raises_value_error(tmp_path, use_memmap):
    from tme.cli._common import load_template

    path = tmp_path / "t.mrc"
    Density(np.ones((16, 16, 16), np.float32)).to_file(str(path))
    path.write_bytes(path.read_bytes()[:3000])

    with pytest.raises(ValueError):
        Density.from_file(str(path), use_memmap=use_memmap)
    with pytest.raises(ValueError):
        load_template(str(path), (2.0, 2.0, 2.0))


@pytest.mark.parametrize("name", ["t.mrc", "t.mrc.gz"])
def test_invalid_density_raises_value_error(tmp_path, name):
    path = tmp_path / name
    data = np.random.default_rng(0).random((16, 16, 16)).astype(np.float32)
    Density(data).to_file(str(path), gzip=name.endswith(".gz"))
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) // 2])

    with pytest.raises(ValueError):
        Density.from_file(str(path))


def test_missing_density_preserves_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        Density.from_file(str(tmp_path / "absent.mrc"))


def test_malformed_mrc_skips_structure_fallback(tmp_path):
    import mrcfile

    from tme.cli._common import load_template

    path = tmp_path / "t.mrc"
    Density(np.ones((16, 16, 16), np.float32)).to_file(str(path))
    with mrcfile.open(str(path), "r+", permissive=True) as handle:
        handle.header.mapc = handle.header.mapr = 1

    with pytest.raises(ValueError):
        load_template(str(path), (2.0, 2.0, 2.0))


def test_readonly_file_supports_memmap(tmp_path):
    data = np.random.default_rng(0).random((10, 11, 12)).astype(np.float32)
    path = tmp_path / "density.mrc"
    Density(data).to_file(str(path))
    path.chmod(0o444)

    ret = Density.from_file(str(path), use_memmap=True)

    assert isinstance(ret.data, np.memmap)
    np.testing.assert_array_equal(ret.data, data)
    assert not ret.data.flags.writeable


def test_2d_mrc_is_refused(tmp_path):
    import mrcfile

    with pytest.raises(ValueError):
        Density(np.ones((8, 9), np.float32)).to_file(str(tmp_path / "out.mrc"))

    path = str(tmp_path / "image.mrc")
    with mrcfile.new(path) as handle:
        handle.set_data(np.zeros((5, 7), np.float32))
    with pytest.raises(ValueError):
        Density.from_file(path)


def test_mrc_rejects_4d_data(tmp_path):
    with pytest.raises(ValueError):
        Density(np.ones((2, 3, 4, 5), np.float32)).to_file(str(tmp_path / "x.mrc"))


def test_unset_mrc_voxel_size_defaults_to_one(tmp_path):
    import mrcfile

    path = str(tmp_path / "unset.mrc")
    with mrcfile.new(path) as handle:
        handle.set_data(np.zeros((4, 5, 6), np.float32))
    assert Density.from_file(path).spacing == (1.0, 1.0, 1.0)
