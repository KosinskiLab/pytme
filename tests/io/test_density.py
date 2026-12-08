"""
Tests for the operations of ``Density``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from itertools import permutations
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tme.core.transform import rotate
from tme.io import Density, Structure
from tme.rotations import euler_to_matrix

STRUCTURES = Path(__file__).resolve().parents[1] / "data" / "Structures"


def ellipse(shape=(50, 50, 50), center=(20, 20, 20), radius=(10, 5, 10)):
    grid = np.indices(shape, dtype=np.float32)
    center = np.asarray(center, dtype=np.float32).reshape((-1,) + (1,) * len(shape))
    radius = np.asarray(radius, dtype=np.float32).reshape((-1,) + (1,) * len(shape))
    mask = np.square((grid - center) / radius).sum(axis=0) <= 1
    return gaussian_filter(mask * 10.0, sigma=2).astype(np.float32)


DATA = ellipse()


def test_trim_box_bounds_thresholded_region():
    data = np.zeros((20, 20, 20))
    data[0:5, 5:10, 10:15] = np.ones((5, 5, 5))

    d = Density(data)
    assert d.trim_box(cutoff=0.5, margin=2) == (
        slice(0, 7),
        slice(3, 12),
        slice(8, 17),
    )
    assert np.allclose(d.adjust_box(d.trim_box(cutoff=0.5)).data, 1)


def test_trim_box_cutoff_error():
    with pytest.raises(ValueError):
        Density(DATA).trim_box(cutoff=DATA.max())


def test_adjust_box_honors_spacing():
    box = (slice(10, 40, 1), slice(10, 40), slice(10, 40))
    out = Density(DATA, spacing=2.5, origin=1.0).adjust_box(box)
    assert out.shape == (30, 30, 30)
    assert np.allclose(out.origin, 1.0 + 10 * 2.5)


def test_adjust_box_rejects_strided_slices():
    with pytest.raises(ValueError):
        Density(DATA).adjust_box((slice(10, 40, 2), slice(10, 40), slice(10, 40)))


@pytest.mark.parametrize(
    "bounds",
    [(-3, -1), (-10, -5), (6, 8), (-2, 2), (2, 6), (-2, 6), (1, 3), (0, 0)],
)
@pytest.mark.parametrize("fill", [0, 7])
def test_adjust_box_matches_padded_reference(bounds: tuple[int, int], fill: int):
    data = np.arange(16).reshape(4, 4)
    start, stop = bounds
    box = (slice(start, stop), slice(-1, 5))
    density = Density(data, spacing=(2, 3), origin=(10, 20))

    out = density.adjust_box(box, pad_kwargs={"constant_values": fill})

    padded = np.pad(data, 12, constant_values=fill)
    np.testing.assert_array_equal(out.data, padded[start + 12 : stop + 12, 11:17])
    assert out.shape == (stop - start, 6)
    np.testing.assert_allclose(out.origin, (10 + 2 * start, 17))


def test_adjust_box_preserves_symmetric_padding():
    data = np.arange(16).reshape(4, 4)
    out = Density(data).adjust_box(
        (slice(-2, 6), slice(-2, 6)), pad_kwargs={"mode": "symmetric"}
    )
    np.testing.assert_array_equal(out.data, np.pad(data, 2, mode="symmetric"))


def test_resize_box_uncentered_leaves_origin():
    d = Density(DATA)
    out = d.resize_box((70, 70, 70), center=False)
    assert out.shape == (70, 70, 70)
    assert np.allclose(out.origin, d.origin)


def test_resize_box_uses_requested_fill_value():
    out = Density(np.ones(3)).resize_box((5,), padding_value=-1)
    assert np.allclose(out.data, (-1, 1, 1, 1, -1))


def test_resize_box_crops_and_pads_different_axes():
    data = np.arange(20).reshape(5, 4)
    density = Density(data, spacing=(2, 3), origin=(10, 20))

    out = density.resize_box((3, 6), padding_value=-1)

    expected = np.pad(data[1:4], ((0, 0), (1, 1)), constant_values=-1)
    np.testing.assert_array_equal(out.data, expected)
    assert out.spacing == density.spacing
    assert out.origin == (12, 17)


@pytest.mark.parametrize("new_shape", ((70,), (70, 70), (70, 70, 70, 70)))
def test_resize_box_rejects_invalid_shape(new_shape):
    with pytest.raises(ValueError):
        Density(DATA).resize_box(new_shape)


@pytest.mark.parametrize("cutoff", (DATA.min() - 1, 0, DATA.max() - 0.1))
def test_centered_moves_mass_to_box_center(cutoff):
    out = Density(DATA).centered(cutoff=cutoff)
    com = out.center_of_mass(cutoff=0)

    difference = np.abs(np.rint(com).astype(int) - np.array(out.shape) // 2)
    assert np.all(difference <= out.spacing)


@pytest.mark.parametrize("order", (1, 3))
def test_rigid_transform_conserves_weight(order):
    d = Density(DATA).centered(cutoff=0)

    initial_weight = np.sum(np.abs(d.data))
    base = np.eye(d.data.ndim, dtype=np.float32)
    rotation = np.zeros_like(base)
    for z, y, x in set(permutations([0, 1, 2])):
        rotation[:, 0] = base[:, z]
        rotation[:, 1] = base[:, y]
        rotation[:, 2] = base[:, x]

        out = d.rigid_transform(
            rotation=rotation,
            translation=np.zeros(d.data.ndim),
            order=order,
        )
        assert np.abs(1 - initial_weight / np.sum(np.abs(out.data))) < 0.01


@pytest.mark.parametrize("shape", ((20, 21, 22), (24, 24, 24)))
@pytest.mark.parametrize("order", (1, 3))
def test_rigid_transform_matches_core_rotate(shape, order):
    data = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    rotation = euler_to_matrix((30.0, 20.0, 10.0))

    out = Density(data).rigid_transform(rotation, order=order).data
    expected = np.asarray(rotate(jnp.asarray(data), jnp.asarray(rotation), order))

    inside = tuple(slice(4, n - 4) for n in shape)
    np.testing.assert_allclose(out[inside], expected[inside], atol=1e-4)


def test_rigid_transform_translation():
    data = np.zeros((11, 11, 11), dtype=np.float32)
    data[5, 5, 5] = 1

    out = Density(data).rigid_transform(
        rotation=np.eye(3),
        translation=(2, 0, 0),
        order=1,
    )
    assert np.unravel_index(np.argmax(out.data), out.shape) == (7, 5, 5)


def test_rigid_transform_matches_structure():
    rotation, translation = euler_to_matrix((0, 0, 90)), np.array([3.0, 0.0, 0.0])
    data = np.zeros((21, 21, 21), dtype=np.float32)
    data[14, 10, 10] = 1

    out = Density(data).rigid_transform(rotation, translation, order=1)

    points = np.array([[2, 10, 10], [14, 10, 10], [14, 10, 10]], dtype=np.float32)
    structure = Structure.from_file(str(STRUCTURES / "5khe.pdb"))[[0, 1, 2]]
    structure = structure.replace(
        atom_coordinate=points, element_symbol=np.full(3, "C")
    )
    moved = structure.rigid_transform(rotation, translation)
    expected = tuple(np.rint(moved.atom_coordinate[2]).astype(int))
    assert np.unravel_index(np.argmax(out.data), out.shape) == expected


@pytest.mark.parametrize("old, new", ((1.0, 1.5), (3.0, 2.0), (2.0, 4.0)))
def test_spline_resampling_uses_requested_grid(old, new):
    position = np.arange(25) * old
    data = np.broadcast_to(position[:, None, None], (25, 6, 6)).copy()

    out = Density(data, spacing=old).resample(new, order=1)

    n = out.shape[0]
    expected = 12 * old + (np.arange(n) - n // 2) * new
    inside = (expected >= 0) & (expected <= 24 * old)
    middle = out.data[:, out.shape[1] // 2, out.shape[2] // 2]
    np.testing.assert_allclose(middle[inside], expected[inside], atol=1e-6)
    assert np.allclose(out.spacing, new)


def test_spline_resampling_exact_shape():
    out = Density(DATA, spacing=3.0).resample(1.5, order=3, shape=(11, 9, 7))
    assert out.shape == (11, 9, 7)


@pytest.mark.parametrize("method", ["spline", "fourier"])
@pytest.mark.parametrize("dtype", [np.int16, np.uint8, np.bool_])
def test_integer_resampling_preserves_fractions(method: str, dtype: type):
    data = np.tile(np.arange(4)[:, None], (1, 4)).astype(dtype)
    out = Density(data).resample(0.5, method=method)
    expected = Density(data.astype(np.float64)).resample(0.5, method=method)

    assert np.issubdtype(out.data.dtype, np.floating)
    np.testing.assert_allclose(out.data, expected.data, atol=1e-6)
    assert np.any(out.data != np.rint(out.data))


@pytest.mark.parametrize("factor", (2, 4))
def test_fourier_resampling_preserves_band_limited_signal(factor):
    n = 32
    wave = np.cos(2 * np.pi * 2 * np.arange(n) / n)
    data = wave[:, None, None] * wave[None, :, None] * wave[None, None, :]

    out = Density(data).resample(factor, method="fourier")

    np.testing.assert_allclose(out.data, data[::factor, ::factor, ::factor], atol=1e-10)
    assert np.allclose(out.spacing, factor)


@pytest.mark.parametrize(
    "shape,output_shape",
    [
        ((5, 5, 5), (6, 6, 6)),
        ((6, 6, 6), (5, 5, 5)),
        ((5, 6, 7), (8, 9, 10)),
        ((8, 9, 10), (5, 6, 7)),
        ((5, 7), (6, 8)),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fourier_resampling_preserves_constants(
    shape: tuple[int, ...], output_shape: tuple[int, ...], dtype: type
):
    density = Density(np.ones(shape, dtype=dtype))
    spacing = np.divide(shape, output_shape)

    result = density.resample(spacing, method="fourier")

    assert result.shape == output_shape
    np.testing.assert_allclose(result.data, 1.0, atol=1e-6)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize(
    "length,output_length,frequency",
    [
        (5, 6, 1),
        (6, 5, 1),
        (7, 8, 2),
        (8, 7, 2),
        (8, 4, 2),
        (4, 8, 2),
        (8, 5, 2),
        (6, 9, 3),
        (9, 6, 3),
        (8, 4, 3),
    ],
)
def test_fourier_resampling_cosine_amplitude_and_aliasing(
    axis: int, length: int, output_length: int, frequency: int
):
    shape = [3, 3, 3]
    shape[axis] = length
    wave_shape = [1, 1, 1]
    wave_shape[axis] = length
    wave = np.cos(2 * np.pi * frequency * np.arange(length) / length)
    data = np.broadcast_to(wave.reshape(wave_shape), shape).copy()
    spacing = np.ones(3)
    spacing[axis] = length / output_length

    result = Density(data).resample(spacing, method="fourier")

    shape[axis] = wave_shape[axis] = output_length
    expected_wave = np.cos(
        2 * np.pi * frequency * np.arange(output_length) / output_length
    )
    if frequency > output_length / 2:
        expected_wave[:] = 0
    expected = np.broadcast_to(expected_wave.reshape(wave_shape), shape)
    np.testing.assert_allclose(result.data, expected, atol=1e-12)


def test_fourier_resampling_mixed_parities_and_nyquist():
    shape, output_shape = (5, 8, 7), (6, 4, 8)
    frequencies = (1, 2, 2)

    def wave(extent: tuple[int, ...]):
        grid = np.indices(extent)
        return np.prod(
            [
                np.cos(2 * np.pi * f * x / n)
                for f, x, n in zip(frequencies, grid, extent)
            ],
            axis=0,
        )

    density = Density(wave(shape), spacing=(1.5, 2.0, 3.0), origin=(5.0, -4.0, 8.0))
    spacing = np.multiply(density.spacing, np.divide(shape, output_shape))
    result = density.resample(spacing, method="fourier")

    np.testing.assert_allclose(result.data, wave(output_shape), atol=1e-12)
    np.testing.assert_allclose(result.spacing, spacing)
    np.testing.assert_array_equal(result.origin, density.origin)


def test_fourier_resampling_records_realized_spacing():
    period = 25 / 3
    wave = np.sin(2 * np.pi * np.arange(25) / period)
    data = np.broadcast_to(wave[:, None, None], (25, 4, 4)).copy()

    out = Density(data, spacing=1.0).resample(2.0, method="fourier")

    spacing = out.spacing[0]
    assert out.shape[0] == 12
    want = np.sin(2 * np.pi * np.arange(12) * spacing / period)
    np.testing.assert_allclose(out.data[:, 0, 0], want, atol=1e-9)


def test_resample_updates_spacing_per_axis():
    out = Density(DATA).resample(new_spacing=(4, 1, 2))
    assert np.allclose(out.spacing, (4, 1, 2))


def test_resample_method_error():
    with pytest.raises(ValueError):
        Density(DATA).resample(new_spacing=2, method="nearest")


@pytest.mark.parametrize("axis", (0, 1, 2))
def test_align_to_axis(axis):
    density = Density(ellipse(radius=(5, 5, 20)))
    rotation = density.align_to_axis(axis=axis, threshold=0.5)
    rotated = np.argwhere(density.rigid_transform(rotation).data > 0.5)

    assert np.argmax(rotated.std(axis=0)) == axis


def test_align_to_axis_matches_rotations_implementation():
    from tme.rotations import align_to_axis as reference

    data = ellipse(radius=(5, 5, 20))
    coordinates = np.array(np.where(data > 0.0))

    assert np.allclose(
        Density(data).align_to_axis(axis=1),
        reference(coordinates.T, weights=data[tuple(coordinates)], axis=1),
    )


def test_density_broadcasts_scalars_against_ndim():
    d = Density(np.zeros((4, 5, 6)), spacing=2.0, origin=1.0)
    assert d.spacing == (2.0, 2.0, 2.0)
    assert d.origin == (1.0, 1.0, 1.0)
    assert d.shape == (4, 5, 6)


def test_density_rejects_spacing_length_mismatch():
    with pytest.raises(ValueError):
        Density(np.zeros((4, 5, 6)), spacing=(1.0, 2.0))


def test_density_copies_metadata():
    source = {"weight": 1.0}
    d = Density(np.zeros((4, 4, 4)), metadata=source)
    source["weight"] = 2.0
    assert d.metadata["weight"] == 1.0


def test_copy_has_independent_array():
    d = Density(np.zeros((4, 4, 4)))
    other = d.copy()
    other.data[0, 0, 0] = 1.0
    assert d.data[0, 0, 0] == 0.0


def test_empty_zeroes_data_and_stats():
    d = Density(np.ones((4, 4, 4)), spacing=2.0, metadata={"min": -1, "max": 5})
    other = d.empty()
    assert np.all(other.data == 0)
    assert other.spacing == (2.0,) * 3
    assert other.metadata["max"] == 0


def test_resize_box_shifts_the_origin():
    d = Density(np.ones((4, 4, 4)), spacing=2.0, origin=10.0)
    out = d.resize_box((8, 8, 8), center=True)
    assert out.shape == (8, 8, 8)
    # Two elements of padding on the low side at 2.0 per element.
    assert np.allclose(out.origin, (6.0, 6.0, 6.0))
    assert np.allclose(out.spacing, (2.0, 2.0, 2.0))


def test_centered_preserves_physical_center_of_mass():
    array = np.zeros((16, 16, 16), dtype=np.float32)
    array[2:6, 2:6, 2:6] = 1.0
    d = Density(array, spacing=1.0, origin=0.0)

    com_in = d.center_of_mass(cutoff=0)
    physical_in = np.add(d.origin, np.multiply(com_in, d.spacing))

    out = d.centered(cutoff=0)
    com_out = out.center_of_mass(cutoff=0)
    physical_out = np.add(out.origin, np.multiply(com_out, out.spacing))

    assert np.allclose(physical_out, physical_in, atol=1e-3)


@pytest.mark.parametrize("peak", (2.0**-20, 2.0**20))
@pytest.mark.parametrize("relative_cutoff", (0.0, 0.25))
def test_centered_uses_peak_scaled_cutoff(peak, relative_cutoff):
    data = np.zeros((9, 9), dtype=np.float32)
    data[4, 4] = peak
    cutoff = relative_cutoff * peak
    tolerance = np.finfo(data.dtype).eps * peak

    data[0, 0] = cutoff + tolerance
    out = Density(data).centered(cutoff=cutoff)
    assert out.shape == data.shape
    assert out.origin == (0.0, 0.0)

    data[0, 0] = -(cutoff + 2 * tolerance)
    out = Density(data).centered(cutoff=cutoff)
    assert out.shape[0] > data.shape[0]


def test_rigid_transform_keeps_the_grid():
    d = Density(np.random.rand(16, 16, 16), spacing=2.0, origin=3.0)
    out = d.rigid_transform(rotation=np.eye(3))
    assert np.allclose(out.spacing, (2.0,) * 3)
    assert np.allclose(out.origin, (3.0,) * 3)


def test_rigid_transform_preserves_weak_values_and_clears_metadata():
    data = np.array([0, 1e-16, 1], dtype=np.float32)
    out = Density(data, metadata={"max": 1.0}).rigid_transform(np.eye(1), order=0)
    np.testing.assert_array_equal(out.data, data)
    assert out.metadata == {}


def test_rigid_transform_rotates_about_the_box_center():
    array = np.zeros((16, 16, 16), dtype=np.float32)
    array[2:6, 6:10, 6:10] = 1.0
    d = Density(array, spacing=1.0)
    com_in = d.center_of_mass(cutoff=0)

    rotation = euler_to_matrix((0.0, 180.0, 0.0))

    out = d.rigid_transform(rotation=rotation, order=1)
    center = np.floor_divide(d.shape, 2)
    turned = rotation @ (com_in - center) + center
    assert np.allclose(out.center_of_mass(cutoff=0), turned, atol=0.5)


def test_center_of_mass_of_a_uniform_block():
    array = np.zeros((10, 10, 10), dtype=np.float32)
    array[2:6, 3:7, 4:8] = 1.0
    assert np.allclose(Density(array).center_of_mass(cutoff=0.5), (3.5, 4.5, 5.5))


def test_centered_keeps_content_far_from_the_center_of_mass():
    array = np.zeros((64, 8, 8), dtype=np.float32)
    array[1:4, 3:5, 3:5] = 100.0
    array[4:63, 4, 4] = 0.1

    out = Density(array).centered(cutoff=0)
    turned = out.rigid_transform(rotation=euler_to_matrix((90.0, 90.0, 0.0)))
    for d in (out, turned):
        assert np.isclose(np.abs(d.data).sum(), array.sum(), rtol=1e-4)


def test_io_objects_compare_and_hash_by_identity():
    from tme.io import PoseTable

    density = Density(np.ones((4, 4, 4)))
    pose_table = PoseTable.from_arrays(
        translations=np.zeros((2, 3)), angles=np.zeros((2, 3))
    )
    for obj in (density, pose_table):
        assert obj == obj and obj != obj.copy()
        assert {obj: 1}[obj] == 1


@pytest.mark.parametrize("old, new", ((1.0, 3.3), (1.5, 4.3), (2.0, 1.5)))
def test_spline_resampling_preserves_position(old, new):
    grid = np.indices((40, 36, 32)).astype(float)
    blob = np.exp(
        -((grid[0] - 22) ** 2 + (grid[1] - 15) ** 2 + (grid[2] - 17) ** 2) / 8
    )
    density = Density(blob, origin=(5.0, -3.0, 2.0), spacing=old)

    def centre(d):
        position = np.asarray(d.center_of_mass(cutoff=None))
        return np.asarray(d.origin) + position * np.asarray(d.spacing)

    out = density.resample(new, order=3)
    np.testing.assert_allclose(centre(out), centre(density), atol=0.05 * new)


def test_spline_resampling_does_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Density(DATA, spacing=2.0).resample(3.0)


@pytest.mark.parametrize("shape, new", ((31, 32), (31, 33), (30, 33), (30, 32)))
def test_resize_box_preserves_anchor_alignment(shape, new):
    data = np.zeros((shape, 3, 3))
    data[shape // 2] = 1
    out = Density(data).resize_box((new, 3, 3))
    assert np.argmax(out.data[:, 1, 1]) == new // 2


def _resample_in_memory(data, shape, padded=None):
    from tme.io.density import _fourier_resample

    if padded is not None:
        pad = [(0, p - n) for n, p in zip(data.shape, padded)]
        data = np.pad(data, pad, mode="edge")
    for axis, size in enumerate(shape):
        data = _fourier_resample(data, size, axis)
    return data


@pytest.mark.parametrize("budget", [None, 1])
@pytest.mark.parametrize(
    "shape,out_shape",
    [((17, 12, 9), (8, 6, 5)), ((16, 12, 10), (24, 18, 15)), ((5, 7), (6, 8))],
)
def test_block_resample_matches_in_memory(shape, out_shape, budget):
    from tme.io.density import _resample_blocks

    data = np.random.default_rng(0).normal(size=shape).astype(np.float32)

    out = _resample_blocks(data, out_shape, budget)

    assert out.shape == out_shape
    np.testing.assert_allclose(out, _resample_in_memory(data, out_shape), atol=1e-6)


def test_block_resample_pads_like_np_pad():
    from tme.io.density import _resample_blocks

    data = np.random.default_rng(1).normal(size=(13, 10, 7)).astype(np.float32)

    out = _resample_blocks(data, (8, 6, 4), 1, padded=(16, 12, 8))

    expected = _resample_in_memory(data, (8, 6, 4), padded=(16, 12, 8))
    np.testing.assert_allclose(out, expected, atol=1e-6)


@pytest.mark.filterwarnings("error")
def test_block_resample_spills_to_disk(tmp_path, monkeypatch):
    import gc
    import tempfile

    from tme.io.density import _resample_blocks

    opened = []
    original = tempfile.TemporaryFile

    def record(*args, **kwargs):
        opened.append(kwargs.get("dir"))
        return original(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryFile", record)
    data = np.random.default_rng(2).normal(size=(12, 10, 8)).astype(np.float32)

    out = _resample_blocks(data, (6, 5, 4), 1, scratch_dir=str(tmp_path))

    np.testing.assert_allclose(out, _resample_blocks(data, (6, 5, 4), None), atol=1e-6)
    assert opened and set(opened) == {str(tmp_path)}
    del out
    gc.collect()
    assert list(tmp_path.iterdir()) == []


def test_block_resample_keeps_float64():
    from tme.io.density import _resample_blocks

    data = np.random.default_rng(3).normal(size=(8, 6, 4))

    assert _resample_blocks(data, (4, 3, 2), 1).dtype == np.float64


def test_block_resample_reads_memmap_slices(tmp_path):
    from tme.io.density import _resample_blocks

    data = np.random.default_rng(4).normal(size=(14, 11, 9)).astype(np.float32)
    source = np.lib.format.open_memmap(
        tmp_path / "source.npy", mode="w+", dtype=np.float32, shape=data.shape
    )
    source[:] = data
    source.flush()

    out = _resample_blocks(source, (7, 6, 5), 1)

    np.testing.assert_allclose(out, _resample_in_memory(data, (7, 6, 5)), atol=1e-6)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "shape,padded,out_shape,step",
    [
        ((20, 16, 13), (24, 16, 16), (18, 12, 12), 4 / 3),
        ((13, 11, 9), (13, 11, 9), (9, 8, 7), 4 / 3),
    ],
)
def test_linear_blocks_match_spline_resample(shape, padded, out_shape, step):
    from tme.io.density import _linear_axis, _resample_blocks

    mask = (np.random.default_rng(5).random(shape) > 0.5).astype(np.float32)

    out = _resample_blocks(mask, out_shape, 1, padded=padded, op=_linear_axis(step))

    pad = [(0, p - n) for n, p in zip(shape, padded)]
    expected = (
        Density(np.pad(mask, pad, mode="edge")).resample(step, shape=out_shape).data
    )
    np.testing.assert_allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("multiple,on_disk", [(2, True), (3, False)])
def test_block_resample_budget_covers_block_and_both_intermediates(multiple, on_disk):
    from tme.io.density import _resample_blocks

    data = np.random.default_rng(7).normal(size=(12, 10, 8)).astype(np.float32)

    out = _resample_blocks(data, data.shape, multiple * data.nbytes)

    assert isinstance(out, np.memmap) == on_disk
