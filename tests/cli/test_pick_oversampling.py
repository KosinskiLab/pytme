"""
Tests for subvoxel peak oversampling in ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.cli.pick import _oversample_peaks as _oversample


def _oversample_peaks(*args, **kwargs):
    return _oversample(*args, **kwargs)[0]


FACTOR = 8


def _upsampled_dft(data, ups_size, factor, offsets):
    """0.3.4's ``tme/analyzer/_utils.py::upsampled_dft``."""
    im2pi = 1j * 2 * np.pi
    for n_items, ax_offset in list(zip(data.shape, offsets))[::-1]:
        kernel = (np.arange(ups_size) - ax_offset)[:, None] * np.fft.fftfreq(
            n_items, factor
        )
        kernel = np.exp(-im2pi * kernel).astype(data.dtype, copy=False)
        data = np.tensordot(kernel, data, axes=(1, -1))
    return data


def _global_oversample(scores, positions, factor):
    """0.3.4's ``PeakCaller.oversample_peaks`` over the whole volume, centred by floor."""
    positions = np.asarray(positions, dtype=float).copy()
    ups_size = np.ceil(np.multiply(factor, 1.5))
    dftshift = np.floor(np.divide(ups_size, 2.0))
    offsets = np.subtract(dftshift, np.multiply(positions, factor))

    scores_ft = np.fft.fftn(scores).conj()
    for index in range(positions.shape[0]):
        upsampled = _upsampled_dft(scores_ft, ups_size, factor, offsets[index]).conj()
        maxima = np.unravel_index(np.argmax(np.abs(upsampled)), upsampled.shape)
        positions[index] += np.divide(np.subtract(maxima, dftshift), factor)
    return positions


def _bump(shape, center, shifts, width=0.25):
    """Its band-limited interpolant peaks exactly at ``center + shifts``."""
    grids = np.meshgrid(
        *(np.fft.fftfreq(size) for size in shape), indexing="ij", sparse=True
    )
    window = np.ones(shape, dtype=np.complex128)
    for grid in grids:
        window = window * np.exp(-np.square(grid / width))
    for grid, offset in zip(grids, np.add(center, shifts)):
        window = window * np.exp(-2j * np.pi * grid * offset)
    bump = np.real(np.fft.ifftn(window))
    return np.divide(bump, bump.max()).astype(np.float32)


def _rms(deviation):
    return float(np.sqrt(np.mean(np.square(deviation))))


def _field(shape, rng, noise, count=12, width=0.25):
    scores = (noise * rng.normal(size=shape)).astype(np.float32)
    centers, shifts = [], []
    while len(centers) < count:
        center = rng.integers(8, np.subtract(shape, 8))
        if any(np.abs(np.subtract(center, seen)).max() <= 10 for seen in centers):
            continue
        shift = rng.uniform(-0.5, 0.5, len(shape))
        scores += 20.0 * _bump(shape, center, shift, width=width)
        centers.append(center)
        shifts.append(shift)
    return scores, np.stack(centers), np.stack(shifts)


def _peak_near(scores, center, radius=3):
    box = tuple(slice(x - radius, x + radius + 1) for x in center)
    offset = np.unravel_index(np.argmax(scores[box]), scores[box].shape)
    return np.subtract(np.add(center, offset), radius)


def test_subvoxel_shift_recovered():
    shifts = (0.3, -0.2, 0.45)
    scores = _bump((64, 64, 64), (32, 32, 32), shifts)

    peak = np.array(np.unravel_index(np.argmax(scores), scores.shape))
    refined = _oversample_peaks(scores, peak[None], FACTOR)

    assert np.array_equal(peak, [32, 32, 32])
    expected = np.round(np.multiply(shifts, FACTOR)) / FACTOR
    assert np.allclose(refined[0] - peak, expected)


# Interpolants peaking over 1, 4 and 11 voxels. The broadest bounds the patch.
@pytest.mark.parametrize("width", (0.25, 0.06, 0.02))
def test_patch_refinement_within_one_step_of_global_result(width):
    rng = np.random.default_rng(0)
    scores, centers, _ = _field((64, 64, 64), rng, noise=1.0, width=width)
    peaks = np.stack([_peak_near(scores, center) for center in centers])

    deviation = _oversample_peaks(scores, peaks, FACTOR) - _global_oversample(
        scores, peaks, FACTOR
    )
    assert np.abs(deviation).max() <= 1.0 / FACTOR


def test_wider_patch_improves_whole_volume_agreement():
    rng = np.random.default_rng(0)
    scores, centers, _ = _field((64, 64, 64), rng, noise=1.0)
    peaks = np.stack([_peak_near(scores, center) for center in centers])

    reference = _global_oversample(scores, peaks, FACTOR)
    differing = [
        np.count_nonzero(
            _oversample_peaks(scores, peaks, FACTOR, patch=patch) != reference
        )
        for patch in (8, 16, 32)
    ]
    assert differing == sorted(differing, reverse=True)
    assert differing[0] > differing[-1]


def test_patch_accuracy_matches_whole_volume():
    rng = np.random.default_rng(0)
    scores, centers, shifts = _field((64, 64, 64), rng, noise=1.0)
    peaks = np.stack([_peak_near(scores, center) for center in centers])
    truth = np.add(centers, shifts)

    local = _oversample_peaks(scores, peaks, FACTOR)
    reference = _global_oversample(scores, peaks, FACTOR)

    assert _rms(local - truth) <= _rms(reference - truth)


def test_boundary_peak_refined():
    shifts = (0.3, -0.2, 0.45)
    scores = _bump((64, 64, 64), (3, 60, 32), shifts)

    peaks = np.array(np.unravel_index(np.argmax(scores), scores.shape))[None]
    local = _oversample_peaks(scores, peaks, FACTOR)

    assert np.array_equal(peaks[0], [3, 60, 32])
    assert np.allclose(local, _global_oversample(scores, peaks, FACTOR))


def test_small_volume_uses_whole_patch():
    shifts = (0.3, -0.2, 0.45)
    scores = _bump((16, 16, 16), (8, 8, 8), shifts)

    peaks = np.array([[8, 8, 8]])
    local = _oversample_peaks(scores, peaks, FACTOR, patch=32)

    assert np.allclose(local, _global_oversample(scores, peaks, FACTOR))


@pytest.mark.parametrize("unobserved", [-np.inf, np.inf, np.nan])
def test_nonfinite_samples_zeroed_only_in_patch(
    unobserved: float,
):
    scores = _bump((16, 16, 16), (8, 8, 8), (0.3, -0.2, 0.45))
    scores[:3] = unobserved
    original = scores.copy()
    finite = np.where(np.isfinite(scores), scores, 0)
    peaks = np.array([[8, 8, 8]])

    with np.errstate(invalid="raise", over="raise"):
        local = _oversample_peaks(scores, peaks, FACTOR)

    np.testing.assert_allclose(local, _global_oversample(finite, peaks, FACTOR))
    np.testing.assert_array_equal(scores, original)


def test_peak_refinement_batch_invariant():
    rng = np.random.default_rng(3)
    scores, centers, _ = _field((48, 48, 48), rng, noise=1.0, count=6)
    peaks = np.stack([_peak_near(scores, center) for center in centers])

    one_pass = _oversample_peaks(scores, peaks, FACTOR, batch=len(peaks))
    for batch in (1, 2, 4):
        assert np.allclose(
            _oversample_peaks(scores, peaks, FACTOR, batch=batch), one_pass
        )


def test_oversampling_allocates_kernels_per_batch(monkeypatch):
    scores = np.random.default_rng(3).random((8, 8)).astype(np.float32)
    peaks = np.array([[2, 2], [2, 5], [5, 2], [5, 5], [6, 6]])
    sizes, exp = [], np.exp

    def record(values):
        sizes.append(values.shape[0])
        return exp(values)

    monkeypatch.setattr(np, "exp", record)
    _oversample_peaks(scores, peaks, FACTOR, batch=2)

    assert sizes == [2, 2, 2, 2, 1, 1]


@pytest.mark.parametrize("factor", (1, 2, 4, 16))
def test_refinement_matches_global_result_at_each_factor(factor):
    shifts = (0.3, -0.2, 0.45)
    scores = _bump((64, 64, 64), (32, 32, 32), shifts)

    peaks = np.array([[32, 32, 32]])
    local = _oversample_peaks(scores, peaks, factor)

    assert np.allclose(local, _global_oversample(scores, peaks, factor))


@pytest.mark.parametrize("center", (20.4, 19.6))
def test_half_voxel_oversampling_moves_both_ways(center):
    grid = np.arange(40, dtype=np.float64)
    scores = np.exp(-np.square(grid - center) / 8.0)[:, None] * np.ones((1, 8))
    refined = _oversample_peaks(scores, np.array([[20, 0]]), 2)
    assert refined[0, 0] == pytest.approx(np.round(center * 2) / 2)


@pytest.mark.parametrize("center", (16.5, 16.25))
def test_interpolated_score_is_peak_height(center):
    grid = np.arange(32, dtype=np.float64)
    harmonics = np.arange(-12, 13)[:, None]
    line = np.cos(2 * np.pi * harmonics * (grid - center) / 32).mean(axis=0)
    scores = line[:, None] * np.ones((1, 8))

    position, value = _oversample(scores, np.array([[16, 0]]), 4)

    assert position[0, 0] == pytest.approx(center)
    assert value[0] == pytest.approx(1.0, abs=1e-5)
    assert scores.max() < 0.95


def test_negative_scores_refine_to_maximum():
    grid = np.arange(32, dtype=np.float64)
    scores = (-2.0 + np.exp(-np.square(grid - 16.25) / 8.0))[:, None] * np.ones((1, 8))

    position, value = _oversample(scores, np.array([[16, 0]]), 4)

    assert position[0, 0] == pytest.approx(16.25)
    assert value[0] >= scores.max()
