"""
Tests the astigmatism frame against Warp's reconstructed 3D CTF.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import pathlib

import numpy as np

from tme.core.transform import gridding_correction
from tme.filters import CTF, Compose, ReconstructFromTilt
from tme.filters.utils import frequency_magnitude
from tme.io.tilts import TiltSeries

CONVENTIONS = pathlib.Path(__file__).resolve().parents[1] / "data" / "conventions"
XML = CONVENTIONS / "warp_astigmatism_series.xml"
REFERENCE = CONVENTIONS / "warp_astigmatism_ctf3d.npz"
SIZE = 32
# Warp evaluates its CTF at twice the box.
FACTOR = 2


def _half_to_full(half: np.ndarray, n: int) -> np.ndarray:
    """Expand a real, even half spectrum whose last axis is cropped."""
    full = np.zeros((n, n, n), dtype=np.float64)
    full[:, :, : half.shape[2]] = half
    idx = np.arange(n)
    for k in range(half.shape[2], n):
        full[:, :, k] = half[np.ix_((-idx) % n, (-idx) % n)][:, :, n - k]
    return full


def _warp_reference() -> np.ndarray:
    half = np.load(REFERENCE)["data"].astype(np.float64)
    # An MRC read gives [z, y, x] while pytme indexes [x, y, z].
    return np.transpose(_half_to_full(half, SIZE), (2, 1, 0))


def _undersample(data: np.ndarray) -> np.ndarray:
    """Crop a Fourier volume ``FACTOR`` times the box to ``SIZE`` in real space."""
    real = np.fft.fftshift(np.fft.ifftn(data))
    start = (FACTOR * SIZE) // 2 - SIZE // 2
    real = real[(slice(start, start + SIZE),) * 3]
    real /= np.asarray(gridding_correction((SIZE,) * 3, FACTOR))
    return np.fft.fftn(np.fft.ifftshift(real)).real


def _ours(astigmatism_deg: np.ndarray) -> np.ndarray:
    """The filter chain tme/utils/cli.py builds, on Warp's grid."""
    series = TiltSeries.from_file(str(XML))
    chain = Compose(
        [
            CTF(
                geometry=series.geometry,
                defocus=series.defocus,
                defocus_delta=series.defocus_delta,
                astigmatism_angle=np.radians(astigmatism_deg),
                phase_shift=np.radians(series.phase_shift),
                acceleration_voltage=series.acceleration_voltage,
                spherical_aberration=series.spherical_aberration,
                amplitude_contrast=series.amplitude_contrast,
                spacing=4.0,
                correction_mode="phase-flip",
            ),
            ReconstructFromTilt(
                geometry=series.geometry, reconstruction_weighting="amplitude"
            ),
        ]
    )
    data = chain(shape=(FACTOR * SIZE,) * 3)["data"]
    return _undersample(np.asarray(data, dtype=np.float64))


def _agreement(ours: np.ndarray, warp: np.ndarray) -> tuple[float, float]:
    """Correlation and least-squares relative residual, inside the band."""
    freq = frequency_magnitude(shape=(SIZE,) * 3, spacing=1)
    keep = freq < 0.4
    a, b = ours[keep], warp[keep]
    scale = float(a @ b / (a @ a))
    resid = float(np.linalg.norm(scale * a - b) / np.linalg.norm(b))
    return float(np.corrcoef(a, b)[0, 1]), resid


def test_xml_fixture_has_required_geometry():
    series = TiltSeries.from_file(str(XML))
    assert series.geometry.axis_angle is not None
    assert np.all(np.abs(series.geometry.axis_angle) > 1.0)
    volume_frame = series.astigmatism_volume_frame()
    assert volume_frame is not None
    off_axis = np.abs((volume_frame % 90.0) - 45.0) < 40.0
    assert off_axis.sum() >= len(volume_frame) // 2, volume_frame
    assert len(np.unique(np.round(volume_frame, 6))) > 1


def test_volume_frame_angle_matches_warp():
    warp = _warp_reference()
    series = TiltSeries.from_file(str(XML))
    detector = np.asarray(series.astigmatism_angle, dtype=np.float64)
    axis = np.asarray(series.geometry.axis_angle, dtype=np.float64)

    correct = _agreement(_ours(series.astigmatism_volume_frame()), warp)
    flipped = _agreement(_ours(detector + axis), warp)

    assert correct[0] > 0.99, correct
    assert correct[1] < 0.15, correct
    assert flipped[0] < correct[0] - 0.05, (correct, flipped)
    assert flipped[1] > correct[1] + 0.10, (correct, flipped)


def test_volume_frame_improves_astigmatism_agreement():
    warp = _warp_reference()
    series = TiltSeries.from_file(str(XML))
    correct = _agreement(_ours(series.astigmatism_volume_frame()), warp)
    unconverted = _agreement(_ours(np.asarray(series.astigmatism_angle)), warp)
    assert unconverted[1] > correct[1] + 0.10, (correct, unconverted)
