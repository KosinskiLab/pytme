"""
Tests for the band-pass filters.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.filters import BandPass, BandPassReconstructed
from tme.filters.bandpass import _band, _cutoffs
from tme.filters.utils import frequencies, frequency_magnitude
from tme.io.tilts import TiltGeometry


class TestBandPassPerTilt:
    def test_one_mask_per_tilt(self):
        angles = (-60.0, 0.0, 60.0)
        data = BandPass(
            lowpass=20.0,
            spacing=4.0,
            geometry=TiltGeometry(angles, tilt_axis="y", beam="z"),
        )(shape=(24, 32, 16))["data"]
        assert data.shape == (3, 24, 32)

    @pytest.mark.parametrize("shape", [(24, 32, 16), (24, 32)])
    def test_tilt_bandpass_is_the_plane_bandpass(self, shape):
        geometry = TiltGeometry(np.array([-45.0, 0.0, 30.0]))
        bands = dict(lowpass=8, highpass=40, spacing=2)
        got = BandPass(geometry=geometry, **bands)(shape=shape)["data"]
        plane = BandPassReconstructed(**bands)(shape=shape[:2])["data"]
        np.testing.assert_array_equal(
            np.asarray(got), np.broadcast_to(plane, (3, *shape[:2]))
        )

    def test_tilt_bandpass_requires_angles(self):
        with pytest.raises(ValueError):
            BandPass(lowpass=8, geometry=TiltGeometry())(shape=(16, 16, 16))


class TestInterpolateSpectrum:
    def test_constant_profile_below_nyquist(self):
        from tme.filters import Curve

        shape = (16, 16, 16)
        data = Curve(spectrum=np.ones(20, dtype=np.float32))(shape=shape)["data"]
        assert data.shape == shape
        radius = frequency_magnitude(shape, spacing=0.5)
        np.testing.assert_allclose(data[radius <= 1], 1.0, atol=1e-6)
        assert data.min() >= 0.0
        assert abs(data.max() - 1.0) < 1e-6

    def test_profile_maps_by_radius(self):
        from tme.filters import Curve

        # Past |q| = 1 the profile is cut, not extrapolated.
        profile = np.linspace(0.0, 1.0, 33).astype(np.float32)
        data = Curve(spectrum=profile)(shape=(32, 32, 32))["data"]

        axis = data[:17, 0, 0]
        assert axis[0] == pytest.approx(0.0, abs=1e-6)
        assert axis[-1] == pytest.approx(1.0, abs=1e-6)
        assert np.all(np.diff(axis) > 0)

        assert data[16, 16, 16] == 0.0


def bandpass(grid, lowpass=None, highpass=None, spacing=1.0, edge_width=0.1):
    highcut, lowcut = _cutoffs(lowpass, highpass, spacing)
    squared = (np.square(grid, dtype=np.float32),)
    return np.asarray(_band(squared, highcut, lowcut, float(edge_width) * 0.5))


class TestRaisedCosineBandPass:
    @staticmethod
    def _warp_kernel(
        r: np.ndarray, k_low: float, k_high: float, softedge: float
    ) -> np.ndarray:
        """Warp ``Bandpass.cu`` ``BandpassNonCubicKernel``, fraction of Nyquist."""
        if softedge <= 0:
            return ((r >= k_low) & (r <= k_high)).astype(np.float64)
        edgelow = np.cos(np.minimum(1, np.maximum(0, k_low - r) / softedge) * np.pi)
        edgehigh = np.cos(np.minimum(1, np.maximum(0, (r - k_high) / softedge)) * np.pi)
        return (edgelow * 0.5 + 0.5) * (edgehigh * 0.5 + 0.5)

    def test_passband_is_one(self):
        grid = np.array([0.0, 0.05, 0.15, 0.25], dtype=np.float32)
        result = bandpass(grid, lowpass=4.0, spacing=1.0, edge_width=0.2)
        np.testing.assert_array_equal(result, [1.0, 1.0, 1.0, 1.0])

    def test_transmission_one_at_cutoff(self):
        grid = np.array([0.25], dtype=np.float32)
        result = bandpass(grid, lowpass=4.0, spacing=1.0, edge_width=0.2)
        assert result[0] == pytest.approx(1.0)

    def test_transmission_zero_beyond_edge(self):
        grid = np.array([0.35, 0.4, 0.5], dtype=np.float32)
        result = bandpass(grid, lowpass=4.0, spacing=1.0, edge_width=0.2)
        np.testing.assert_allclose(result, 0.0, atol=1e-7)

    def test_transmission_half_at_skirt_midpoint(self):
        grid = np.array([0.30], dtype=np.float32)
        result = bandpass(grid, lowpass=4.0, spacing=1.0, edge_width=0.2)
        assert result[0] == pytest.approx(0.5, abs=1e-6)

    def test_skirt_decreases_monotonically(self):
        grid = np.linspace(0.25, 0.35, 50, dtype=np.float32)
        result = bandpass(grid, lowpass=4.0, spacing=1.0, edge_width=0.2)
        assert np.all(np.diff(result) < 0)

    def test_highpass_skirt_mirrors_lowpass(self):
        grid = np.array([0.25, 0.20, 0.15, 0.0], dtype=np.float32)
        result = bandpass(grid, highpass=4.0, spacing=1.0, edge_width=0.2)
        np.testing.assert_allclose(result, [1.0, 0.5, 0.0, 0.0], atol=1e-6)

    def test_zero_edge_matches_legacy_bandpass(self):
        grid = frequency_magnitude((16, 16, 16), spacing=1)
        for lowpass, highpass, spacing in (
            (4.0, None, 1.0),
            (2.0, 8.0, 1.0),
            (None, 6.0, 2.0),
            (5.0, 30.0, 3.0),
        ):
            highcut = grid.max() if lowpass is None else np.max(spacing / lowpass)
            lowcut = 0 if highpass is None else np.max(spacing / highpass)
            expected = (grid <= highcut) & (grid >= lowcut)
            result = bandpass(grid, lowpass, highpass, spacing, edge_width=0.0)
            np.testing.assert_array_equal(result, expected.astype(result.dtype))

    def test_kernel_matches_warp(self):
        r = np.linspace(0, 1.4, 4001)  # fraction of Nyquist
        for k_low, k_high, softedge in (
            (0.0, 0.4, 0.02),
            (0.05, 0.4, 0.02),
            (0.1, 0.9, 0.05),
            (0.0, 0.4, 0.0),
            (0.2, 0.25, 0.02),
        ):
            expected = self._warp_kernel(r, k_low, k_high, softedge)
            lowpass = None if k_high <= 0 else 1.0 / (k_high * 0.5)
            highpass = None if k_low <= 0 else 1.0 / (k_low * 0.5)
            result = bandpass(r * 0.5, lowpass, highpass, 1.0, edge_width=softedge)
            # The tolerance is float32 arithmetic against a float64 reference.
            np.testing.assert_allclose(result, expected, atol=1e-5)

    def test_no_cutoff_is_identity(self):
        grid = frequency_magnitude((8, 8), spacing=1)
        assert np.all(bandpass(grid, None, None, 1.0) == 1.0)

    def test_filter_preserves_input(self):
        grid = frequency_magnitude((8, 8), spacing=1)
        before = grid.copy()
        bandpass(grid, lowpass=4.0, spacing=1.0)
        np.testing.assert_array_equal(grid, before)

    def test_non_cubic_band_uses_physical_frequency(self):
        data = BandPassReconstructed(lowpass=4.0, spacing=1.0, edge_width=0.0)(
            shape=(16, 32)
        )["data"]
        assert data[0, 0] == 1.0
        assert (data[4, 0], data[5, 0]) == (1.0, 0.0)
        assert (data[0, 8], data[0, 9]) == (1.0, 0.0)

    def test_default_edge_width_is_tenth_nyquist(self):
        assert BandPassReconstructed().edge_width == 0.1
        assert BandPass().edge_width == 0.1

    def test_default_edge_suppresses_ringing(self):
        n = 256
        grid = np.abs(np.fft.fftfreq(n))

        def sidelobe_energy(edge_width):
            profile = bandpass(grid, lowpass=8.0, spacing=1.0, edge_width=edge_width)
            kernel = np.fft.fftshift(np.fft.ifft(profile).real)
            kernel = kernel / kernel.max()
            center = n // 2
            edge = center
            while edge + 1 < n and kernel[edge + 1] < kernel[edge]:
                edge += 1
            energy = kernel**2
            outside = (
                energy[: center - (edge - center)].sum() + energy[edge + 1 :].sum()
            )
            return outside / energy.sum()

        hard = sidelobe_energy(0.0)
        assert sidelobe_energy(BandPassReconstructed().edge_width) < 0.66 * hard


class TestBandPassReconstructedProgram:
    @pytest.mark.parametrize("lowpass", [3.0, None])
    def test_band_matches_explicit_evaluation(self, lowpass):
        import jax.numpy as jnp

        shape = (12, 10, 14)
        grids = frequencies(shape, spacing=1)
        norm = jnp.sqrt(sum(jnp.square(jnp.asarray(x)) for x in grids))
        highcut = norm.max() if lowpass is None else 1.0 / lowpass
        distance = jnp.maximum(jnp.maximum(norm - highcut, 1.0 / 20.0 - norm), 0)
        expected = jnp.cos(jnp.pi * jnp.minimum(distance / 0.05, 1)) * 0.5 + 0.5
        got = BandPassReconstructed(lowpass=lowpass, highpass=20.0, spacing=1.0)(
            shape=shape
        )["data"]
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_bandpass_cutoff_traces():
    import jax

    from tme.filters import Compose, ReconstructFromTilt
    from tme.filters.apply import evaluate_filter

    geometry = TiltGeometry([-30.0, 0.0, 30.0])
    chain = Compose(
        [
            BandPass(geometry=geometry, lowpass=20.0, spacing=4.0),
            ReconstructFromTilt(geometry=geometry),
        ]
    )
    traced = jax.jit(
        lambda lowpass: evaluate_filter(
            chain, (16, 16, 16), params={0: {"lowpass": lowpass}}
        )
    )
    direct = evaluate_filter(chain, (16, 16, 16))
    np.testing.assert_allclose(traced(20.0), direct, atol=1e-6)
