"""
Tests for spectral whitening.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.filters.curve import Curve
from tme.filters.utils import frequency_magnitude
from tme.filters.wedge import WedgeReconstructed
from tme.filters.whitening import (
    _mean_log_periodogram,
    _sampling_weight,
    _weighted_log_radial,
    whitening_curve,
)
from tme.io.tilts import TiltGeometry


def _colored_noise(shape, exponent, rng):
    f = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    q = frequency_magnitude(shape, spacing=0.5)
    amp = (1.0 + q) ** exponent
    return np.fft.ifftn(f * amp).real.astype(np.float32)


def _wedged(vol, angles=(-50.0, 50.0)):
    wedge = WedgeReconstructed(
        geometry=TiltGeometry(angles, tilt_axis="y", beam="z"),
        create_continuous_wedge=True,
    )
    mask = np.asarray(wedge(shape=vol.shape)["data"]) > 0
    return np.fft.ifftn(np.fft.fftn(vol) * mask).real.astype(np.float32)


class TestPatchHelpers:
    def test_mean_log_periodogram_shape_and_dof(self):
        rng = np.random.default_rng(0)
        vol = rng.standard_normal((32, 32, 32)).astype(np.float32)
        mlp, dof = _mean_log_periodogram(
            vol, patch_size=16, overlap=0.5, reject_frac=0.0, max_patches=1024
        )
        assert mlp.shape == (16, 16, 16 // 2 + 1)
        assert np.isfinite(mlp).all()
        assert dof > 0

    def test_mean_log_periodogram_rejects_high_variance_patches(self):
        rng = np.random.default_rng(1)
        vol = rng.standard_normal((32, 32, 32)).astype(np.float32)
        _, dof_all = _mean_log_periodogram(vol, 16, 0.5, 0.0, max_patches=1024)
        _, dof_cut = _mean_log_periodogram(vol, 16, 0.5, 0.2, max_patches=1024)
        assert dof_cut < dof_all


class TestWeightedLogRadial:
    def test_recovers_flat_power(self):
        rng = np.random.default_rng(0)
        L = 24
        psd = rng.exponential(scale=1.0, size=(L, L, L // 2 + 1)).astype(np.float64)
        mean_log = np.log(psd)
        weight = np.ones_like(psd)
        _, prof = _weighted_log_radial(mean_log, weight, (L, L, L))
        assert abs(np.nanmedian(prof[2:-2]) - 1.0) < 0.15

    def test_zero_weight_gives_nan(self):
        L = 16
        mean_log = np.zeros((L, L, L // 2 + 1))
        weight = np.zeros_like(mean_log)
        q, prof = _weighted_log_radial(mean_log, weight, (L, L, L))
        assert np.isnan(prof).all()
        assert abs(q[-1] - 0.5) < 1e-6

    @pytest.mark.parametrize(
        "real_shape", [(64, 64, 16), (16, 16, 64), (64, 32, 16), (48, 16)]
    )
    def test_shells_follow_longest_axis(self, real_shape):
        rng = np.random.default_rng(0)
        shape = (*real_shape[:-1], real_shape[-1] // 2 + 1)
        psd = rng.exponential(scale=1.0, size=shape).astype(np.float64)
        q, prof = _weighted_log_radial(np.log(psd), np.ones(shape), real_shape)

        assert q.shape == (max(real_shape) // 2 + 1,)
        assert abs(q[-1] - 0.5) < 1e-6
        assert np.isfinite(prof).all(), "a shell went unsampled"
        assert abs(np.nanmedian(prof[2:-2]) - 1.0) < 0.2


class TestSamplingWeight:
    @pytest.mark.parametrize("step", [2.0, 5.0])
    @pytest.mark.parametrize("patch", [32, 64])
    def test_weight_is_binary(self, step, patch):
        geom = TiltGeometry(np.arange(-50, 51, step), tilt_axis="y", beam="z")
        weight = _sampling_weight((patch,) * 3, geom)
        assert set(np.unique(weight)) == {0.0, 1.0}
        assert 0.1 < weight.mean() < 0.6

    def test_two_tilts_sample_separate_planes(self):
        # Weighting two tilts by the hull between them claimed shells the acquisition
        # never touched.
        shape = (32,) * 3
        geom = TiltGeometry((-50.0, 50.0), tilt_axis="y", beam="z")
        weight = _sampling_weight(shape, geom)
        assert set(np.unique(weight)) == {0.0, 1.0}

        hull = np.asarray(
            WedgeReconstructed(
                geometry=geom, weight_type="binary", create_continuous_wedge=True
            )(shape=shape, real=True)["data"]
        )
        assert weight.sum() < 0.5 * hull.sum()


class TestEstimator:
    def test_recovers_spectrum_despite_missing_wedge(self):
        rng = np.random.default_rng(0)
        vol = _colored_noise((64, 64, 64), exponent=-1.5, rng=rng)
        vol_w = _wedged(vol)
        angles = np.arange(-50, 51, 2.0)
        w = whitening_curve(
            vol_w,
            geometry=TiltGeometry(angles, tilt_axis="y", beam="z"),
            patch_size=32,
        )
        assert np.isfinite(w).all()
        assert abs(w.max() - 1.0) < 1e-6
        assert w[0] == 0.0
        assert w[-3] > w[3]

    def test_signal_blob_does_not_dominate(self):
        # Variance rejection needs hundreds of patches to isolate the feature.
        rng = np.random.default_rng(2)
        vol = _colored_noise((128, 128, 128), exponent=-1.0, rng=rng)
        angles = np.arange(-60, 61, 2.0)
        geom = TiltGeometry(angles, tilt_axis="y", beam="z")
        w0 = whitening_curve(vol, geometry=geom, patch_size=32)

        vol2 = vol.copy()
        c = 64
        vol2[c - 8 : c + 8, c - 8 : c + 8, c - 8 : c + 8] += (
            rng.standard_normal((16, 16, 16)) * 20
        ).astype(np.float32)

        w_norej = whitening_curve(
            vol2,
            geometry=geom,
            patch_size=32,
            reject_frac=0.0,
        )
        w_rej = whitening_curve(
            vol2,
            geometry=geom,
            patch_size=32,
            reject_frac=0.1,
        )
        d_norej = np.nanmax(np.abs(w_norej - w0))
        d_rej = np.nanmax(np.abs(w_rej - w0))
        assert d_rej < d_norej
        assert d_rej < 0.05


class TestEstimatorRegularData:
    def test_no_geometry_gives_uniform_whitening(self):
        rng = np.random.default_rng(3)
        vol = _colored_noise((64, 64, 64), exponent=-1.5, rng=rng)
        w = whitening_curve(vol, geometry=None, patch_size=32)
        assert np.isfinite(w).all()
        assert abs(w.max() - 1.0) < 1e-6
        assert w[0] == 0.0
        assert w[-3] > w[3]

    def test_estimates_on_2d_data(self):
        rng = np.random.default_rng(4)
        img = _colored_noise((128, 128), exponent=-1.5, rng=rng)
        w = whitening_curve(img, geometry=None, patch_size=32)
        assert np.isfinite(w).all()
        assert w[-3] > w[3]

    def test_one_shell_per_fourier_voxel(self):
        rng = np.random.default_rng(5)
        vol = _colored_noise((64, 64, 64), exponent=-1.0, rng=rng)
        w = whitening_curve(vol, patch_size=32)
        assert w.shape == (32 // 2 + 1,)
        assert np.asarray(Curve(spectrum=w)(shape=(32, 32, 32))["data"]).max() > 0

    def test_steeper_spectrum_steepens_whitening_profile(self):
        rng = np.random.default_rng(6)
        shallow = _colored_noise((64, 64, 64), exponent=-0.5, rng=rng)
        steep = _colored_noise((64, 64, 64), exponent=-3.0, rng=rng)
        w_shallow = whitening_curve(shallow, patch_size=32)
        w_steep = whitening_curve(steep, patch_size=32)
        assert w_steep[3] < w_shallow[3]


def _whitening_profile():
    rng = np.random.default_rng(0)
    vol = _wedged(_colored_noise((64, 64, 64), exponent=-1.0, rng=rng))
    angles = np.arange(-50, 51, 2.0)
    return whitening_curve(
        vol,
        geometry=TiltGeometry(angles, tilt_axis="y", beam="z"),
        patch_size=32,
    )


class TestCurve:
    def test_applies_to_decoupled_shape(self):
        filt = Curve(spectrum=_whitening_profile())
        data = np.asarray(filt(shape=(50, 50, 50))["data"])
        assert data.shape == (50, 50, 50)
        assert np.isfinite(data).all()
        assert data.min() >= 0.0
        assert abs(data.max() - 1.0) < 1e-3
