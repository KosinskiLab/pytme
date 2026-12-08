"""
Tests for the filter utilities.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.filters.bandpass import BandPassReconstructed
from tme.filters.ctf import CTF, CTFReconstructed
from tme.filters.utils import (
    _require_isotropic,
    crop_real_fourier,
    frequencies,
    frequency_magnitude,
    pad_to_length,
    tilt_plane,
)
from tme.io.tilts import TiltGeometry

_Z = TiltGeometry((0.0,), tilt_axis="y", beam="z")


class TestPreprocessUtils:
    @pytest.mark.parametrize("beam_axis", (0, 1, 2))
    def test_tilt_plane_drops_the_beam_axis(self, beam_axis):
        shape = (10, 15, 30)
        expected = tuple(x for i, x in enumerate(shape) if i != beam_axis)
        assert tilt_plane(shape, beam_axis) == expected

    @pytest.mark.parametrize("shape", ((10,), (10, 15), (10, 15, 30)))
    def test_crop_real_fourier(self, shape):
        data = np.random.rand(*shape)
        data_crop = crop_real_fourier(data)
        assert data_crop.shape == np.fft.rfftn(data).shape

    @pytest.mark.parametrize("value", [1, 2.7, None, [4.0]])
    def test_pad_to_length_broadcasts_a_single_value(self, value):
        result = pad_to_length(value, 5)
        assert len(result) == 5
        assert len(set(result.tolist())) == 1

    def test_pad_to_length_preserves_full_input(self):
        result = pad_to_length([1.0, 2.0, 3.0], 3)
        assert result.tolist() == [1.0, 2.0, 3.0]

    @pytest.mark.parametrize("n,length", [(5, 10), (3, 10), (12, 10), (2, 5)])
    def test_pad_to_length_rejects_partial_input(self, n, length):
        with pytest.raises(ValueError):
            pad_to_length(np.arange(n, dtype=float), length)


class TestRequireIsotropic:
    @pytest.mark.parametrize(
        "spacing", [2.0, (2.0,), (2.0, 2.0, 2.0), (1.7, 1.7000000476837158, 1.7)]
    )
    def test_isotropic_spacing_becomes_scalar(self, spacing):
        assert _require_isotropic(spacing, "X") == pytest.approx(
            np.atleast_1d(spacing)[0]
        )

    @pytest.mark.parametrize("spacing", [(2.0, 2.0, 2.02), (1.0, 1.0, 2.0), (2.0, 4.0)])
    def test_anisotropic_spacing_rejected(self, spacing):
        with pytest.raises(ValueError):
            _require_isotropic(spacing, "SomeFilter")


class TestFiltersRefuseAnisotropy:
    ANISOTROPIC = (2.0, 4.0, 2.0)

    @pytest.mark.parametrize(
        "name,build",
        [
            ("CTF", lambda spacing: CTF(defocus=(3e4,), spacing=spacing, geometry=_Z)),
            (
                "CTFReconstructed",
                lambda spacing: CTFReconstructed(
                    defocus=(3e4,), spacing=spacing, geometry=_Z
                ),
            ),
            (
                "bandpass",
                lambda spacing: BandPassReconstructed(lowpass=20.0, spacing=spacing),
            ),
        ],
        ids=["CTF", "CTFReconstructed", "BandPassReconstructed"],
    )
    def test_anisotropic_spacing_rejected(self, name, build):
        with pytest.raises(ValueError):
            build(self.ANISOTROPIC)(shape=(16, 16, 16))

    def test_relion_dose_weighting_accepts_anisotropy(self):
        from tme.filters.wedge import Wedge
        from tme.io.tilts import TiltGeometry

        geometry = TiltGeometry((-30.0, 0.0, 30.0), tilt_axis="y", beam="z")

        def at(spacing):
            return Wedge(
                geometry=geometry,
                weight_type="relion",
                weights=(10.0, 20.0, 30.0),
                spacing=spacing,
            )(shape=(16, 16, 16))["data"]

        isotropic = at((2.0, 2.0, 2.0))
        anisotropic = at(self.ANISOTROPIC)
        assert not np.allclose(np.asarray(isotropic), np.asarray(anisotropic))


@pytest.mark.parametrize(
    "n,spacing",
    [(n, spacing) for n in (10, 100, 1000) for spacing in (1, 2, 3)]
    + [(64, 1.0), (32, 2.62), (37, 1.7), (24, 4.0)],
)
def test_frequencies_are_numpys_fftfreq(n, spacing):
    expected = np.fft.fftfreq(n, d=spacing)
    got = frequencies((n,), spacing=spacing)[0]
    np.testing.assert_allclose(got, expected, atol=1e-7)

    norm = frequency_magnitude((n,), spacing=spacing)
    np.testing.assert_allclose(norm, np.abs(expected), atol=1e-7)


@pytest.mark.parametrize("n", [16, 17, 31, 64])
@pytest.mark.parametrize("spacing", [1.0, 2.62])
def test_real_frequencies_are_numpys_rfftfreq(n, spacing):
    got = frequencies((5, n), spacing=spacing, real=True)[-1].ravel()
    np.testing.assert_allclose(got, np.fft.rfftfreq(n, d=spacing), atol=1e-7)
