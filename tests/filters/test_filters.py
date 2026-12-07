"""
Tests for applying and evaluating target filters.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.filters import (
    BandPassReconstructed,
    ComposableFilter,
    Compose,
    apply_lowpass,
)
from tme.filters.apply import evaluate_filter


class _JaxFilter(ComposableFilter):
    def _evaluate(self, *args, **kwargs):
        import jax.numpy as jnp

        return {"data": jnp.full((8, 8, 8), 2.0, jnp.float32), "shape": (8, 8, 8)}


class TestApplyLowpass:
    def test_lowpass_removes_high_frequencies(self):
        rng = np.random.default_rng(2)
        target = rng.normal(size=(24, 24, 24)).astype(np.float32)
        out = apply_lowpass(target, 8.0, 2.0)
        assert out.dtype == np.float32 and out.shape == target.shape
        assert out.var() < 0.5 * target.var()

    def test_integer_data_filtered_to_float(self):
        data = np.zeros((16, 16, 16), np.uint8)
        data[6:10, 6:10, 6:10] = 1
        out = apply_lowpass(data, 4.0, 1.0)
        assert out.dtype == np.float32
        assert out.sum() == pytest.approx(data.sum(), rel=1e-4)


class TestEvaluateFilter:
    def test_dc_bin_zeroed(self):
        chain = Compose([BandPassReconstructed(lowpass=8.0, spacing=(2.0,) * 3)])
        raw = chain(shape=(8, 8, 8), real=True)["data"]
        assert raw[0, 0, 0] == 1.0

        got = evaluate_filter(chain, (8, 8, 8))
        assert got[0, 0, 0] == 0.0
        assert np.array_equal(got[1:], raw[1:])

    @pytest.mark.parametrize("shape", [(16, 16, 16), (15, 20, 11), (24, 17)])
    def test_filter_ends_at_nyquist(self, shape):
        from tme.filters.utils import crop_real_fourier, frequency_magnitude

        chain = Compose([BandPassReconstructed(highpass=100.0, spacing=1.0)])
        got = np.asarray(evaluate_filter(chain, shape))
        radius = crop_real_fourier(frequency_magnitude(shape, spacing=1))
        assert np.all(got[radius > 0.5] == 0)
        assert np.all(got[(radius <= 0.5) & (radius > 0.1)] > 0)

    def test_dc_bin_zeroed_on_device(self):
        import jax

        got = evaluate_filter(Compose([_JaxFilter()]), (8, 8, 8))
        assert isinstance(got, jax.Array)
        assert got.shape == (8, 8, 5)
        assert got[(0,) * got.ndim] == 0.0
        assert got[1, 1, 1] == 2.0

    def test_chain_output_grid_mismatch_rejected(self):
        with pytest.raises(ValueError):
            evaluate_filter(Compose([_JaxFilter()]), (16, 16, 16))
