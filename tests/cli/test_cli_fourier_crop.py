from fractions import Fraction

import numpy as np
import pytest

from tme.cli import _common as cli
from tme.io import Density
from tme.runtime import memory


def _crop_in_memory(density, mask, ratio):
    unit, coarse = 2 * ratio.numerator, 2 * ratio.denominator
    box = tuple(slice(0, -(-n // unit) * unit) for n in density.shape)
    shape = tuple(b.stop // unit * coarse for b in box)
    keep = tuple(slice(0, -(-n * coarse // unit)) for n in density.shape)

    edge = {"mode": "edge"}
    mask = Density(mask).adjust_box(box, pad_kwargs=edge)
    mask = mask.resample(float(ratio), shape=shape).data[keep]
    density = density.adjust_box(box, pad_kwargs=edge)
    spacing = np.multiply(density.spacing, float(ratio))
    return density.resample(spacing, method="fourier").adjust_box(keep), mask


@pytest.fixture
def inputs(tmp_path):
    rng = np.random.default_rng(6)
    data = rng.normal(size=(37, 30, 21)).astype(np.float32)
    path = tmp_path / "target.mrc"
    Density(data, origin=(3.0, -2.0, 7.0), spacing=(2.5, 2.5, 2.5)).to_file(str(path))
    mask = (rng.random(data.shape) > 0.5).astype(np.float32)
    return Density.from_file(str(path), use_memmap=True), mask


def test_fourier_crop_blocks_match_in_memory(inputs):
    density, mask = inputs
    ratio = Fraction(4, 3)

    cropped, cropped_mask = cli.fourier_crop(density, mask, ratio, budget=1)

    expected, expected_mask = _crop_in_memory(density, mask, ratio)
    np.testing.assert_allclose(cropped.data, expected.data, atol=1e-6)
    np.testing.assert_allclose(cropped_mask, expected_mask, atol=1e-6)
    np.testing.assert_allclose(cropped.spacing, expected.spacing)
    np.testing.assert_allclose(cropped.origin, expected.origin)


def test_fourier_crop_budget_does_not_change_result(inputs):
    density, mask = inputs
    ratio = Fraction(4, 3)

    small, small_mask = cli.fourier_crop(density, mask, ratio, budget=1)
    whole, whole_mask = cli.fourier_crop(density, mask, ratio, budget=None)

    np.testing.assert_allclose(small.data, whole.data, atol=1e-6)
    np.testing.assert_allclose(small_mask, whole_mask, atol=1e-6)


@pytest.mark.parametrize("default", [False, True])
def test_fourier_crop_peak_allocation_below_input_size(tmp_path, monkeypatch, default):
    import tracemalloc

    data = np.random.default_rng(7).normal(size=(96, 80, 64)).astype(np.float32)
    path = tmp_path / "large.mrc"
    Density(data, spacing=(2.0, 2.0, 2.0)).to_file(str(path))
    density = Density.from_file(str(path), use_memmap=True)
    budget = data.nbytes // 4
    monkeypatch.setattr(memory, "host_memory", lambda: budget)

    tracemalloc.start()
    try:
        cli.fourier_crop(density, None, Fraction(2), None if default else budget)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < data.nbytes
