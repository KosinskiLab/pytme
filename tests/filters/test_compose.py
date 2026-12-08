"""
Tests for filter composition.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from tme.filters import (
    BandPass,
    ChainTransform,
    ComposableFilter,
    Compose,
    Laplace,
    ReconstructFromTilt,
    evaluate_filter,
)
from tme.io import TiltGeometry


class MockFilter(ComposableFilter):
    def _evaluate(self, *args, **kwargs):
        return {"data": np.ones((10, 10)), "shape": (10, 10)}


class MockChainTransform(ChainTransform):
    def _evaluate(self, data, shape, **kwargs):
        return {"data": data + 1.0, "shape": shape}


class MockFilterTwo(ComposableFilter):
    def _evaluate(self, *args, **kwargs):
        return {"data": np.full((10, 10), 2.0), "shape": (10, 10)}


mock_transform = MockFilter()
mock_chain_transform = MockChainTransform()
mock_transform_two = MockFilterTwo()


def mock_transform_error(**kwargs):
    return {"data": np.ones((10, 10))}


class TestCompose:
    def test_empty_chain_returns_empty_result(self):
        assert Compose(())() == {}

    def test_multiplicative_filters_multiply(self):
        compose = Compose((mock_transform_two, mock_transform_two, mock_transform_two))
        result = compose(real=False)
        assert np.allclose(result["data"], 8.0)

    def test_chain_transform_replaces_accumulated_data(self):
        compose = Compose((mock_transform_two, mock_chain_transform))
        result = compose(real=False)
        assert np.allclose(result["data"], 3.0)

    def test_real_crops_last_axis(self):
        result = Compose((mock_transform,))(real=True)
        assert result["data"].shape == (10, 6)

    def test_non_filter_callable_rejected(self):
        with pytest.raises(ValueError):
            Compose((mock_transform, mock_transform_error))()

    def test_grid_and_tilt_stack_cannot_be_multiplied(self):
        shape = (8, 8, 8)
        tilt_bandpass = BandPass(geometry=TiltGeometry(np.linspace(-40, 40, 8)))
        with pytest.raises(ValueError):
            Compose([tilt_bandpass, Laplace()])(shape=shape)

    def test_evaluate_filter_rejects_volume_shaped_tilt_stack(self):
        shape = (8, 8, 8)
        tilt_bandpass = BandPass(geometry=TiltGeometry(np.linspace(-40, 40, 8)))
        with pytest.raises(ValueError):
            evaluate_filter(Compose([tilt_bandpass]), shape)

    def test_reconstruction_requires_a_tilt_stack(self):
        geometry = TiltGeometry(np.linspace(-40, 40, 8))
        chain = Compose([Laplace(), ReconstructFromTilt(geometry=geometry)])
        with pytest.raises(ValueError):
            chain(shape=(8, 8, 8))


class TestComposableFilter:
    def test_runtime_kwargs_preserve_instance_attributes(self):
        from tme.filters import BandPassReconstructed

        instance = BandPassReconstructed(lowpass=20.0, spacing=4.0)
        with pytest.raises(ValueError):
            instance(shape=(16, 16), lowpass=40.0)

    def test_tunable_field_accepts_params(self):
        from tme.filters import BandPassReconstructed

        instance = BandPassReconstructed(lowpass=20.0, spacing=4.0)
        tuned = instance(shape=(16, 16), params={"lowpass": 40.0})["data"]

        configured = BandPassReconstructed(lowpass=40.0, spacing=4.0)
        np.testing.assert_array_equal(tuned, configured(shape=(16, 16))["data"])
        assert not np.array_equal(tuned, instance(shape=(16, 16))["data"])

    def test_untunable_field_rejected(self):
        from tme.filters import BandPassReconstructed

        instance = BandPassReconstructed(lowpass=20.0, spacing=4.0)
        with pytest.raises(ValueError):
            instance(shape=(16, 16), params={"spacing": 1.0})
        with pytest.raises(ValueError):
            instance(shape=(16, 16), spacing=1.0)

    def test_subclass_field_kwargs_rejected(self):
        @dataclass
        class Scale(ComposableFilter):
            free_fields: ClassVar[tuple[str, ...]] = ("factor",)

            factor: float = 1.0

            def _evaluate(self, shape, params, **kwargs):
                assert "factor" not in kwargs
                factor = params.get("factor", self.factor)
                return {"data": np.full(shape, factor), "shape": shape}

        assert Scale(factor=2.0)(shape=(2, 2))["data"].tolist() == [[2.0, 2.0]] * 2
        tuned = Scale(factor=2.0)(shape=(2, 2), params={"factor": 3.0})["data"]
        np.testing.assert_array_equal(tuned, np.full((2, 2), 3.0))
        with pytest.raises(ValueError):
            Scale(factor=2.0)(shape=(2, 2), factor=99.0)
