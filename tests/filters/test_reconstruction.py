"""
Tests for the normalization and amplitude of ``ReconstructFromTilt``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.filters import (
    CTF,
    Compose,
    ReconstructFromTilt,
    Wedge,
    WedgeReconstructed,
    construction_cache,
)
from tme.filters.utils import frequency_magnitude
from tme.io.tilts import TiltGeometry

ANGLES = [-60.0, -30.0, 0.0, 30.0, 60.0]
SHAPE = (24, 24, 24)


def _geom(angles: list[float] = ANGLES) -> TiltGeometry:
    return TiltGeometry(angles=angles, tilt_axis="y", beam="z")


def _stack(mode: str = "phase-flip", **kw: dict) -> tuple:
    geom = _geom()
    return geom, CTF(
        geometry=geom, defocus=30000.0, spacing=4.0, correction_mode=mode, **kw
    )(shape=SHAPE)


class TestNormalize:
    def test_reconstruction_requires_one_plane_per_tilt(self):
        geom, ret = _stack()
        with pytest.raises(ValueError):
            ReconstructFromTilt(geometry=geom)(shape=SHAPE, data=ret["data"][:1])

    def test_count_ignores_amplitude(self):
        geom, ret = _stack()
        rec = ReconstructFromTilt(geometry=geom, reconstruction_weighting="uniform")
        without = rec(shape=SHAPE, data=ret["data"])["data"]
        with_weights = rec(
            shape=SHAPE, data=ret["data"], data_weights=ret["data_weights"]
        )["data"]
        np.testing.assert_array_equal(np.asarray(without), np.asarray(with_weights))

    def test_amplitude_differs_from_count(self):
        geom, ret = _stack()
        count = ReconstructFromTilt(geometry=geom, reconstruction_weighting="uniform")(
            shape=SHAPE, data=ret["data"]
        )["data"]
        amplitude = ReconstructFromTilt(
            geometry=geom, reconstruction_weighting="amplitude"
        )(shape=SHAPE, data=ret["data"], data_weights=ret["data_weights"])["data"]
        assert not np.allclose(np.asarray(count), np.asarray(amplitude))

    def test_single_tilt_preserves_data(self):
        geom = TiltGeometry(angles=[0.0], tilt_axis="y", beam="z")
        ctf = CTF(
            geometry=geom,
            defocus=30000.0,
            spacing=4.0,
            correction_mode="phase-flip",
        )(shape=SHAPE)
        data = np.asarray(ctf["data"])
        amplitude = np.asarray(ctf["data_weights"])
        assert amplitude.std() > 0.1, "a flat amplitude would make this vacuous"

        rec = np.asarray(
            ReconstructFromTilt(geometry=geom, reconstruction_weighting="amplitude")(
                shape=SHAPE, data=data, data_weights=amplitude
            )["data"]
        )
        # DC sits at the origin, so the untilted plane is slice zero.
        plane = rec[:, :, 0]
        expected = data[0]
        # The kept region comes from the code's own Nyquist definition, since reading
        # it off the nonzero output would select for the answer.
        freq = frequency_magnitude(shape=SHAPE, spacing=1)
        keep = freq[:, :, 0] <= 0.5
        assert keep.mean() > 0.6, "the retained band must not be a sliver"
        np.testing.assert_allclose(plane[keep], expected[keep], rtol=1e-4, atol=1e-5)

    def test_unweighted_amplitude_matches_count(self):
        geom, ret = _stack()
        amplitude = ReconstructFromTilt(
            geometry=geom, reconstruction_weighting="amplitude"
        )(shape=SHAPE, data=ret["data"])["data"]
        count = ReconstructFromTilt(geometry=geom, reconstruction_weighting="uniform")(
            shape=SHAPE, data=ret["data"]
        )["data"]
        np.testing.assert_array_equal(np.asarray(amplitude), np.asarray(count))

    def test_amplitude_is_the_default(self):
        geom, ret = _stack()
        default = ReconstructFromTilt(geometry=geom)(
            shape=SHAPE, data=ret["data"], data_weights=ret["data_weights"]
        )["data"]
        amplitude = ReconstructFromTilt(
            geometry=geom, reconstruction_weighting="amplitude"
        )(shape=SHAPE, data=ret["data"], data_weights=ret["data_weights"])["data"]
        np.testing.assert_array_equal(np.asarray(default), np.asarray(amplitude))

    def test_amplitude_shape_mismatch_rejected(self):
        geom, ret = _stack()
        bad = np.asarray(ret["data_weights"])[:, :-1, :]
        with pytest.raises(ValueError):
            ReconstructFromTilt(geometry=geom, reconstruction_weighting="amplitude")(
                shape=SHAPE, data=ret["data"], data_weights=bad
            )

    def test_unknown_normalization_rejected(self):
        geom, ret = _stack()
        with pytest.raises(ValueError):
            ReconstructFromTilt(geometry=geom, reconstruction_weighting="weighted")(
                shape=SHAPE, data=ret["data"]
            )

    def test_constant_amplitude_matches_count(self):
        geom, ret = _stack()
        flat = np.full_like(np.asarray(ret["data_weights"]), 0.37)
        count = ReconstructFromTilt(geometry=geom, reconstruction_weighting="uniform")(
            shape=SHAPE, data=ret["data"]
        )["data"]
        amplitude = ReconstructFromTilt(
            geometry=geom, reconstruction_weighting="amplitude"
        )(shape=SHAPE, data=ret["data"], data_weights=flat)["data"]
        np.testing.assert_allclose(
            np.asarray(amplitude), np.asarray(count), rtol=1e-5, atol=1e-6
        )


class TestChainCarriesTheAmplitude:
    def test_filter_order_preserves_amplitude(self):
        geom = _geom()
        dose = [0.0, 3.0, 6.0, 9.0, 12.0]
        ctf = CTF(geometry=geom, defocus=30000.0, spacing=4.0)
        wedge = Wedge(geometry=geom, weight_type="relion", weights=dose, spacing=4.0)
        rec = ReconstructFromTilt(geometry=geom, reconstruction_weighting="amplitude")

        reconstructed = Compose([wedge, ctf, rec])(shape=SHAPE)
        assert "data_weights" not in reconstructed
        a = reconstructed["data"]
        b = Compose([ctf, wedge, rec])(shape=SHAPE)["data"]
        np.testing.assert_allclose(np.asarray(a), np.asarray(b))

    def test_chain_without_ctf_has_no_amplitude(self):
        geom = _geom()
        wedge = Wedge(
            geometry=geom,
            weight_type="relion",
            weights=[0.0, 3.0, 6.0, 9.0, 12.0],
            spacing=4.0,
        )
        out = Compose([wedge])(shape=SHAPE)
        assert "data_weights" not in out


def test_gridding_cached_per_geometry(monkeypatch):
    import tme.filters.reconstruction as reconstruction
    from tme.filters.apply import evaluate_filter

    geometry = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    chain = Compose(
        [
            CTF(
                defocus=tuple(np.full(5, 30000.0)),
                spacing=5.0,
                geometry=geometry,
                correction_mode="phase-flip",
            ),
            ReconstructFromTilt(geometry=geometry),
        ]
    )
    calls = []
    original = reconstruction._gridding_geometry

    def counted(*args, **kwargs):
        calls.append(args[:3])
        return original(*args, **kwargs)

    monkeypatch.setattr(reconstruction, "_gridding_geometry", counted)

    shape = (16, 16, 16)
    with construction_cache():
        first = evaluate_filter(
            chain, shape, centered_position=np.array([0.0, 0.0, 0.0])
        )
        second = evaluate_filter(
            chain, shape, centered_position=np.array([0.0, 0.0, 4.0])
        )

    assert len(calls) == 1
    assert not np.allclose(first, second), "a moved particle must change the filter"


def test_gridding_cache_safe_under_jit():
    import jax

    from tme.filters.apply import evaluate_filter

    geometry = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    chain = Compose(
        [
            CTF(
                defocus=tuple(np.full(5, 30000.0)),
                spacing=5.0,
                geometry=geometry,
                correction_mode="phase-flip",
            ),
            ReconstructFromTilt(geometry=geometry),
        ]
    )
    shape = (16, 16, 16)
    with construction_cache():
        inside = jax.jit(lambda: evaluate_filter(chain, shape))()
        outside = evaluate_filter(chain, shape)

    assert np.allclose(np.asarray(inside), np.asarray(outside))


@pytest.mark.parametrize("shape", [(48, 48, 48), (32, 48, 64)])
def test_tilt_planes_fill_tall_boxes(shape):
    geometry = TiltGeometry(np.arange(-60, 61, 3.0))
    continuous = WedgeReconstructed(create_continuous_wedge=True, geometry=geometry)
    gridded = WedgeReconstructed(geometry=geometry)
    want = np.asarray(continuous(shape=shape)["data"]) > 0
    got = np.asarray(gridded(shape=shape)["data"]) > 0
    inside = frequency_magnitude(shape, spacing=1) < 0.45
    assert not np.any(want & inside & ~got)


@pytest.mark.parametrize("plane", [(10, 10), (14, 14), (12, 10)])
def test_reconstruction_rejects_planes_of_another_box(plane):
    geometry = TiltGeometry(np.array([-30.0, 0.0, 30.0]))
    with pytest.raises(ValueError):
        ReconstructFromTilt(geometry=geometry)(
            data=np.ones((3, *plane), np.float32), shape=(12, 12, 12)
        )
