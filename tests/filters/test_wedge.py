"""
Tests for the wedge filters.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import dataclasses

import numpy as np
import pytest

from tme.filters import Wedge, WedgeReconstructed
from tme.filters.utils import frequencies, frequency_magnitude
from tme.filters.wedge import _weight_tilts
from tme.io.tilts import TiltGeometry


def _geom(angles, tilt_axis="y", beam="z"):
    return TiltGeometry(angles, tilt_axis=tilt_axis, beam=beam)


class TestWedge:
    def test_angle_weighting_matches_tilt_cosine(self):
        angles = np.array([-60.0, 0.0, 45.0])
        data = Wedge(weight_type="angle", geometry=_geom(angles))(shape=(16, 16, 16))[
            "data"
        ]
        per_tilt = data.reshape(len(angles), -1)[:, 0]
        np.testing.assert_allclose(per_tilt, np.cos(np.radians(angles)), rtol=1e-6)

    def test_relion_weighting_frequency_and_exposure_decay(self):
        angles = np.array([0.0, 0.0])
        wedge = Wedge(
            weights=np.array([1.0, 20.0]),
            weight_type="relion",
            geometry=_geom(angles),
        )
        data = wedge(shape=(32, 32, 32))["data"]

        assert data[0, 0, 0] == pytest.approx(1.0, abs=1e-6)
        assert data[0].min() < data[0, 0, 0]
        assert data[1].sum() < data[0].sum()

    def test_unknown_weight_type_raises(self):
        with pytest.raises(ValueError):
            Wedge(weight_type="nonsense", geometry=_geom((0.0,)))(shape=(8, 8, 8))


class TestWedgeReconstructed:
    @pytest.mark.parametrize(
        "weight_type", ["constant", "angle", "relion", "grigorieff", None, "nonsense"]
    )
    def test_continuous_wedge_rejects_non_binary_weighting(self, weight_type):
        wedge = WedgeReconstructed(
            geometry=_geom((-60, 60)),
            create_continuous_wedge=True,
            weight_type=weight_type,
        )
        with pytest.raises(ValueError):
            wedge(shape=(8, 8, 8))

    def test_constant_weighting_preserves_weights(self):
        angles = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
        explicit = WedgeReconstructed(
            weights=np.cos(np.radians(angles)),
            weight_type="constant",
            geometry=_geom(angles),
        )(shape=(32, 32, 32))["data"]
        cosine = WedgeReconstructed(weight_type="angle", geometry=_geom(angles))(
            shape=(32, 32, 32)
        )["data"]
        np.testing.assert_array_equal(explicit, cosine)

    @pytest.mark.parametrize("level_x", [7.0, 25.0, 30.0])
    @pytest.mark.parametrize("create_continuous_wedge", [True, False])
    def test_level_x_changes_both_wedge_paths(self, create_continuous_wedge, level_x):
        # setup_filter builds the step wedge for the template and the continuous one
        # for the target, from one geometry. The step reconstruction used to tile a
        # one voxel plane, which dropped level_x without a trace.
        angles = (
            (-60.0, 60.0)
            if create_continuous_wedge
            else (-60.0, -30.0, 0.0, 30.0, 60.0)
        )
        kw = dict(create_continuous_wedge=create_continuous_wedge)
        flat = WedgeReconstructed(geometry=TiltGeometry(angles), **kw)(
            shape=(32, 32, 32)
        )["data"]
        levelled = WedgeReconstructed(
            geometry=TiltGeometry(angles, level_x=level_x), **kw
        )(shape=(32, 32, 32))["data"]
        assert not np.array_equal(flat, levelled)

    @pytest.mark.parametrize("shape", [(32, 16, 32), (32, 32, 16)])
    def test_levelled_wedge_box_invariant(self, shape):
        geometry = TiltGeometry((-50.0, 60.0), level_x=20.0)
        wedge = WedgeReconstructed(geometry=geometry, create_continuous_wedge=True)

        cubic = np.asarray(wedge(shape=(32, 32, 32))["data"])
        narrow = np.asarray(wedge(shape=shape)["data"])

        same_frequencies = tuple(slice(None, None, 32 // n) for n in shape)
        np.testing.assert_array_equal(narrow, cubic[same_frequencies])

    @pytest.mark.parametrize(
        "tilt_axis, beam",
        [("y", "z"), ("x", "z"), ("z", "y"), ("y", "x"), ("x", "y"), ("z", "x")],
    )
    @pytest.mark.parametrize("level_x", [0.0, 7.0, 30.0, -22.5])
    def test_closed_form_coefficients_match_rotations(self, tilt_axis, beam, level_x):
        from dataclasses import replace

        geometry = TiltGeometry(
            [-60.0, 0.0, 60.0],
            tilt_axis=tilt_axis,
            beam=beam,
            level_x=level_x,
            level_y=4.0,
        )

        beam_unit = np.zeros(3)
        beam_unit[geometry.beam_axis] = 1.0
        # rotations() adds level_y back, so the probe lands at 0, 90 and 180 exactly.
        probe = replace(
            geometry, angles=np.array([0.0, 90.0, 180.0]) - geometry.level_y
        )
        normals = probe.rotations() @ beam_unit
        cosine_term = (normals[0] - normals[2]) / 2
        constant = (normals[0] + normals[2]) / 2
        sine_term = normals[1] - constant

        # rotations() left multiplies the inverse leveling, the transpose of Warp's
        # Euler(...) * RotateX(LevelAngleX), and folds the sweep sense in.
        level = np.radians(level_x)
        expected = np.zeros((3, 3))
        expected[0, geometry.sweep_axis] = 1.0
        expected[1, geometry.beam_axis] = np.cos(level)
        expected[1, geometry.rotation_axis] = np.sin(level)

        probed = np.stack([sine_term, cosine_term, constant])
        np.testing.assert_allclose(probed, expected, atol=1e-12)

    def test_dose_weighting_requires_dose(self):
        with pytest.raises(ValueError):
            WedgeReconstructed(
                weight_type="relion", geometry=_geom([-60.0, 0.0, 60.0])
            )(shape=(16, 16, 16))

    def test_reconstructed_wedge_accepts_dose_weighting(self):
        angles = [-60.0, -30.0, 0.0, 30.0, 60.0]
        dose = [0.0, 2.0, 4.0, 6.0, 8.0]
        relion = WedgeReconstructed(
            weight_type="relion",
            weights=dose,
            spacing=4.0,
            geometry=_geom(angles),
        )(shape=(32, 32, 32))["data"]
        angle = WedgeReconstructed(weight_type="angle", geometry=_geom(angles))(
            shape=(32, 32, 32)
        )["data"]
        assert not np.array_equal(relion, angle)

    def test_wider_tilt_range_increases_coverage(self):
        narrow = WedgeReconstructed(
            create_continuous_wedge=True,
            geometry=_geom((-30.0, 30.0)),
        )(shape=(32, 32, 32))["data"]
        wide = WedgeReconstructed(
            create_continuous_wedge=True,
            geometry=_geom((-70.0, 70.0)),
        )(shape=(32, 32, 32))["data"]
        assert wide.sum() > narrow.sum()

    def test_continuous_wedge_opens_around_beam(self):
        z = WedgeReconstructed(
            create_continuous_wedge=True,
            geometry=_geom((-50.0, 50.0), tilt_axis="y", beam="z"),
        )(shape=(32, 32, 32))["data"]
        y = WedgeReconstructed(
            create_continuous_wedge=True,
            geometry=_geom((-50.0, 50.0), tilt_axis="z", beam="y"),
        )(shape=(32, 32, 32))["data"]
        assert not np.allclose(z, y)
        np.testing.assert_allclose(z.sum(), y.sum(), rtol=1e-6)

    def test_two_tilt_geometry_preserves_order(self):
        forward = WedgeReconstructed(
            create_continuous_wedge=True, geometry=_geom((-50.0, 45.0))
        )(shape=(24, 32, 16))["data"]
        reversed_ = WedgeReconstructed(
            create_continuous_wedge=True, geometry=_geom((-45.0, 50.0))
        )(shape=(24, 32, 16))["data"]
        assert not np.array_equal(forward, reversed_)

    def test_tilt_series_uses_signed_extremes(self):
        series = WedgeReconstructed(
            create_continuous_wedge=True,
            geometry=_geom((-60.0, -30.0, 0.0, 30.0, 60.0)),
        )(shape=(32, 32, 32))["data"]
        extremes = WedgeReconstructed(
            create_continuous_wedge=True, geometry=_geom((-60.0, 60.0))
        )(shape=(32, 32, 32))["data"]
        np.testing.assert_array_equal(series, extremes)

    @pytest.mark.parametrize("shape", [(17, 24, 13), (64, 48, 31)])
    @pytest.mark.parametrize("level_x", [0.0, 7.0])
    def test_continuous_wedge_is_the_plane(self, shape, level_x):
        from tme.filters.wedge import _wedge_plane

        geometry = TiltGeometry((-50.0, 35.0), tilt_axis="y", beam="z", level_x=level_x)
        data = WedgeReconstructed(create_continuous_wedge=True, geometry=geometry)(
            shape=shape
        )["data"]
        expected = np.broadcast_to(_wedge_plane(shape, geometry), shape)
        np.testing.assert_array_equal(np.asarray(data), expected)

    def test_continuous_wedge_dc_at_origin(self):
        data = WedgeReconstructed(
            create_continuous_wedge=True,
            geometry=_geom((-60.0, 60.0)),
        )(shape=(32, 32, 32))["data"]
        assert data[0, 0, 0] == 1.0


class TestSweptRegion:
    @staticmethod
    def _sampled(shape, geometry, low, high, samples=721):
        """Probed off ``rotations()``, independent of the closed form under test."""

        dense = dataclasses.replace(geometry, angles=np.linspace(low, high, samples))
        normals = dense.rotations()[:, :, geometry.beam_axis] / np.asarray(shape)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        grid = frequencies(shape, spacing=None)
        coords = np.stack(
            np.meshgrid(*(g.ravel() for g in grid), indexing="ij")
        ).reshape(3, -1)
        radius = np.linalg.norm(coords, axis=0)
        interior = radius > 3
        distance = np.abs(normals @ coords[:, interior]) / radius[interior]
        sampled = np.zeros(radius.shape, dtype=bool)
        sampled[interior] = distance.min(axis=0) < 1.0 / radius[interior]
        return sampled.reshape(shape), interior.reshape(shape)

    @pytest.mark.parametrize("shape", [(32, 32, 32), (24, 32, 48)])
    @pytest.mark.parametrize("level_x,level_y", [(0.0, 0.0), (7.0, 4.0)])
    def test_one_sided_series_preserves_asymmetry(self, shape, level_x, level_y):
        from tme.filters.wedge import _wedge_plane

        low, high = 10.0, 60.0
        angles = np.random.default_rng(0).permutation(np.linspace(low, high, 11))
        geometry = TiltGeometry(angles, level_x=level_x, level_y=level_y)
        sampled, interior = self._sampled(shape, geometry, low, high)
        claimed = np.broadcast_to(_wedge_plane(shape, geometry), shape).astype(bool)
        assert not np.any(claimed[interior] & ~sampled[interior])

        ordered = geometry.replace(angles=np.sort(angles))
        np.testing.assert_array_equal(
            claimed, np.broadcast_to(_wedge_plane(shape, ordered), shape)
        )


class TestWeightLengths:
    @staticmethod
    def _geom(n):
        return TiltGeometry(np.linspace(-60.0, 60.0, n), tilt_axis="y", beam="z")

    @pytest.mark.parametrize("weighting", ["constant", "relion", "grigorieff"])
    def test_scalar_weight_broadcasts_to_tilts(self, weighting):
        from tme.filters.wedge import _weight_tilts

        out = _weight_tilts(
            shape=(8, 8, 8),
            geometry=self._geom(3),
            weight_type=weighting,
            weights=2.0,
            spacing=1.0,
        )
        assert out.shape[0] == 3

    @pytest.mark.parametrize("weighting", ["constant", "relion", "grigorieff"])
    def test_partial_weight_list_rejected(self, weighting):
        from tme.filters.wedge import _weight_tilts

        with pytest.raises(ValueError):
            _weight_tilts(
                shape=(8, 8, 8),
                geometry=self._geom(3),
                weight_type=weighting,
                weights=[1.0, 2.0],
                spacing=1.0,
            )

    def test_divisible_partial_weight_list_rejected(self):
        from tme.filters.wedge import _weight_tilts

        with pytest.raises(ValueError):
            _weight_tilts(
                shape=(8, 8, 8),
                geometry=self._geom(4),
                weight_type="constant",
                weights=[1.0, 2.0],
            )

    @pytest.mark.parametrize("weighting", ["constant", "relion", "grigorieff"])
    def test_full_weight_list_preserved(self, weighting):
        from tme.filters.wedge import _weight_tilts

        out = _weight_tilts(
            shape=(8, 8, 8),
            geometry=self._geom(3),
            weight_type=weighting,
            weights=[1.0, 2.0, 3.0],
            spacing=1.0,
        )
        assert out.shape[0] == 3
        assert len({float(np.asarray(out[i]).mean()) for i in range(3)}) == 3


class TestWedgeMatchesTheReconstruction:
    SHAPE = (32, 32, 32)
    LOW, HIGH = -60.0, 60.0

    def _sampled(self, geometry):
        from tme.filters.reconstruction import ReconstructFromTilt

        dense = dataclasses.replace(
            geometry, angles=np.linspace(self.LOW, self.HIGH, 121)
        )
        plane = [s for i, s in enumerate(self.SHAPE) if i != dense.beam_axis]
        slices = np.ones((dense.n_tilts, *plane), dtype=np.float32)
        rec = ReconstructFromTilt(geometry=dense)(data=slices, shape=self.SHAPE)
        return np.asarray(rec["data"]) > 0

    @pytest.mark.parametrize("axes", [(2, 0), (1, 0), (0, 2), (2, 1), (0, 1), (1, 2)])
    @pytest.mark.parametrize("level_x", [0.0, 30.0])
    def test_wedge_excludes_unsampled_frequencies(self, axes, level_x):
        from tme.cli._common import geometry_from_wedge_axes
        from tme.filters.wedge import _wedge_plane

        dense = dataclasses.replace(
            geometry_from_wedge_axes(axes, np.array([self.LOW, self.HIGH])),
            level_x=level_x,
        )
        sampled = self._sampled(dense)
        claimed = np.broadcast_to(_wedge_plane(self.SHAPE, dense), self.SHAPE).astype(
            bool
        )

        # The discrete series leaves gaps at the Nyquist corners.
        ball = frequency_magnitude(shape=self.SHAPE, spacing=1) <= 0.4
        stray = int((claimed & ~sampled & ball).sum())
        assert stray == 0, f"{axes} at level_x={level_x} claims {stray} unsampled"

    def test_pairings_match_reconstruction(self):
        from tme.cli._common import geometry_from_wedge_axes
        from tme.filters.wedge import _wedge_plane

        ball = frequency_magnitude(shape=self.SHAPE, spacing=1) <= 0.4
        counts = set()
        for axes in [(2, 0), (1, 0), (0, 2), (2, 1), (0, 1), (1, 2)]:
            geometry = geometry_from_wedge_axes(axes, np.array([self.LOW, self.HIGH]))
            sampled = self._sampled(geometry)
            claimed = np.broadcast_to(
                _wedge_plane(self.SHAPE, geometry), self.SHAPE
            ).astype(bool)
            counts.add(int((sampled & ~claimed & ball).sum()))
        assert len(counts) == 1, f"pairings disagree with the reconstruction: {counts}"


class TestWeightDtypes:
    @staticmethod
    def _geom(n=3):
        return TiltGeometry(np.linspace(-60.0, 60.0, n), tilt_axis="y", beam="z")

    @pytest.mark.parametrize(
        "weight_type", ["binary", "constant", "angle", "relion", "grigorieff"]
    )
    def test_every_weighting_returns_float32(self, weight_type):
        from tme.filters.wedge import _weight_tilts

        out = _weight_tilts(
            shape=(8, 8, 8),
            geometry=self._geom(),
            weight_type=weight_type,
            weights=[1.0, 2.0, 3.0],
            spacing=1.0,
        )
        assert out.dtype == np.float32


@pytest.mark.parametrize(
    "weights", [None, [1.0, 7.0, 30.0, 2.0, 19.0]], ids=["unweighted", "dosed"]
)
def test_per_tilt_binary_wedge_is_one(weights):
    geometry = TiltGeometry(np.linspace(-60.0, 60.0, 5), tilt_axis="y", beam="z")
    out = np.asarray(
        Wedge(geometry=geometry, weight_type="binary", weights=weights)(
            shape=(8, 8, 8)
        )["data"]
    )
    assert np.unique(out).tolist() == [1.0]


@pytest.mark.parametrize("spacing", [2.0, (2.0, 1.0, 1.5)])
def test_weights_are_evaluated_on_the_tilt_plane(spacing):
    geometry = TiltGeometry(np.array([-45.0, 0.0, 30.0]))
    dose = np.array([10.0, 0.0, 20.0])
    got = _weight_tilts((24, 32, 16), geometry, "relion", spacing, dose)
    plane_spacing = spacing if np.isscalar(spacing) else spacing[:2]
    freq = frequency_magnitude((24, 32), spacing=plane_spacing)
    for i, angle in enumerate(geometry.angles):
        want = np.exp(-dose[i] * freq**2) * np.cos(np.radians(angle))
        np.testing.assert_allclose(got[i], want, rtol=1e-6)


@pytest.mark.parametrize("weight_type", ["binary", "constant"])
def test_wedge_requires_angles(weight_type):
    with pytest.raises(ValueError):
        Wedge(geometry=TiltGeometry(), weight_type=weight_type, weights=1.0)(
            shape=(16, 16, 16)
        )


@pytest.mark.parametrize(
    "weight_type", ["binary", "constant", "angle", "relion", "grigorieff"]
)
def test_wedge_weights_are_read_only(weight_type):
    geometry = TiltGeometry(np.array([-30.0, 0.0, 30.0]))
    data = Wedge(geometry=geometry, weight_type=weight_type, weights=[1.0, 2.0, 3.0])(
        shape=(8, 10, 12)
    )["data"]
    assert data.dtype == np.float32
    assert not data.flags.writeable
