"""
Tests for the CTF filters.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tme.filters import CTF, Compose, CTFReconstructed
from tme.filters.cache import construction_cache
from tme.filters.ctf import _box_grid, _compute_electron_wavelength, _ctf_from_freq2
from tme.io.tilts import TiltGeometry

_GEOM = TiltGeometry((0.0,), tilt_axis="y", beam="z")


def _geom(angles):
    return TiltGeometry(angles, tilt_axis="y", beam="z")


class TestCTF:
    @pytest.mark.parametrize("compose", [False, True])
    def test_half_spectrum_crops_weights(self, compose):
        ctf = CTF(defocus=(29000, 30000), geometry=_geom((-20, 20)))
        evaluate = Compose([ctf]) if compose else ctf
        shape = (7, 8, 9)
        full = evaluate(shape=shape)
        half = evaluate(shape=shape, real=True)

        assert half["data"].shape == half["data_weights"].shape == (2, 7, 5)
        for key in ("data", "data_weights"):
            np.testing.assert_array_equal(half[key], full[key][..., :5])

    def test_astigmatism_breaks_radial_symmetry(self):
        kwargs = dict(defocus=(29000,), spacing=4.0, geometry=_GEOM)
        plain = CTF(**kwargs)(shape=(64, 64))["data"][0]
        astig = CTF(
            defocus_delta=(4000,), astigmatism_angle=np.radians(30.0), **kwargs
        )(shape=(64, 64))["data"][0]

        np.testing.assert_allclose(plain, plain.T, atol=1e-6)
        assert not np.allclose(astig, astig.T, atol=1e-6)

    def test_non_square_astigmatism_uses_physical_frequency(self):
        ctf = CTF(
            defocus=(29000,),
            defocus_delta=(4000,),
            astigmatism_angle=np.radians(30.0),
            spacing=4.0,
            geometry=_GEOM,
        )
        square = np.asarray(ctf(shape=(64, 64))["data"][0])
        narrow = np.asarray(ctf(shape=(64, 32))["data"][0])

        np.testing.assert_allclose(narrow, square[:, ::2], atol=1e-6)

    @pytest.mark.parametrize("mode", ["raw", "phase-flip", "wiener"])
    def test_correction_modes_preserve_amplitude(self, mode):
        ret = CTF(
            defocus=(30000,),
            spacing=4.0,
            correction_mode=mode,
            geometry=_GEOM,
        )(shape=(32, 32))

        assert "data_weights" in ret
        assert np.all(ret["data_weights"] >= 0)
        reference = CTF(
            defocus=(30000,),
            spacing=4.0,
            correction_mode="phase-flip",
            geometry=_GEOM,
        )(shape=(32, 32))
        np.testing.assert_allclose(
            ret["data_weights"], reference["data_weights"], rtol=1e-6
        )

    def test_phase_flip_matches_amplitude(self):
        ret = CTF(
            defocus=(30000,),
            spacing=4.0,
            correction_mode="phase-flip",
            geometry=_GEOM,
        )(shape=(32, 32))
        np.testing.assert_allclose(ret["data"], ret["data_weights"], rtol=1e-6)

    def test_retired_weighted_mode_rejected(self):
        with pytest.raises(ValueError):
            CTF(
                defocus=(30000,),
                spacing=4.0,
                correction_mode="phase-flip-weighted",
                geometry=_GEOM,
            )(shape=(32, 32))

    def test_defocus_handedness_negates_the_offset(self):
        # Warp's AreAnglesInverted amounts to an exact negation of the defocus offset
        # (Warp TiltSeries.cs, GetPositionInAllTilts).
        from tme.io.tilts import TiltGeometry

        angles = (-45.0, 0.0, 45.0)
        pos = (120.0, 0.0, 80.0)
        kw = dict(defocus=(30000,), spacing=2.0, correction_mode="raw")

        plain = CTF(geometry=_geom(angles), **kw)
        flipped = CTF(
            geometry=TiltGeometry(
                np.asarray(angles), tilt_axis="y", beam="z", defocus_handedness=-1.0
            ),
            **kw,
        )
        mirrored = tuple(-x for x in pos)
        np.testing.assert_allclose(
            flipped(shape=(32, 32, 32), centered_position=pos)["data"],
            plain(shape=(32, 32, 32), centered_position=mirrored)["data"],
            rtol=1e-6,
        )
        assert not np.allclose(
            flipped(shape=(32, 32, 32), centered_position=pos)["data"],
            plain(shape=(32, 32, 32), centered_position=pos)["data"],
        )

    def test_centered_defocus_handedness_invariant(self):
        from tme.io.tilts import TiltGeometry

        angles = (-45.0, 0.0, 45.0)
        kw = dict(defocus=(30000,), spacing=2.0, correction_mode="raw")
        plain = CTF(geometry=_geom(angles), **kw)(shape=(32, 32, 32))["data"]
        flipped = CTF(
            geometry=TiltGeometry(
                np.asarray(angles), tilt_axis="y", beam="z", defocus_handedness=-1.0
            ),
            **kw,
        )(shape=(32, 32, 32))["data"]
        np.testing.assert_array_equal(plain, flipped)

    def test_defocus_offset_shifts_the_zero_crossings(self):
        base = CTF(defocus=(30000,), spacing=4.0, geometry=_geom((30.0,)))
        plain = base(shape=(32, 32, 32))["data"]
        offset = base(shape=(32, 32, 32), centered_position=(0.0, 0.0, 500.0))["data"]
        assert not np.allclose(plain, offset)


class TestCTFReconstructed:
    def test_raw_mode_keeps_the_sign(self):
        raw = CTFReconstructed(defocus=30000, spacing=4.0, correction_mode="raw")(
            shape=(64, 64, 64)
        )["data"]
        flip = CTFReconstructed(
            defocus=30000, spacing=4.0, correction_mode="phase-flip"
        )(shape=(64, 64, 64))["data"]

        assert raw.min() < 0
        np.testing.assert_allclose(np.abs(raw), flip, rtol=1e-6)

    def test_unknown_correction_mode_raises(self):
        with pytest.raises(ValueError):
            CTFReconstructed(defocus=30000, correction_mode="nonsense")(shape=(8, 8))

    def test_reconstructed_ctf_position_invariant(self):
        ctf = CTFReconstructed(defocus=30000, spacing=4.0)
        shape = (32, 32, 32)

        base = ctf(shape=shape)["data"]
        for position in ((0.0, 0.0, 0.0), (0.0, 0.0, 5000.0), (-800.0, 0.0, 800.0)):
            np.testing.assert_array_equal(
                ctf(shape=shape, centered_position=position)["data"], base
            )


class TestCreateCTF:
    def test_electron_wavelength_at_300kv(self):
        assert abs(_compute_electron_wavelength(300e3) - 0.01969) < 1e-5

    def test_dc_term_matches_amplitude_contrast(self):
        for amplitude_contrast in (0.07, 0.2):
            ctf = CTFReconstructed(
                defocus=30000,
                spacing=4.0,
                amplitude_contrast=amplitude_contrast,
                correction_mode="raw",
            )(shape=(32, 32))["data"]
            assert abs(ctf[0, 0] - amplitude_contrast) < 1e-6

    def test_phase_shift_moves_the_dc_term(self):
        base = CTFReconstructed(defocus=30000, spacing=4.0, correction_mode="raw")(
            shape=(32, 32)
        )["data"]
        shifted = CTFReconstructed(
            defocus=30000,
            spacing=4.0,
            phase_shift=np.pi / 2,
            correction_mode="raw",
        )(shape=(32, 32))["data"]
        assert not np.isclose(base[0, 0], shifted[0, 0])

    def test_ctf_halves_compose_to_whole(self):
        shape, spacing = (48, 40), 4.0
        physics = {
            "defocus": 25000,
            "acceleration_voltage": 300,
            "spherical_aberration": 2.7e7,
            "phase_shift": 0.3,
            "amplitude_contrast": 0.07,
        }
        whole = CTFReconstructed(spacing=spacing, correction_mode="raw", **physics)(
            shape=shape
        )["data"]

        freq2 = _box_grid(shape, float(spacing))[0]
        wavelength = _compute_electron_wavelength(physics["acceleration_voltage"] * 1e3)
        halves = _ctf_from_freq2(
            freq2=freq2,
            defocus=physics["defocus"],
            wavelength=wavelength,
            aberration=physics["spherical_aberration"] * wavelength**2,
            phase_shift=physics["phase_shift"],
            amplitude_contrast=physics["amplitude_contrast"],
        )

        np.testing.assert_allclose(np.asarray(whole), np.asarray(halves), atol=1e-5)

    def test_higher_defocus_oscillates_faster(self):
        low = CTFReconstructed(defocus=10000, spacing=4.0, correction_mode="raw")(
            shape=(64,)
        )["data"]
        high = CTFReconstructed(defocus=40000, spacing=4.0, correction_mode="raw")(
            shape=(64,)
        )["data"]
        crossings = lambda x: int(  # noqa: E731
            np.sum(np.diff(np.sign(np.asarray(x))) != 0)
        )
        assert crossings(high) > crossings(low)


def _warp_euler(rot: float, tilt: float, psi: float) -> np.ndarray:
    """Warp ``Matrix3.cs`` ``Matrix3.Euler``, radians."""
    ca, cb, cg = np.cos(rot), np.cos(tilt), np.cos(psi)
    sa, sb, sg = np.sin(rot), np.sin(tilt), np.sin(psi)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array(
        [
            [cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
            [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
            [sc, ss, cb],
        ]
    )


def _warp_rotate_x(angle: float) -> np.ndarray:
    """Warp ``Matrix3.cs`` ``Matrix3.RotateX``, radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _warp_volume_to_image(
    angle: float, axis_angle: float, level_x: float, level_y: float
) -> np.ndarray:
    """
    Warp's volume-to-image matrix, degrees in.

    ``TiltSeries.cs`` ``GetPositionInAllTilts``.
    """
    return _warp_euler(
        0.0, np.radians(angle + level_y), np.radians(-axis_angle)
    ) @ _warp_rotate_x(np.radians(level_x))


def _warp_defocus_offset(geometry, angle, axis_angle, position) -> float:
    """Per-position defocus offset, Warp ``TiltSeries.cs`` ``GetPositionInAllTilts``."""
    matrix = _warp_volume_to_image(
        angle, axis_angle, geometry.level_x, geometry.level_y
    )
    # Warp's X, Y and Z are the sweep, tilt and beam axes of the array.
    centered = np.array(
        [
            position[geometry.sweep_axis],
            position[geometry.rotation_axis],
            position[geometry.beam_axis],
        ],
        dtype=np.float64,
    )
    return float((matrix @ centered)[2])


def _recorded_defoci(monkeypatch, ctf, shape, **kwargs) -> np.ndarray:
    """The seam takes no shape, so the shape test has to drive ``ctf``."""
    from tme.filters import ctf as ctf_module

    seen, real = [], ctf_module._tilt_defoci

    def spy(*args, **call_kwargs):
        out = real(*args, **call_kwargs)
        seen.append(np.asarray(out, dtype=np.float64))
        return out

    monkeypatch.setattr(ctf_module, "_tilt_defoci", spy)
    ctf(shape=shape, **kwargs)
    return seen[0]


# The float32 rotations cost about 5e-06 Angstrom, so 1e-3 still fails on a wrong term.
class TestDefocusOffsetAgainstWarp:
    ANGLES = (-60.0, -30.0, 0.0, 17.5, 45.0)
    POSITIONS = (
        (0.0, 0.0, 0.0),
        (120.0, -40.0, 80.0),
        (0.0, 90.0, 0.0),
        (0.0, 0.0, 55.0),
        (33.5, 12.25, -47.75),
        (-71.0, 64.0, 19.5),
    )

    @pytest.mark.parametrize("level_x", (0.0, 3.5, -7.25))
    @pytest.mark.parametrize("level_y", (0.0, 2.0, -4.5))
    @pytest.mark.parametrize("axis_angle", (0.0, 85.0, -12.0))
    @pytest.mark.parametrize("handedness", (1.0, -1.0))
    def test_defocus_offset_matches_warps_beam_row(
        self, monkeypatch, level_x, level_y, axis_angle, handedness
    ):
        spacing, defocus = 2.0, 30000.0
        geometry = TiltGeometry(
            np.asarray(self.ANGLES),
            tilt_axis="y",
            beam="z",
            axis_angle=np.full(len(self.ANGLES), axis_angle),
            level_x=level_x,
            level_y=level_y,
            defocus_handedness=handedness,
        )
        ctf = CTF(
            defocus=(defocus,),
            spacing=spacing,
            correction_mode="raw",
            geometry=geometry,
        )
        for position in self.POSITIONS:
            expected = defocus + spacing * handedness * np.array(
                [
                    _warp_defocus_offset(geometry, angle, axis_angle, position)
                    for angle in self.ANGLES
                ]
            )
            seen = _recorded_defoci(
                monkeypatch,
                ctf,
                (32, 32, 32),
                centered_position=position,
            )
            np.testing.assert_allclose(seen, expected, rtol=1e-7, atol=1e-3)

    def test_level_y_tilts_the_beam_row(self, monkeypatch):
        position = (100.0, 0.0, 50.0)
        kw = dict(
            defocus=(30000.0,),
            spacing=2.0,
            correction_mode="raw",
            geometry=None,
        )
        plain = TiltGeometry(np.asarray((0.0, 20.0)), tilt_axis="y", beam="z")
        levelled = TiltGeometry(
            np.asarray((0.0, 20.0)), tilt_axis="y", beam="z", level_y=5.0
        )
        shifted = TiltGeometry(np.asarray((5.0, 25.0)), tilt_axis="y", beam="z")

        args = dict(shape=(32, 32, 32), centered_position=position)
        seen_plain = _recorded_defoci(
            monkeypatch, CTF(**{**kw, "geometry": plain}), **args
        )
        seen_levelled = _recorded_defoci(
            monkeypatch, CTF(**{**kw, "geometry": levelled}), **args
        )
        seen_shifted = _recorded_defoci(
            monkeypatch, CTF(**{**kw, "geometry": shifted}), **args
        )
        np.testing.assert_allclose(seen_levelled, seen_shifted, rtol=1e-7, atol=1e-3)
        assert not np.allclose(seen_levelled, seen_plain)

    def test_defocus_offset_tilt_axis_invariant(self, monkeypatch):
        angles = (-40.0, 0.0, 25.0)
        position = (77.0, -33.0, 61.0)
        seen = []
        for axis_angle in (0.0, 30.0, -75.0, 180.0):
            geometry = TiltGeometry(
                np.asarray(angles),
                tilt_axis="y",
                beam="z",
                axis_angle=np.full(len(angles), axis_angle),
                level_x=4.0,
                level_y=-3.0,
            )
            seen.append(
                _recorded_defoci(
                    monkeypatch,
                    CTF(
                        defocus=(30000.0,),
                        spacing=2.0,
                        correction_mode="raw",
                        geometry=geometry,
                    ),
                    (32, 32, 32),
                    centered_position=position,
                )
            )
        for other in seen[1:]:
            np.testing.assert_allclose(seen[0], other, rtol=1e-7, atol=1e-3)

    def test_defocus_offset_ignores_grid_correction(self, monkeypatch):
        angles, position = (-45.0, 0.0, 35.0), (90.0, 25.0, -60.0)
        geometry = TiltGeometry(
            np.asarray(angles), tilt_axis="y", beam="z", level_x=5.0, level_y=-2.5
        )
        ctf = CTF(
            defocus=(30000.0,),
            spacing=2.0,
            correction_mode="raw",
            geometry=geometry,
        )
        expected = 30000.0 + 2.0 * np.array(
            [_warp_defocus_offset(geometry, angle, 0.0, position) for angle in angles]
        )
        for shape in ((32, 32, 32), (32, 32, 16), (16, 32, 48)):
            seen = _recorded_defoci(monkeypatch, ctf, shape, centered_position=position)
            np.testing.assert_allclose(seen, expected, rtol=1e-7, atol=1e-3)


def test_ctf_grids_cached_per_geometry(monkeypatch):
    import tme.filters.ctf as ctf_module
    from tme.io.tilts import TiltGeometry

    calls = []
    original = ctf_module.frequencies

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(ctf_module, "frequencies", counted)

    geometry = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    filt = ctf_module.CTF(defocus=(30000.0,), spacing=2.0, geometry=geometry)
    with construction_cache():
        first = filt(shape=(16, 16, 16), centered_position=(0.0, 0.0, 0.0))["data"]
        second = filt(shape=(16, 16, 16), centered_position=(0.0, 0.0, 6.0))["data"]

    assert len(calls) == 1
    assert not np.allclose(np.asarray(first), np.asarray(second))


@pytest.mark.parametrize("mode", ["raw", "phase-flip", "wiener"])
def test_ctf_grid_cache_safe_under_jit(mode):
    import jax

    import tme.filters.ctf as ctf_module
    from tme.io.tilts import TiltGeometry

    geometry = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    filt = ctf_module.CTF(
        defocus=(30000.0,), spacing=2.0, geometry=geometry, correction_mode=mode
    )

    with construction_cache():
        inside = jax.jit(lambda: jnp.asarray(filt(shape=(16, 16, 16))["data"]))()
        outside = filt(shape=(16, 16, 16))["data"]

    # float32 rounding of a CTF phase of a few hundred radians.
    assert np.allclose(np.asarray(inside), np.asarray(outside), rtol=0, atol=1e-4)


def test_ctf_classes_match_for_single_tilt():
    from tme.filters.ctf import CTF, CTFReconstructed
    from tme.io.tilts import TiltGeometry

    physics = dict(
        defocus=(30000.0,),
        spacing=2.0,
        acceleration_voltage=300,
        spherical_aberration=2.7e7,
        amplitude_contrast=0.07,
    )
    geometry = TiltGeometry(angles=(0.0,), tilt_axis="x", beam="z")

    tilt = CTF(geometry=geometry, **physics)(shape=(16, 16, 16))["data"]
    rec = CTFReconstructed(**physics)(shape=(16, 16))["data"]

    # The tilt grid is FP64 and the reconstructed one FP32, measured 1.51e-05 apart.
    assert np.allclose(np.asarray(tilt)[0], np.asarray(rec), atol=3e-5)


@pytest.mark.parametrize("mode", ["raw", "phase-flip", "wiener"])
@pytest.mark.parametrize("shape", [(16, 16, 16), (24, 16, 20)])
def test_reconstructed_ctf_requires_position_for_geometry(mode, shape):
    from tme.filters.ctf import CTFReconstructed
    from tme.io.tilts import TiltGeometry

    physics = dict(
        defocus=30000.0,
        spacing=2.0,
        defocus_delta=500.0,
        astigmatism_angle=0.3,
        correction_mode=mode,
    )
    geometry = TiltGeometry(angles=(0.0, 10.0), tilt_axis="y", beam="z")

    plain = CTFReconstructed(**physics)(shape=shape)["data"]
    with_geometry = CTFReconstructed(geometry=geometry, **physics)(shape=shape)["data"]

    np.testing.assert_array_equal(np.asarray(plain), np.asarray(with_geometry))


def test_reconstructed_ctf_accepts_single_value_tuples():
    physics = dict(
        defocus=30000.0,
        acceleration_voltage=300.0,
        spherical_aberration=2.7e7,
        amplitude_contrast=0.07,
        phase_shift=0.2,
        astigmatism_angle=0.3,
        defocus_delta=500.0,
    )
    shape = (16, 16)
    scalar = CTFReconstructed(**physics)(shape=shape)["data"]
    tuples = CTFReconstructed(**{k: (v,) for k, v in physics.items()})(shape=shape)[
        "data"
    ]
    np.testing.assert_array_equal(tuples, scalar)


@pytest.mark.parametrize("field", ["defocus", "acceleration_voltage", "defocus_delta"])
def test_reconstructed_ctf_rejects_multiple_values_without_geometry(field):
    physics = {"defocus": 30000.0, field: (0.0, 0.0)}
    with pytest.raises(ValueError):
        CTFReconstructed(**physics)(shape=(8, 8, 2))


@pytest.mark.parametrize("defocus", [(30000.0,), tuple(np.linspace(28000, 32000, 41))])
def test_particle_position_shifts_defocus(defocus):
    from tme.filters.ctf import _tilt_defoci

    geometry = TiltGeometry(angles=np.linspace(-60, 60, 41), tilt_axis="x", beam="z")
    filt = CTFReconstructed(defocus=defocus, spacing=10.73, geometry=geometry)
    position = (0.0, 0.0, 100.0)
    shape = (32, 32, 32)

    at_centre = filt(shape=shape)["data"]
    offset = filt(shape=shape, centered_position=position)["data"]
    assert not np.allclose(at_centre, offset)

    at_mean = CTFReconstructed(defocus=30000.0, spacing=10.73)(shape=shape)["data"]
    np.testing.assert_allclose(at_centre, at_mean, atol=1e-6)

    want = _tilt_defoci(geometry, defocus, 10.73, centered_position=position).mean()
    direct = CTFReconstructed(defocus=float(want), spacing=10.73)(shape=shape)["data"]
    np.testing.assert_allclose(offset, direct, atol=1e-6)


class TestOneProgram:
    @pytest.mark.parametrize("mode", ["raw", "phase-flip", "wiener"])
    @pytest.mark.parametrize("astigmatic", [False, True])
    def test_program_matches_explicit_evaluation(self, mode, astigmatic):
        from tme.filters.ctf import _ctf_stack

        rng = np.random.default_rng(0)
        freq2 = rng.random((3, 16, 9), dtype=np.float32) * 0.01
        angular = rng.random((16, 9), dtype=np.float32) * np.pi if astigmatic else None
        noise = rng.random((16, 9), dtype=np.float32) if mode == "wiener" else None

        def per_tilt(values):
            return jnp.asarray(values, jnp.float32).reshape(3, 1, 1)

        terms = dict(
            defocus=per_tilt([30000.0, 31000.0, 32000.0]),
            delta=per_tilt([500.0, 600.0, 700.0]) if astigmatic else None,
            astigmatism_angle=per_tilt([0.3, 0.4, 0.5]) if astigmatic else None,
            wavelength=per_tilt([0.0197] * 3),
            spherical_aberration=per_tilt([2.7e7] * 3),
            phase_shift=per_tilt([0.0, 0.1, 0.2]),
            amplitude_contrast=per_tilt([0.07] * 3),
        )

        defocus = terms["defocus"]
        if astigmatic:
            defocus = defocus + terms["delta"] * jnp.cos(
                2 * (jnp.asarray(angular) - terms["astigmatism_angle"])
            )
        raw = _ctf_from_freq2(
            jnp.asarray(freq2),
            defocus,
            terms["wavelength"],
            terms["spherical_aberration"] * terms["wavelength"] ** 2,
            terms["phase_shift"],
            terms["amplitude_contrast"],
        )
        expected = {"raw": raw, "phase-flip": jnp.abs(raw)}.get(mode)
        if mode == "wiener":
            expected = jnp.divide(raw, jnp.square(raw) + jnp.asarray(noise) + 1e-10)

        stack, weights = _ctf_stack(
            freq2, angular, noise, **terms, correction_mode=mode, with_weights=True
        )
        # Fused multiply-adds inside the program move chi by an ulp.
        np.testing.assert_allclose(
            np.asarray(stack), np.asarray(expected), rtol=1e-4, atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(weights), np.abs(np.asarray(raw)), rtol=1e-4, atol=1e-5
        )


def _plane_by_role(axes, angle):
    from tme.cli._common import geometry_from_wedge_axes

    geometry = geometry_from_wedge_axes(axes, np.array([0.0, 30.0]))
    ctf = CTF(
        geometry=geometry,
        defocus=20000.0,
        defocus_delta=3000.0,
        astigmatism_angle=np.radians(angle),
        spacing=4.0,
        correction_mode="raw",
    )
    plane = np.asarray(ctf(shape=(16,) * 3)["data"])[0]
    low = min(i for i in range(3) if i != geometry.beam_axis)
    return plane if geometry.sweep_axis == low else plane.T


@pytest.mark.parametrize("axes", [(2, 0), (2, 1), (1, 0), (1, 2), (0, 1), (0, 2)])
def test_astigmatism_follows_the_wedge_axes(axes):
    reference, got = _plane_by_role((2, 0), 20.0), _plane_by_role(axes, 20.0)
    # The Nyquist row and column carry no sign, so they may differ.
    inside = np.ones(got.shape, bool)
    inside[8, :] = inside[:, 8] = False
    np.testing.assert_allclose(got[inside], reference[inside], atol=1e-5)


@pytest.mark.parametrize("tilt_axis,beam", [("y", "z"), ("x", "z"), ("z", "y")])
def test_astigmatism_is_the_same_in_every_tilt(tilt_axis, beam):
    geometry = TiltGeometry(np.array([0.0, 60.0]), tilt_axis=tilt_axis, beam=beam)
    stack = CTF(
        defocus=20000,
        defocus_delta=1500,
        astigmatism_angle=0.4,
        spacing=2,
        correction_mode="raw",
        geometry=geometry,
    )(shape=(40, 24, 20))["data"]
    np.testing.assert_array_equal(np.asarray(stack)[0], np.asarray(stack)[1])


def test_astigmatism_angle_runs_from_sweep_to_tilt_axis():
    angular = _box_grid((40, 24), 1.0, axes=(1, 0))[1]
    assert angular[3, 5] == pytest.approx(np.arctan2(3 / 40, 5 / 24))


def test_2d_astigmatism_follows_the_tilt_axis():
    ctf = dict(
        defocus=20000,
        defocus_delta=1500,
        astigmatism_angle=0.4,
        spacing=2,
        correction_mode="raw",
    )
    y = CTF(geometry=TiltGeometry([0.0], tilt_axis="y"), **ctf)(shape=(24, 24))
    x = CTF(geometry=TiltGeometry([0.0], tilt_axis="x"), **ctf)(shape=(24, 24))
    np.testing.assert_allclose(
        np.asarray(x["data"])[0], np.asarray(y["data"])[0].T, atol=1e-6
    )


@pytest.mark.parametrize(
    "tilt_axis,beam", [("y", "z"), ("x", "z"), ("z", "y"), ("y", "x")]
)
def test_reconstructed_astigmatism_matches_the_tilt_plane(tilt_axis, beam):
    geometry = TiltGeometry(np.array([0.0]), tilt_axis=tilt_axis, beam=beam)
    ctf = dict(
        defocus=20000,
        defocus_delta=1500,
        astigmatism_angle=0.4,
        spacing=2,
        correction_mode="raw",
        geometry=geometry,
    )
    shape = (24, 24, 24)
    plane = np.asarray(CTF(**ctf)(shape=shape)["data"])[0]
    volume = np.asarray(CTFReconstructed(**ctf)(shape=shape)["data"])
    central = np.take(volume, 0, axis=geometry.beam_axis)
    np.testing.assert_allclose(central, plane, atol=1e-5)
