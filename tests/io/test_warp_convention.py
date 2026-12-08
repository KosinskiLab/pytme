"""
Tests the rotation, defocus and CTF conventions against Warp.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tme.filters.ctf import _box_grid, _compute_electron_wavelength, _ctf_from_freq2
from tme.filters.utils import frequencies
from tme.io.tilts import TiltGeometry, _rot_about_axis

_FIXTURE = Path(__file__).parent.parent / "data/conventions/warp_reference.json"

pytestmark = pytest.mark.skipif(
    not _FIXTURE.exists(), reason="Warp reference values not generated"
)

# Warp builds its matrices in float32.
_ATOL = 2e-6


@pytest.fixture(scope="module")
def reference():
    return json.loads(_FIXTURE.read_text())


def _matrix(flat):
    """Fixture matrices are row-major."""
    return np.asarray(flat, dtype=np.float64).reshape(3, 3)


def test_elementary_rotations_match(reference):
    for entry in reference["rotate"]["entries"]:
        angle = entry["angle_deg"]
        for axis, name in enumerate(("RotateX", "RotateY", "RotateZ")):
            np.testing.assert_allclose(
                _rot_about_axis(axis, angle),
                _matrix(entry[name]),
                atol=_ATOL,
                err_msg=f"{name}({angle})",
            )


def test_warps_matvec_contracts_rows(reference):
    for entry in reference["matvec"]["entries"]:
        got = _matrix(entry["matrix"]) @ np.asarray(entry["vector"], dtype=np.float64)
        np.testing.assert_allclose(got, entry["result"], atol=_ATOL)


def test_euler_decomposition(reference):
    for entry in reference["euler"]["entries"]:
        expected = (
            _rot_about_axis(2, -entry["psi_deg"])
            @ _rot_about_axis(1, -entry["tilt_deg"])
            @ _rot_about_axis(2, -entry["rot_deg"])
        )
        np.testing.assert_allclose(
            _matrix(entry["matrix"]),
            expected,
            atol=1e-5,
            err_msg=str((entry["rot_deg"], entry["tilt_deg"], entry["psi_deg"])),
        )


def _geometry(entry, **kwargs):
    return TiltGeometry(
        np.array([entry["angle_deg"]], dtype=np.float64),
        tilt_axis="y",
        beam="z",
        level_x=entry["level_x_deg"],
        level_y=entry["level_y_deg"],
        **kwargs,
    )


def test_rotations_match_transposed_warp_matrix(reference):
    checked = 0
    for entry in reference["tilt_matrix"]["entries"]:
        if entry["axis_angle_deg"] != 0:
            continue
        got = _geometry(entry).rotations()[0]
        np.testing.assert_allclose(
            got,
            _matrix(entry["matrix"]).T,
            atol=1e-5,
            err_msg=str(entry),
        )
        checked += 1
    assert checked >= 60, f"only {checked} zero-axis-angle entries"


def _pytme_defocus_um(entry, position, handedness, base_um):
    from tme.filters.ctf import _tilt_defoci

    geometry = _geometry(entry, defocus_handedness=handedness)
    defoci = _tilt_defoci(
        geometry,
        (base_um * 1e4,),
        1.0,
        centered_position=tuple(float(x) for x in position),
    )
    return float(defoci[0]) * 1e-4


@pytest.mark.parametrize("flipped", [False, True])
def test_per_position_defocus_matches_warp(reference, flipped):
    section = reference["tilt_matrix_flipped" if flipped else "tilt_matrix"]
    positions = section["positions_centered_angstrom"]
    base = section["base_defocus_um"]
    key = "transformed_flipped" if flipped else "transformed"
    handedness = -1.0 if flipped else 1.0

    checked = 0
    for entry in section["entries"]:
        if entry["axis_angle_deg"] != 0:
            continue
        for position, transformed in zip(positions, entry[key]):
            theirs = base + 1e-4 * transformed[2]
            mine = _pytme_defocus_um(entry, position, handedness, base)
            assert mine == pytest.approx(theirs, abs=2e-6), (entry, position)
            checked += 1
    assert checked >= 300, f"only {checked} comparisons"


def test_xml_converts_warp_ctf_units(reference, tmp_path):
    from tme.io.tilts_formats import _ctf_from_xml

    path = tmp_path / "ctf.xml"
    for entry in reference["ctf_units"]["entries"]:
        params, struct = entry["params"], entry["struct"]
        nodes = "".join(
            f'<Param Name="{name}" Value="{value}" />' for name, value in params.items()
        )
        path.write_text(f"<TiltSeries><CTF>{nodes}</CTF></TiltSeries>")
        got = _ctf_from_xml(str(path))

        # Warp's struct is negative underfocus in metres, the lean halves the delta.
        want = {
            "defocus": -struct["Defocus"] * 1e10,
            "defocus_delta": -struct["DefocusDelta"] * 0.5e10,
            "astigmatism_angle": np.degrees(struct["AstigmatismAngle"]),
            "phase_shift": np.degrees(struct["PhaseShift"]),
            "spherical_aberration": struct["Cs"] * 1e10,
            "acceleration_voltage": struct["Voltage"] * 1e-3,
            "amplitude_contrast": struct["Amplitude"],
        }
        for name, value in want.items():
            assert got[name] == pytest.approx(value, rel=1e-6, abs=1e-6), (name, params)


# Warp's Get1D applies Scale and exp(Bfactor / 4 * k^2), with Bfactor = -4 * Dose
# on series. pytme implements the exp(-Dose k^2) factor as part of the Wedge filter.
def _is_comparable(params):
    return params["Bfactor"] == 0 and params["Scale"] == 1


def _physics(params, freq2, defocus):
    """:func:`_ctf_from_freq2` on given squared frequencies, independent of the grid."""
    wavelength = _compute_electron_wavelength(params["Voltage"] * 1e3)
    return np.asarray(
        _ctf_from_freq2(
            freq2=freq2,
            defocus=defocus,
            wavelength=wavelength,
            aberration=params["Cs"] * 1e7 * wavelength**2,
            phase_shift=np.radians(params["PhaseShift"] * 180.0),
            amplitude_contrast=params["Amplitude"],
        )
    )


def test_ctf_1d_matches_warp(reference):
    width, checked = reference["ctf_1d"]["width"], 0
    for entry in reference["ctf_1d"]["entries"]:
        params = entry["params"]
        if params["DefocusDelta"] != 0 or not _is_comparable(params):
            continue
        mine = _physics(
            params,
            np.square(np.arange(width, dtype=np.float64) * entry["ny"]),
            params["Defocus"] * 1e4,
        )
        np.testing.assert_allclose(
            mine, entry["values"], atol=1e-4, err_msg=str(params)
        )
        checked += 1
    assert checked >= 10, f"only {checked} comparable 1D cases"


def test_ctf_2d_matches_warp_coordinates(reference):
    checked = 0
    for entry in reference["ctf_2d"]["entries"]:
        params = entry["params"]
        if not _is_comparable(params):
            continue
        for name in ("axis_x", "axis_y", "diagonal_45"):
            rows = np.asarray(entry[name], dtype=np.float64)
            radius, angle, theirs = rows[:, 0], rows[:, 1], rows[:, 2]
            defocus = params["Defocus"] * 1e4 + (
                params["DefocusDelta"]
                * 1e4
                * 0.5
                * np.cos(2 * (angle - np.radians(params["DefocusAngle"])))
            )
            mine = _physics(params, np.square(radius / params["PixelSize"]), defocus)
            np.testing.assert_allclose(
                mine, theirs, atol=5e-4, err_msg=f"{name} {params}"
            )
        checked += 1
    assert checked >= 8, f"only {checked} comparable 2D cases"


def test_ctf_ks_match(reference):
    for entry in reference["ctf_1d"]["entries"]:
        params, ks = entry["params"], entry["ks"]
        lam = _compute_electron_wavelength(params["Voltage"] * 1e3)
        assert np.pi * lam == pytest.approx(ks["K1"], rel=1e-6)
        assert 0.5 * np.pi * params["Cs"] * 1e7 * lam**3 == pytest.approx(
            ks["K2"], rel=1e-3
        )
        w = params["Amplitude"]
        assert np.sqrt(1 - w * w) == pytest.approx(ks["K3"], rel=1e-6)


def test_ctf_2d_astigmatism_matches_warp(reference):
    size = reference["ctf_2d"]["size"]
    half = reference["ctf_2d"]["half_width"]
    checked = 0
    for entry in reference["ctf_2d"]["entries"]:
        params = entry["params"]
        if not _is_comparable(params):
            continue
        px = params["PixelSize"]
        shape = (size, size)
        # Taken directly so only the grid is exercised.
        freq2 = _box_grid(shape, float(px))[0]
        sparse = frequencies(shape=shape, spacing=None)
        angular = np.arctan2(sparse[1], sparse[0])
        defocus = params["Defocus"] * 1e4 + (
            params["DefocusDelta"]
            * 1e4
            * 0.5
            * np.cos(2 * (angular - np.radians(params["DefocusAngle"])))
        )
        grid = _physics(params, freq2, defocus)
        theirs = np.asarray(entry["values"], dtype=np.float64).reshape(size, half)
        # Warp indexes [y][x] where pytme's axis 0 is x, hence the transpose.
        interior = np.ones((half, size), dtype=bool)
        interior[half - 1, :] = False
        interior[:, size // 2] = False
        np.testing.assert_allclose(
            grid[:half, :][interior],
            theirs.T[interior],
            atol=5e-4,
            err_msg=str(params),
        )
        checked += 1
    assert checked >= 8, f"only {checked} comparable 2D cases"


def test_grids_differ_only_at_nyquist(reference):
    size, half = reference["ctf_2d"]["size"], reference["ctf_2d"]["half_width"]

    warp_angle = np.asarray(reference["ctf_2d"]["coords_angle"]).reshape(size, half).T
    sparse = frequencies(shape=(size, size), spacing=None)
    mine = (np.arctan2(sparse[1], sparse[0]) * np.ones((size, size)))[:half, :]

    differs = np.abs(warp_angle - mine) > 1e-6
    expected = np.zeros_like(differs)
    expected[half - 1, :] = True
    expected[:, size // 2] = True
    np.testing.assert_array_equal(differs, expected)

    # The radius, which a non-astigmatic CTF depends on, agrees everywhere.
    warp_r = np.asarray(reference["ctf_2d"]["coords_r"]).reshape(size, half).T
    mine_r = (
        np.sqrt((sparse[0] / size) ** 2 + (sparse[1] / size) ** 2)
        * np.ones((size, size))
    )[:half, :]
    np.testing.assert_allclose(mine_r, warp_r, atol=1e-7)
