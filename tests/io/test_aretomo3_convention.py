"""
Tests the CTF and tilt conventions against AreTomo3.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tme.filters.ctf import CTFReconstructed, _compute_electron_wavelength, _tilt_defoci
from tme.io import TiltSeries
from tme.io.tilts import TiltGeometry
from tme.io.tilts_formats import _ctf_columns

_FIXTURE = Path(__file__).parent.parent / "data/conventions/aretomo3_reference.json"

pytestmark = pytest.mark.skipif(
    not _FIXTURE.exists(), reason="AreTomo3 reference values not generated"
)


@pytest.fixture(scope="module")
def reference():
    return json.loads(_FIXTURE.read_text())


def test_electron_wavelength_matches_aretomo3_rounding(reference):
    for case in reference["ctf_param"]["setup"]:
        volts = case["kv"] * 1e3
        theirs = case["m_fWavelength"] * case["pixel_size"]
        mine = _compute_electron_wavelength(volts)
        warp = 12.2643247 / np.sqrt(volts * (1.0 + volts * 0.978466e-6))

        assert mine == pytest.approx(warp, rel=1e-5), case["kv"]
        assert mine == pytest.approx(theirs, rel=6e-4), case["kv"]
        assert abs(mine - theirs) / theirs > 1e-4, (
            "AreTomo3's rounded constant used to differ from pytme's "
            "wavelength; if this now agrees the fixture or the formula changed"
        )


def _voltage_matching(wavelength: float) -> float:
    """Voltage in kV whose pytme wavelength is ``wavelength``."""
    from scipy.optimize import brentq

    return brentq(
        lambda kv: _compute_electron_wavelength(kv * 1e3) - wavelength,
        1.0,
        2000.0,
        xtol=1e-12,
    )


def test_astigmatism_is_half_the_defocus_difference(reference):
    for case in reference["ctf_param"]["defocus"]:
        px = case["pixel_size"]
        d_max = case["GetDefocusMax_pixel"] * px
        d_min = case["GetDefocusMin_pixel"] * px
        ctf = _ctf_columns({"defocus_1": [d_max], "defocus_2": [d_min]})
        mean, delta = ctf["defocus"], ctf["defocus_delta"]
        assert mean[0] == pytest.approx(case["GetDfMean_angstrom"], rel=1e-6, abs=1e-9)
        assert delta[0] == pytest.approx(
            case["GetDfSigma_angstrom"], rel=1e-6, abs=1e-9
        )


def _pytme_ctf_1d(case, freqs, n: int = 200):
    """pytme's CTF sampled at AreTomo3's frequencies, in cycles per pixel."""
    px = case["pixel_size"]
    curve = np.asarray(
        CTFReconstructed(
            defocus=0.5 * (case["defocus_min_angstrom"] + case["defocus_max_angstrom"]),
            acceleration_voltage=_voltage_matching(case["m_fWavelength"] * px),
            spherical_aberration=case["cs_mm"] * 1e7,
            amplitude_contrast=case["amp_contrast"],
            phase_shift=case["m_fExtPhase"],
            defocus_delta=0,
            spacing=px,
            correction_mode="raw",
        )(shape=(n,))["data"]
    )
    index = np.rint(np.asarray(freqs) * n).astype(int)
    assert np.allclose(index / n, freqs, atol=0.5 / n), "frequency off the grid"
    return curve[index]


def test_ctf_matches_aretomo3_with_reversed_sign(reference):
    checked = 0
    for case in reference["ctf_theory"]["cases"]:
        if case["defocus_min_angstrom"] != case["defocus_max_angstrom"]:
            continue
        points = [e for e in case["evaluate"] if e["azimuth"] == 0]
        freqs = [e["freq"] for e in points]
        mine = _pytme_ctf_1d(case, freqs)
        theirs = np.array([e["ctf"] for e in points])
        np.testing.assert_allclose(mine, -theirs, atol=1e-4)
        checked += 1
    assert checked >= 3, "no isotropic cases in the fixture"


def test_ctf_zero_crossings_agree(reference):
    n = 20000
    checked = 0
    for case in reference["ctf_theory"]["cases"]:
        if case["defocus_min_angstrom"] != case["defocus_max_angstrom"]:
            continue
        zeros = sorted(
            z["freq"]
            for z in case["nth_zero"]
            if z["azimuth"] == 0 and 0.0 < z["freq"] < 0.5
        )
        for index, freq in enumerate(zeros):
            neighbours = [abs(freq - o) for o in zeros if o != freq]
            if not neighbours:
                continue
            delta = 0.25 * min(neighbours)
            low, high = freq - delta, freq + delta
            if low <= 0 or high >= 0.5:
                continue
            values = _pytme_ctf_1d(case, [low, high], n=n)
            assert values[0] * values[1] < 0, (
                f"pytme has no zero within {delta:.5f} of AreTomo3's "
                f"zero {index + 1} at {freq:.6f}",
                case["kv"],
                values,
            )
            checked += 1
    assert checked >= 10, f"only {checked} zeros bracketed"


@pytest.mark.parametrize("azimuth_index", [0, 2])
def test_astigmatism_axis_and_half_delta(reference, azimuth_index):
    n = 200
    for case in reference["ctf_theory"]["cases"]:
        if case["defocus_min_angstrom"] == case["defocus_max_angstrom"]:
            continue
        px = case["pixel_size"]
        grid = np.asarray(
            CTFReconstructed(
                defocus=0.5
                * (case["defocus_min_angstrom"] + case["defocus_max_angstrom"]),
                defocus_delta=0.5
                * (case["defocus_max_angstrom"] - case["defocus_min_angstrom"]),
                astigmatism_angle=case["ast_azimuth"],
                acceleration_voltage=_voltage_matching(case["m_fWavelength"] * px),
                spherical_aberration=case["cs_mm"] * 1e7,
                amplitude_contrast=case["amp_contrast"],
                phase_shift=case["m_fExtPhase"],
                spacing=px,
                correction_mode="raw",
            )(shape=(n, n))["data"]
        )
        azimuth = [0.0, None, np.pi / 2][azimuth_index]
        points = [e for e in case["evaluate"] if abs(e["azimuth"] - azimuth) < 1e-6]
        for point in points:
            index = int(round(point["freq"] * n))
            mine = grid[index, 0] if azimuth_index == 0 else grid[0, index]
            assert mine == pytest.approx(-point["ctf"], abs=2e-4), (
                case["ast_azimuth"],
                point,
            )


def test_astigmatism_rotates_in_the_same_direction(reference):
    n, checked = 128, 0
    quarter = np.pi / 4
    for case in reference["ctf_theory"]["cases"]:
        delta = 0.5 * (case["defocus_max_angstrom"] - case["defocus_min_angstrom"])
        psi = case["ast_azimuth"]
        # A vanishing sin(2 psi) makes the two conventions indistinguishable.
        if delta == 0 or abs(np.sin(2 * psi)) < 0.1:
            continue
        px = case["pixel_size"]
        diagonal = [
            e for e in case["calc_defocus"] if abs(e["azimuth"] - quarter) < 1e-6
        ]
        assert diagonal, "fixture no longer carries the diagonal azimuth"
        theirs = diagonal[0]["defocus_pixel"] * px

        shared = dict(
            acceleration_voltage=_voltage_matching(case["m_fWavelength"] * px),
            spherical_aberration=case["cs_mm"] * 1e7,
            amplitude_contrast=case["amp_contrast"],
            phase_shift=case["m_fExtPhase"],
            spacing=px,
            correction_mode="raw",
        )
        astigmatic = np.asarray(
            CTFReconstructed(
                defocus=0.5
                * (case["defocus_min_angstrom"] + case["defocus_max_angstrom"]),
                defocus_delta=delta,
                astigmatism_angle=psi,
                **shared,
            )(shape=(n, n))["data"]
        )
        isotropic = np.asarray(
            CTFReconstructed(defocus=theirs, defocus_delta=0, **shared)(shape=(n, n))[
                "data"
            ]
        )

        index = np.arange(4, n // 3)
        np.testing.assert_allclose(
            astigmatic[index, index], isotropic[index, index], atol=1e-4
        )
        checked += 1
    assert checked >= 3, f"only {checked} cases could discriminate the sign"


def test_tilt_defocus_matches_aretomo3s_correction(reference, tmp_path):
    ctf = tmp_path / "ts_CTF.txt"
    ctf.write_text(
        "# Columns: #1 micrograph number; ...\n1  20000.0  20000.0  0.0  0.0  0.1  5.0  1\n"
    )
    hand = TiltSeries.from_file(str(ctf)).geometry.defocus_handedness

    data = reference["tilt_induced_z"]
    checked = 0
    for e in data["entries"]:
        if e["tilt0"] != 0 or e["beta0"] != 0 or (e["dx"] == 0 and e["dy"] == 0):
            continue

        # GCorrPatchShift.cu samples raw = R(axis) @ aligned, so the aligned X is
        # the CTiltInducedZ fRotX, and a midplane particle projects to X = x cos t.
        axis, tilt = np.radians(e["tilt_axis"]), np.radians(e["tilt"])
        x = (e["dx"] * np.cos(axis) + e["dy"] * np.sin(axis)) / np.cos(tilt)
        y = -e["dx"] * np.sin(axis) + e["dy"] * np.cos(axis)

        geometry = TiltGeometry([e["tilt"]], defocus_handedness=hand)
        mine = _tilt_defoci(geometry, (data["cent_df"],), data["pix_size"], (x, y, 0.0))
        # AreTomo3 corrects with the +1 estimation gradient whatever it fitted.
        assert float(mine[0]) == pytest.approx(e["tile_df_handedness_plus"], abs=0.05)
        checked += 1
    assert checked > 100
