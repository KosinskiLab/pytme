import mrcfile
import numpy as np
import pytest

from tme.cli._common import geometry_from_wedge_axes
from tme.cli.validate import fit_wedge
from tme.filters.whitening import _sampling_weight

SHAPE = (96, 96, 96)
ASYMMETRIC = np.arange(-60.0, 31.0, 3.0)


def _wedged_noise(angles, wedge_axes=(2, 0)):
    noise = np.random.default_rng(0).standard_normal(SHAPE).astype(np.float32)
    wedge = _sampling_weight(SHAPE, geometry_from_wedge_axes(wedge_axes, angles))
    return np.fft.irfftn(np.fft.rfftn(noise) * wedge, s=SHAPE, axes=(0, 1, 2)).astype(
        np.float32
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_sign_follows_the_angles(sign):
    data = _wedged_noise(sign * ASYMMETRIC)
    assert fit_wedge(data, ASYMMETRIC, patch_size=32)[1] == sign


@pytest.mark.parametrize("axes", [(2, 0), (2, 1), (1, 0), (0, 2)])
def test_axes_are_recovered(axes):
    data = _wedged_noise(ASYMMETRIC, wedge_axes=axes)
    found, sign, _ = fit_wedge(data, ASYMMETRIC, patch_size=32)
    assert (found, sign) == (axes, 1)


def test_no_wedge_is_undecided():
    data = np.random.default_rng(1).standard_normal(SHAPE).astype(np.float32)
    assert fit_wedge(data, ASYMMETRIC, patch_size=32)[1] == 0


def test_symmetric_range_is_undecided():
    angles = np.arange(-60.0, 61.0, 3.0)
    assert fit_wedge(_wedged_noise(angles), angles, patch_size=32)[1] == 0


def test_cli_runs(tmp_path, pytme):
    target = tmp_path / "tomo.mrc"
    with mrcfile.new(str(target)) as handle:
        handle.set_data(_wedged_noise(ASYMMETRIC))
    angles = tmp_path / "angles.txt"
    np.savetxt(angles, ASYMMETRIC, fmt="%.2f", header="fields: angle")

    result = pytme(
        "utils",
        "check-wedge",
        "-m",
        str(target),
        "--tilt-file",
        str(angles),
        "--patch-size",
        "32",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
