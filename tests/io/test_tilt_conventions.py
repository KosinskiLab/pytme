"""
Tests the tilt geometry against Warp's arithmetic, transcribed from its source.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.io.tilts import TiltGeometry


def _rotate_x(a: float) -> np.ndarray:
    """Warp ``Matrix3.cs`` ``Matrix3.RotateX``, row-major."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _euler(rot: float, tilt: float, psi: float) -> np.ndarray:
    """Warp ``Matrix3.cs`` ``Matrix3.Euler``, row-major."""
    ca, sa = np.cos(rot), np.sin(rot)
    cb, sb = np.cos(tilt), np.sin(tilt)
    cg, sg = np.cos(psi), np.sin(psi)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array(
        [
            [cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
            [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
            [sc, ss, cb],
        ],
        dtype=np.float64,
    )


def _warp_volume_to_image(
    angle: float, axis_angle: float = 0.0, level_x: float = 0.0, level_y: float = 0.0
) -> np.ndarray:
    """Warp's tilt matrix, ``TiltSeries.cs`` ``GetPositionInAllTilts``."""
    return _euler(
        0.0, np.radians(angle + level_y), np.radians(-axis_angle)
    ) @ _rotate_x(np.radians(level_x))


LEVELS = [0.0, 7.0, -12.5, 25.0]
TILTS = [-60.0, -33.0, 0.0, 21.0, 55.0]


@pytest.mark.parametrize("level_x", LEVELS)
@pytest.mark.parametrize("level_y", [0.0, 3.0, -4.5])
def test_rotations_match_transposed_warp_matrix(level_x, level_y):
    angles = np.array(TILTS)
    geom = TiltGeometry(
        angles, tilt_axis="y", beam="z", level_x=level_x, level_y=level_y
    )
    expected = np.stack(
        [_warp_volume_to_image(a, level_x=level_x, level_y=level_y).T for a in TILTS]
    )
    np.testing.assert_allclose(geom.rotations(), expected, atol=1e-6)


def test_level_x_multiplies_on_the_left():
    from tme.io.tilts import _rot_about_axis

    level_x = 25.0
    geometry = TiltGeometry(np.array([40.0]))
    leveled = geometry.replace(level_x=level_x)
    sense = geometry.sweep_sense
    expected = _rot_about_axis(0, -sense * level_x) @ geometry.rotations()[0]
    np.testing.assert_allclose(leveled.rotations()[0], expected, atol=1e-6)


def _sense(geometry):
    return geometry.sweep_sense


@pytest.mark.parametrize("axes", [(2, 0), (1, 0), (0, 2), (2, 1), (0, 1), (1, 2)])
def test_beam_sweep_matches_axis_flag(axes):
    from tme.cli._common import geometry_from_wedge_axes

    angles = np.linspace(-60.0, 15.0, 26)
    geometry = geometry_from_wedge_axes(axes, angles)
    beam = np.zeros(3)
    beam[geometry.beam_axis] = 1.0
    sweep = np.zeros(3)
    sweep[geometry.sweep_axis] = 1.0

    positive = geometry.rotations()[-1] @ beam
    assert float(positive @ sweep) > 0, (
        f"--wedge-axes {axes[0]},{axes[1]} sweeps toward -{geometry.sweep_axis} "
        f"(sense {_sense(geometry):+.0f})"
    )


def test_axis_pairings_match_relabelled_default():
    from tme.cli._common import geometry_from_wedge_axes
    from tme.filters.wedge import _wedge_plane

    angles, shape = np.linspace(-60.0, 15.0, 26), (48, 48, 48)
    reference = geometry_from_wedge_axes((2, 0), angles)
    ref = np.broadcast_to(_wedge_plane(shape, reference), shape).astype(bool)

    for axes in [(1, 0), (0, 2), (2, 1), (0, 1), (1, 2)]:
        geometry = geometry_from_wedge_axes(axes, angles)
        perm = [0, 0, 0]
        perm[geometry.beam_axis] = 2
        perm[geometry.sweep_axis] = 0
        perm[geometry.rotation_axis] = 1
        own = np.broadcast_to(_wedge_plane(shape, geometry), shape).astype(bool)
        agreement = np.mean(np.transpose(ref, perm) == own)
        assert agreement > 0.99, f"{axes} agrees only {agreement:.4f}"


def test_defocus_offset_axis_relabelling():
    from tme.cli._common import geometry_from_wedge_axes
    from tme.filters.ctf import CTF

    angles, shape = np.linspace(-60.0, 15.0, 11), (32, 32, 32)

    def filtered(axes, mirror=False):
        geometry = geometry_from_wedge_axes(axes, angles)
        # The same physical point in each pairing's labels.
        position = [0.0, 0.0, 0.0]
        position[geometry.beam_axis] = -37.0 if not mirror else 37.0
        position[geometry.sweep_axis] = 21.0
        position[geometry.rotation_axis] = 13.0
        ctf = CTF(
            defocus=(30000.0,) * angles.size,
            geometry=geometry,
            spacing=4.0,
        )
        return np.asarray(
            ctf(
                shape=shape,
                real=False,
                centered_position=tuple(position),
            )["data"]
        )

    reference = filtered((2, 0))
    for axes in [(1, 0), (0, 2), (2, 1), (0, 1), (1, 2)]:
        spread = float(np.abs(filtered(axes) - reference).max())
        assert spread < 1e-4, f"{axes} disagrees by {spread:.2e}"

    assert float(np.abs(filtered((2, 0), mirror=True) - reference).max()) > 0.1
