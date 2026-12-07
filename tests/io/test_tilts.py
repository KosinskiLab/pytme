"""
Tests for tilt geometries and tilt series files.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import dataclasses
import os
import re
import tempfile
import warnings

import numpy as np
import pytest

from tme.io.tilts import (
    AXES,
    TiltGeometry,
    TiltSeries,
    _rot_about_axis,
)


def _write(directory, name, text):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


ANGLES = [-60.0, -30.0, 0.0, 30.0, 60.0]


@pytest.mark.parametrize("name,index", list(AXES.items()))
def test_rotations_match_the_gridding_rotation(name, index):
    # The turn is by sweep_sense * angle so the beam sweeps toward +sweep_axis.
    beam = "x" if name != "x" else "y"
    geom = TiltGeometry(ANGLES, tilt_axis=name, beam=beam)
    for i, angle in enumerate(ANGLES):
        expected = _rot_about_axis(index, geom.sweep_sense * angle)
        np.testing.assert_allclose(geom.rotations()[i], expected, atol=1e-6)


def test_rotations_are_proper_orthogonal():
    geom = TiltGeometry(ANGLES, tilt_axis="y", beam="z", level_x=3.0, level_y=2.0)
    for rotation in geom.rotations():
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)


def test_rotation_count_matches_tilt_count():
    geom = TiltGeometry(ANGLES, tilt_axis="y", beam="z")
    assert geom.n_tilts == len(ANGLES)
    assert geom.rotations().shape == (len(ANGLES), 3, 3)


def test_beam_axis_is_stored_not_derived():
    geom = TiltGeometry(ANGLES, tilt_axis="y", beam="x")
    assert geom.beam_axis == AXES["x"]
    other = TiltGeometry(ANGLES, tilt_axis="y", beam="z")
    assert other.beam_axis == AXES["z"]

    # A different beam flips the sweep sense, so the rotations are mutual inverses.
    assert (geom.sweep_sense, other.sweep_sense) == (-1.0, 1.0)
    np.testing.assert_allclose(
        geom.rotations(), np.transpose(other.rotations(), (0, 2, 1)), atol=1e-6
    )


def test_rotation_axis_preserved_for_single_tilt():
    # A one-tilt geometry has no second rotation to compare against.
    geom = TiltGeometry([17.0], tilt_axis="y", beam="z")
    assert geom.rotation_axis == AXES["y"]
    # Zero tilt is the identity matrix, so the axis cannot be derived from it.
    flat = TiltGeometry([0.0], tilt_axis="y", beam="z")
    assert flat.rotation_axis == AXES["y"]


def test_tilt_axis_equal_to_beam_is_rejected():
    with pytest.raises(ValueError):
        TiltGeometry(ANGLES, tilt_axis="z", beam="z")


def test_unknown_axis_name_is_rejected():
    with pytest.raises(ValueError):
        TiltGeometry(ANGLES, tilt_axis="w", beam="z")


def test_unshaped_tilt_angles_match_acquisition():
    # Warp weights by cos(Angles[t]) with no level angle folded in (Warp
    # TiltSeries.cs, GetCTFsForOneParticle).
    geom = TiltGeometry(ANGLES, tilt_axis="y", beam="z", level_y=4.0)
    np.testing.assert_array_equal(geom.tilt_angles(), np.asarray(ANGLES))


def test_rotations_include_level_y():
    geom = TiltGeometry(ANGLES, tilt_axis="y", beam="z", level_y=4.0)
    leveled = TiltGeometry(np.add(ANGLES, 4.0), tilt_axis="y", beam="z")
    np.testing.assert_array_equal(geom.rotations(), leveled.rotations())


def test_rotations_ignore_axis_angle():
    plain = TiltGeometry(ANGLES, tilt_axis="y", beam="z")
    turned = TiltGeometry(
        ANGLES, tilt_axis="y", beam="z", axis_angle=[85.0] * len(ANGLES)
    )
    np.testing.assert_array_equal(plain.rotations(), turned.rotations())


def test_level_x_rotates_about_sweep_axis():
    # The slice-to-volume map Rx(-Lx) @ Ry(tilt) is the transpose of Warp's
    # volume-to-image matrix.
    geom = TiltGeometry(ANGLES, tilt_axis="y", beam="z", level_x=7.0)
    assert geom.sweep_axis == AXES["x"]
    level = _rot_about_axis(AXES["x"], -7.0)
    for index, angle in enumerate(ANGLES):
        expected = level @ _rot_about_axis(AXES["y"], angle)
        np.testing.assert_array_equal(geom.rotations()[index], expected)


def test_level_x_and_y_rotate_differently():
    about_x = TiltGeometry(ANGLES, tilt_axis="y", beam="z", level_x=7.0)
    about_y = TiltGeometry(ANGLES, tilt_axis="y", beam="z", level_y=7.0)
    assert not np.allclose(about_x.rotations(), about_y.rotations())


def test_axis_angle_length_matches_tilts():
    with pytest.raises(ValueError):
        TiltGeometry(ANGLES, tilt_axis="y", beam="z", axis_angle=[85.0, 85.0])


def test_level_angles_are_scalars():
    with pytest.raises(TypeError):
        TiltGeometry(ANGLES, tilt_axis="y", beam="z", level_x=[1.0] * len(ANGLES))


def test_columns_reject_missing_values():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    with pytest.raises(ValueError):
        TiltSeries(geometry=geom, exposure=[1.0, 2.0])


def test_columns_reject_extra_values():
    geom = TiltGeometry([-30.0, 0.0], tilt_axis="y", beam="z")
    with pytest.raises(ValueError):
        TiltSeries(geometry=geom, exposure=[0.0, 2.0, 4.0])


@pytest.mark.parametrize("column", ["use_tilt", "defocus"])
def test_tilt_series_rejects_multidimensional_columns(column):
    geometry = TiltGeometry([-30.0, 0.0, 30.0])
    with pytest.raises(ValueError):
        TiltSeries(geometry=geometry, **{column: [[1.0], [1.0], [0.0]]})


def test_tilt_series_accepts_consistent_columns():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    series = TiltSeries(
        geometry=geom, exposure=[0.0, 2.0, 4.0], use_tilt=[True, True, False]
    )
    assert series.n_tilts == 3


def test_multicolumn_alignment_rejected():
    text = "# TransX TransY TiltAngle A B\n" + "\n".join(
        f"0.0 0.0 {a:.1f} 0.0 0.0" for a in range(-60, 61, 30)
    )
    with tempfile.TemporaryDirectory() as d:
        path = _write(d, "align.txt", text)
        with pytest.raises(ValueError):
            TiltSeries.from_file(path)


class TestTiltSeriesFromText:
    def test_single_column_is_angles(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "t.tlt", "-60\n-30\n0\n30\n60\n"))
        np.testing.assert_allclose(series.geometry.tilt_angles(), [60, 30, 0, -30, -60])
        assert series.exposure is None

    def test_aretomo_three_column_accumulates_exposure(self):
        # angle, one-based acquisition order, per tilt exposure
        text = "\n".join(
            f"{a:.1f} {i + 1} 3.0" for i, a in enumerate([0.0, -30.0, 30.0])
        )
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "t.tlt", text))
        np.testing.assert_allclose(series.geometry.tilt_angles(), [0.0, -30.0, 30.0])
        np.testing.assert_allclose(series.exposure, [0.0, 3.0, 6.0])

    def test_unknown_three_column_format_rejected(self):
        text = "\n".join("0.0 7.0 -60.0" for _ in range(4))
        with tempfile.TemporaryDirectory() as d:
            path = _write(d, "align.txt", text)
            with pytest.raises(ValueError):
                TiltSeries.from_file(path)

    def test_unnamed_text_format_rejects_header(self):
        text = "angles weights\n-60.0 0.0\n0.0 1.0\n60.0 2.0\n"
        with tempfile.TemporaryDirectory() as d:
            path = _write(d, "tilt.txt", text)
            with pytest.raises(ValueError):
                TiltSeries.from_file(path)


XML_MINIMAL = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False" LevelAngleX="0" LevelAngleY="0">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
  <UseTilt>True
False
True</UseTilt>
  <AxisAngle>85.0
85.0
85.0</AxisAngle>
</TiltSeries>
"""

STAR = """
data_stopgap_wedgelist

loop_
_tilt_angle
_exposure
-60.0 3.0
-57.0 6.0
"""


class TestTiltSeriesFromMetadataFormats:
    def test_stopgap_star_reads_angles_and_exposure(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", STAR))
        np.testing.assert_allclose(series.geometry.tilt_angles(), [-60.0, -57.0])
        np.testing.assert_allclose(series.exposure, [3.0, 6.0])

    def test_single_row_preserves_columns(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(d, "t.tlt", "-60.0 1 4.0\n")
            series = TiltSeries.from_file(path)
        np.testing.assert_allclose(series.geometry.tilt_angles(), [-60.0])
        np.testing.assert_allclose(series.exposure, [0.0])


def test_warp_xml_angles_exposure_use_tilt_and_axis_angle(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_MINIMAL)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.geometry.tilt_angles(), [-30.0, 0.0, 30.0])
    np.testing.assert_allclose(series.exposure, [0.0, 2.0, 4.0])
    assert series.use_tilt is not None
    np.testing.assert_array_equal(series.use_tilt, [True, False, True])
    np.testing.assert_allclose(series.geometry.axis_angle, [85.0, 85.0, 85.0])


XML_LEVELLED = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False" LevelAngleX="7.5" LevelAngleY="-1.25">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
</TiltSeries>
"""


def test_warp_xml_keeps_the_level_angles(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_LEVELLED)
    geometry = TiltSeries.from_file(str(path)).geometry
    assert geometry.level_x == 7.5
    assert geometry.level_y == -1.25


def test_warp_xml_level_angles_reach_the_rotations(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_LEVELLED)
    levelled = TiltSeries.from_file(str(path)).geometry
    flat = dataclasses.replace(levelled, level_x=0.0, level_y=0.0)
    assert not np.allclose(levelled.rotations(), flat.rotations())


def test_warp_xml_level_angles_default_to_zero(tmp_path):
    xml = XML_LEVELLED.replace(' LevelAngleX="7.5" LevelAngleY="-1.25"', "")
    path = tmp_path / "ts.xml"
    path.write_text(xml)
    geometry = TiltSeries.from_file(str(path)).geometry
    assert geometry.level_x == 0.0
    assert geometry.level_y == 0.0


# Distinct columns catch a reader that confuses them (Warp TiltSeries.cs,
# InitializeFromTomoStar).
WARP_TOMOSTAR = """
data_

loop_
_wrpAngleTilt
_wrpAxisAngle
_wrpDose
-30.0 84.0 0.0
0.0 85.0 2.0
30.0 86.0 4.0
"""


def test_warp_tomostar_uses_tilt_angles(tmp_path):
    path = tmp_path / "ts.star"
    path.write_text(WARP_TOMOSTAR)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.geometry.tilt_angles(), [-30.0, 0.0, 30.0])
    np.testing.assert_allclose(series.geometry.axis_angle, [84.0, 85.0, 86.0])


XML_INVERTED = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="True">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
</TiltSeries>
"""


def test_warp_xml_inversion_sets_defocus_handedness(tmp_path):
    # AreAnglesInverted flips only the Z component, which negates the defocus
    # offset (Warp TiltSeries.cs, GetPositionInAllTilts).
    path = tmp_path / "ts.xml"
    path.write_text(XML_INVERTED)
    series = TiltSeries.from_file(str(path))
    assert series.geometry.defocus_handedness == -1.0
    np.testing.assert_allclose(series.geometry.tilt_angles(), [-30.0, 0.0, 30.0])


def test_warp_inversion_preserves_rotations(tmp_path):
    inverted = tmp_path / "inv.xml"
    inverted.write_text(XML_INVERTED)
    plain = tmp_path / "plain.xml"
    plain.write_text(
        XML_INVERTED.replace('AreAnglesInverted="True"', 'AreAnglesInverted="False"')
    )

    a = TiltSeries.from_file(str(inverted)).geometry
    b = TiltSeries.from_file(str(plain)).geometry
    np.testing.assert_array_equal(a.rotations(), b.rotations())
    assert (a.defocus_handedness, b.defocus_handedness) == (-1.0, 1.0)


def test_defocus_handedness_rejects_invalid_sign():
    with pytest.raises(ValueError):
        TiltGeometry(ANGLES, tilt_axis="y", beam="z", defocus_handedness=0.0)
    with pytest.raises(ValueError):
        TiltGeometry(ANGLES, tilt_axis="y", beam="z", defocus_handedness=-2.0)


def test_defocus_handedness_defaults_positive():
    geom = TiltGeometry(ANGLES, tilt_axis="y", beam="z")
    assert geom.defocus_handedness is None
    assert geom.defocus_sign() == 1.0


def test_merge_preserves_defocus_handedness():
    angles = np.array([-30.0, 0.0, 30.0])
    a = TiltSeries(geometry=TiltGeometry(angles, tilt_axis="y", beam="z"))
    b = TiltSeries(
        geometry=TiltGeometry(angles, tilt_axis="y", beam="z", defocus_handedness=-1.0)
    )
    assert a.merge(b).geometry.defocus_handedness == -1.0
    assert b.merge(a).geometry.defocus_handedness == -1.0


def test_merge_rejects_disagreeing_defocus_handedness():
    angles = np.array([-30.0, 0.0, 30.0])
    a = TiltSeries(
        geometry=TiltGeometry(angles, tilt_axis="y", beam="z", defocus_handedness=1.0)
    )
    b = TiltSeries(
        geometry=TiltGeometry(angles, tilt_axis="y", beam="z", defocus_handedness=-1.0)
    )
    with pytest.raises(ValueError):
        a.merge(b)


def test_warp_xml_missing_inversion_flag(tmp_path):
    xml = """<?xml version="1.0"?>
<TiltSeries>
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
</TiltSeries>
"""
    path = tmp_path / "ts.xml"
    path.write_text(xml)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.geometry.tilt_angles(), [-30.0, 0.0, 30.0])


def test_merge_combines_angles_and_ctf_sources():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    a = TiltSeries(geometry=geom, exposure=[0.0, 2.0, 4.0])
    b = TiltSeries(geometry=geom, defocus=[3.0, 3.1, 3.2])
    merged = a.merge(b)
    np.testing.assert_allclose(merged.exposure, [0.0, 2.0, 4.0])
    np.testing.assert_allclose(merged.defocus, [3.0, 3.1, 3.2])


def test_merge_rejects_disagreeing_angles():
    a_angles, b_angles = [-30.0, 0.0, 30.0], [-31.0, 0.0, 30.0]
    a = TiltSeries(geometry=TiltGeometry(a_angles, tilt_axis="y", beam="z"))
    b = TiltSeries(geometry=TiltGeometry(b_angles, tilt_axis="y", beam="z"))
    with pytest.raises(ValueError):
        a.merge(b)


@pytest.mark.parametrize(
    "use_tilt, merges", [([True, False, True], True), ([True, True, True], False)]
)
def test_merge_skips_unused_tilts_in_angle_check(use_tilt, merges):
    a = TiltSeries(geometry=TiltGeometry([-30.0, 0.0, 30.0]), use_tilt=use_tilt)
    b = TiltSeries(geometry=TiltGeometry([-30.0, 5.0, 30.0]))
    if merges:
        np.testing.assert_allclose(a.merge(b).geometry.angles, [-30.0, 0.0, 30.0])
    else:
        with pytest.raises(ValueError):
            a.merge(b)


def test_merge_rejects_differing_tilt_counts():
    a = TiltSeries(geometry=TiltGeometry([-30.0, 0.0, 30.0], tilt_axis="y", beam="z"))
    b = TiltSeries(geometry=TiltGeometry([-30.0, 0.0], tilt_axis="y", beam="z"))
    with pytest.raises(ValueError):
        a.merge(b)


def test_merge_preserves_angles_and_axis_angle():
    angles = [-30.0, 0.0, 30.0]
    plain = TiltSeries(geometry=TiltGeometry(angles, tilt_axis="y", beam="z"))
    turned = TiltSeries(
        geometry=TiltGeometry(
            angles, tilt_axis="y", beam="z", axis_angle=[85.0, 85.0, 85.0]
        ),
        defocus_delta=[100.0, 100.0, 100.0],
        astigmatism_angle=[10.0, 20.0, 30.0],
    )
    merged = plain.merge(turned)
    np.testing.assert_allclose(merged.geometry.tilt_angles(), angles)
    np.testing.assert_allclose(merged.geometry.axis_angle, [85.0, 85.0, 85.0])
    assert merged.astigmatism_volume_frame() is not None


def test_merge_preserves_other_level_angles():
    angles = [-30.0, 0.0, 30.0]
    plain = TiltSeries(geometry=TiltGeometry(angles, tilt_axis="y", beam="z"))
    levelled = TiltSeries(
        geometry=TiltGeometry(
            angles, tilt_axis="y", beam="z", level_x=7.5, level_y=-1.25
        )
    )
    merged = plain.merge(levelled)
    assert merged.geometry.level_x == 7.5
    assert merged.geometry.level_y == -1.25


def test_merge_rejects_disagreeing_level_angles():
    angles = [-30.0, 0.0, 30.0]
    a = TiltSeries(geometry=TiltGeometry(angles, tilt_axis="y", beam="z", level_x=7.5))
    b = TiltSeries(geometry=TiltGeometry(angles, tilt_axis="y", beam="z", level_x=3.0))
    with pytest.raises(ValueError):
        a.merge(b)


@pytest.mark.parametrize("ctf_first", [True, False])
def test_merge_axis_angles_follow_astigmatism(ctf_first):
    angles = [-30.0, 0.0, 30.0]
    alignment = TiltSeries(
        geometry=TiltGeometry(angles, tilt_axis="y", beam="z", axis_angle=[85.0] * 3)
    )
    ctf = TiltSeries(
        geometry=TiltGeometry(angles, tilt_axis="y", beam="z", axis_angle=[0.0] * 3),
        defocus=[30000.0] * 3,
        defocus_delta=[500.0] * 3,
        astigmatism_angle=[20.0] * 3,
    )
    first, second = (ctf, alignment) if ctf_first else (alignment, ctf)
    with pytest.warns(UserWarning):
        merged = first.merge(second)
    np.testing.assert_array_equal(merged.geometry.axis_angle, [0.0] * 3)


def test_merge_rejects_disagreeing_columns():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    a = TiltSeries(geometry=geom, exposure=[0.0, 2.0, 4.0])
    b = TiltSeries(geometry=geom, exposure=[0.0, 2.0, 5.0])
    with pytest.raises(ValueError):
        a.merge(b)


def test_merge_prefers_complete_column():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    a = TiltSeries(geometry=geom, exposure=[0.0, 2.0, 4.0])
    b = TiltSeries(geometry=geom)
    merged = a.merge(b)
    np.testing.assert_allclose(merged.exposure, [0.0, 2.0, 4.0])


XML_WITH_CTF = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
  <UseTilt>True
True
True</UseTilt>
  <AxisAngle>85.0
85.0
85.0</AxisAngle>
  <CTF>
    <Param Name="PhaseShift" Value="0.0" />
    <Param Name="Amplitude" Value="0.07" />
    <Param Name="Defocus" Value="3.0" />
    <Param Name="Voltage" Value="300.0" />
    <Param Name="Cs" Value="2.7" />
    <Param Name="DefocusAngle" Value="0.0" />
    <Param Name="PixelSize" Value="1.0" />
  </CTF>
  <GridCTF>
    <Node Value="3.0" />
    <Node Value="3.1" />
    <Node Value="3.2" />
  </GridCTF>
  <GridCTFDefocusDelta>
    <Node Value="0.0" />
    <Node Value="0.0" />
    <Node Value="0.0" />
  </GridCTFDefocusDelta>
  <GridCTFPhase>
    <Node Value="0.0" />
    <Node Value="0.0" />
    <Node Value="0.0" />
  </GridCTFPhase>
  <GridCTFDefocusAngle>
    <Node Value="0.0" />
    <Node Value="0.0" />
    <Node Value="0.0" />
  </GridCTFDefocusAngle>
</TiltSeries>
"""


def test_from_file_reads_xml_ctf_columns(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_WITH_CTF)
    series = TiltSeries.from_file(str(path))
    assert series.defocus is not None
    np.testing.assert_allclose(series.defocus, [30000.0, 31000.0, 32000.0])


def test_warp_xml_without_ctf_estimate(tmp_path):
    path = tmp_path / "ts.xml"
    unestimated = XML_WITH_CTF
    for grid in (
        "GridCTF",
        "GridCTFDefocusDelta",
        "GridCTFPhase",
        "GridCTFDefocusAngle",
    ):
        start = unestimated.index(f"<{grid}>")
        end = unestimated.index(f"</{grid}>")
        unestimated = (
            unestimated[:start]
            + f'<{grid}>\n    <Node Value="0.0" />\n  '
            + unestimated[end:]
        )
    path.write_text(unestimated)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.geometry.angles, [-30.0, 0.0, 30.0])
    assert series.defocus is None


def test_from_file_without_ctf_columns(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_MINIMAL)
    series = TiltSeries.from_file(str(path))
    assert series.defocus is None


CTFFIND4 = """# Output from CTFFind version 4.1.14, run on 2020-01-01 12:00:00
# Input file: micrographs.mrc ; Number of micrographs: 3
# Pixel size: 1.350 Angstroms ; acceleration voltage: 300.0 keV ; spherical aberration: 2.70 mm ; amplitude contrast: 0.070
# Box size: 512 pixels ; resolution range: 30.0 - 5.0 Angstroms ; min defocus: 5000.0 ; max defocus: 50000.0
# Columns: #1 - micrograph number; #2 - defocus 1; #3 - defocus 2; #4 - azimuth; #5 - phase shift; #6 - cross correlation; #7 - spacing
1.000000 30000.000000 29500.000000 45.000000 0.000000 0.100000 5.000000
2.000000 30500.000000 30000.000000 45.000000 0.000000 0.100000 5.000000
3.000000 31000.000000 30500.000000 45.000000 0.000000 0.100000 5.000000
"""

ARETOMO3_CTF = """# Columns: #1 micrograph number; #2 defocus1 [Angstroms]; #3 defocus2 [Angstroms]; #4 azimuth of astigmatism [deg]; #5 additional phase shift [rad]; #6 cross-correlation; #7 spacing [Angstroms]; #8 dfHand
1.000000 30000.000000 29500.000000 45.000000 0.000000 0.150000 5.000000 -1.000000
2.000000 30500.000000 30000.000000 45.000000 0.000000 0.150000 5.000000 -1.000000
3.000000 31000.000000 30500.000000 45.000000 0.000000 0.150000 5.000000 -1.000000
"""

# IMOD version 3 defocus, nanometres with a flags header. The rows are the first
# three of EMPIAR-11830 run 01122021_BrnoKrios_arctis_lam1_pos4.
IMOD_DEFOCUS_V3 = """1  0 0. 0. 0  3
 1     1    -43.01    -43.01    3423    3292    -57.0
 2     2    -40.01    -40.01    3518    3391    -49.0
 3     3    -37.01    -37.01    3597    3390    -44.0
"""

# Versions 1 and 2 have no header and may state the version as a sixth value.
IMOD_DEFOCUS_V2 = """61      61      -58.94  -58.94    4376  2
60      60      -56.94  -56.94    4599
"""

IMOD_DEFOCUS_GROUPED = """1  0 0. 0. 0  3
 1     3    -40.00    -34.00    3000    3000    0.0
 4     6    -31.00    -25.00    3600    3600    0.0
"""

# Flags 13, astigmatism with the axis in degrees plus a phase shift in radians.
IMOD_DEFOCUS_PHASE = """13  0 0. 0. 0  3
 1     1    -43.01    -43.01    3423    3292    -57.0   1.5707963
 2     2    -40.01    -40.01    3518    3391    -49.0   1.5707963
"""

# Flags 3, astigmatism whose axis angle is in radians.
IMOD_DEFOCUS_ASTIG_RADIANS = """3  0 0. 0. 0  3
 1     1    -43.01    -43.01    3423    3292    -0.9948377
 2     2    -40.01    -40.01    3518    3391    -0.8552113
"""

# Flags 17, astigmatism with the defocus gradient inverted.
IMOD_DEFOCUS_INVERT = """17  0 0. 0. 0  3
 1     1    -43.01    -43.01    3423    3292    -57.0
 2     2    -40.01    -40.01    3518    3391    -49.0
"""

# Flags 37, where the cut-on frequency changes what the phase column means.
IMOD_DEFOCUS_CUTON = """37   0    0.0     0.0     0.0     3
1    1   -50.00  -50.00   3665    3472   -62.10    118.54  0.1686
"""


def test_detect_imod_v3(tmp_path):
    from tme.io.tilts_formats import _first_line, _is_imod_defocus

    path = tmp_path / "ctfphaseflip_ctffind4.txt"
    path.write_text(IMOD_DEFOCUS_V3)
    assert _is_imod_defocus(_first_line(str(path)))


def test_detect_imod_v2(tmp_path):
    from tme.io.tilts_formats import _first_line, _is_imod_defocus

    path = tmp_path / "defocus.txt"
    path.write_text(IMOD_DEFOCUS_V2)
    assert _is_imod_defocus(_first_line(str(path)))


def test_detect_imod_rejects_ctffind_and_angles(tmp_path):
    from tme.io.tilts_formats import _first_line, _is_imod_defocus

    ctffind = tmp_path / "micrographs_ctffind4.txt"
    ctffind.write_text(CTFFIND4)
    angles = tmp_path / "tilts.tlt"
    angles.write_text("-30.0\n0.0\n30.0\n")
    aretomo = tmp_path / "AreTomo3_CTF.txt"
    aretomo.write_text(ARETOMO3_CTF)

    assert not _is_imod_defocus(_first_line(str(ctffind)))
    assert not _is_imod_defocus(_first_line(str(angles)))
    assert not _is_imod_defocus(_first_line(str(aretomo)))


def test_from_file_reads_imod_defocus_v3(tmp_path):
    path = tmp_path / "ctfphaseflip_ctffind4.txt"
    path.write_text(IMOD_DEFOCUS_V3)
    series = TiltSeries.from_file(str(path))
    # Nanometres in the file, Angstrom in the record.
    np.testing.assert_allclose(series.defocus, [33575.0, 34545.0, 34935.0])
    np.testing.assert_allclose(series.defocus_delta, [655.0, 635.0, 1035.0])
    np.testing.assert_allclose(series.astigmatism_angle, [-57.0, -49.0, -44.0])
    np.testing.assert_allclose(series.geometry.angles, [43.01, 40.01, 37.01])
    assert series.geometry.defocus_handedness == -1.0
    assert series.phase_shift is None


def test_imod_zero_second_defocus_is_isotropic(tmp_path):
    path = tmp_path / "mixed.defocus"
    path.write_text(
        "1 0 0 0 0 3\n"
        "1 1 -30 -30 3000 2800 15\n"
        "2 2   0   0 3000    0  0\n"
        "3 3  30  30 3000 2800 15\n"
    )

    series = TiltSeries.from_file(str(path))

    np.testing.assert_allclose(series.defocus, [29000, 30000, 29000])
    np.testing.assert_allclose(series.defocus_delta, [1000, 0, 1000])


def test_imod_v2_headerless_columns(tmp_path):
    path = tmp_path / "defocus.txt"
    path.write_text(IMOD_DEFOCUS_V2)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.defocus, [45990.0, 43760.0])
    np.testing.assert_allclose(series.geometry.angles, [56.94, 58.94])
    assert series.defocus_delta is None
    assert series.astigmatism_angle is None


@pytest.mark.parametrize(
    "grouped",
    [IMOD_DEFOCUS_GROUPED, "1 3 -40 -34 3000 2\n4 6 -31 -25 3600\n"],
)
def test_imod_rejects_grouped_defocus(tmp_path, grouped):
    path = tmp_path / "defocus.txt"
    path.write_text(grouped)
    with pytest.raises(ValueError, match=r"spanning multiple views.*\.tlt"):
        TiltSeries.from_file(str(path))


def test_imod_keeps_each_fit_with_its_view_at_repeated_angles(tmp_path):
    path = tmp_path / "defocus.txt"
    path.write_text("2 2 -30 -30 3200 2\n1 1 -30 -30 3000\n")
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.geometry.angles, [30, 30])
    np.testing.assert_allclose(series.defocus, [30000, 32000])


def test_imod_phase_shift_converts_to_degrees(tmp_path):
    path = tmp_path / "defocus.txt"
    path.write_text(IMOD_DEFOCUS_PHASE)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.phase_shift, [90.0, 90.0], atol=1e-4)
    np.testing.assert_allclose(series.astigmatism_angle, [-57.0, -49.0])


def test_imod_defocus_flag_sixteen_inverts_the_gradient_only(tmp_path):
    path = tmp_path / "defocus.txt"
    path.write_text(IMOD_DEFOCUS_INVERT)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.geometry.angles, [43.01, 40.01])
    assert series.geometry.defocus_handedness == 1.0
    np.testing.assert_allclose(series.defocus, [33575.0, 34545.0])


def test_imod_astigmatism_axis_converts_to_degrees(tmp_path):
    path = tmp_path / "defocus.txt"
    path.write_text(IMOD_DEFOCUS_ASTIG_RADIANS)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.astigmatism_angle, [-57.0, -49.0], atol=1e-4)


def test_imod_defocus_cuton_is_refused(tmp_path):
    path = tmp_path / "defocus.txt"
    path.write_text(IMOD_DEFOCUS_CUTON)
    with pytest.raises(ValueError):
        TiltSeries.from_file(str(path))


def test_ctffind4_requires_comment_header(tmp_path):
    from tme.io.tilts_formats import _read_ctffind

    path = tmp_path / "micrographs_ctffind4.txt"
    path.write_text("\n".join(CTFFIND4.split("\n")[5:]))
    with pytest.raises(ValueError):
        _read_ctffind(str(path))


def test_imod_defocus_is_complete(tmp_path):
    path = tmp_path / "ctfphaseflip_ctffind4.txt"
    path.write_text(IMOD_DEFOCUS_V3)
    TiltSeries.from_file(str(path)).require_complete()


def test_imod_astigmatism_uses_aligned_frame(tmp_path):
    # Ctfphaseflip reads angles stated for a stack whose tilt axis is vertical.
    path = tmp_path / "ctfphaseflip_ctffind4.txt"
    path.write_text(IMOD_DEFOCUS_V3)
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.astigmatism_volume_frame(), [-57.0, -49.0, -44.0])


def test_merge_rejects_imod_angle_mismatch(tmp_path):
    # EMPIAR-11830 in miniature. AreTomo applied a tilt offset, so the two files
    # differ by a constant.
    ctf_path = tmp_path / "ctfphaseflip_ctffind4.txt"
    ctf_path.write_text(IMOD_DEFOCUS_V3)
    angle_path = tmp_path / "tilts.rawtlt"
    angle_path.write_text("-52.01\n-49.01\n-46.01\n")

    ctf = TiltSeries.from_file(str(ctf_path))
    angles = TiltSeries.from_file(str(angle_path))
    with pytest.raises(ValueError):
        ctf.merge(angles)


# CTFFIND 5.0.2 writes ten columns unconditionally, the last three being the tilt
# estimate and the sample thickness (cisTEM ctffind.cpp, DoCalculation).
CTFFIND5 = """# Output from CTFFind version 5.0.2, run on 2026-01-01 12:00:00
# Input file: micrographs.mrc ; Number of micrographs: 3
# Pixel size: 1.350 Angstroms ; acceleration voltage: 300.0 keV ; spherical aberration: 2.70 mm ; amplitude contrast: 0.070
# Box size: 512 pixels ; min. res.: 30.0 Angstroms ; max. res.: 5.0 Angstroms ; min. def.: 5000.0 um; max. def. 50000.0 um
# Columns: #1 - micrograph number; #2 - defocus 1 [Angstroms]; #3 - defocus 2; #4 - azimuth of astigmatism; #5 - additional phase shift [radians]; #6 - cross correlation; #7 - spacing (in Angstroms) up to which CTF rings were fit successfully; #8 - Estimated tilt axis angle; #9 - Estimated tilt angle ; #10 Estimated sample thickness (in Angstroms)
1.000000 30000.000000 29500.000000 45.000000 0.000000 0.100000 5.000000 85.200000 -60.000000 1500.000000
2.000000 30500.000000 30000.000000 45.000000 0.000000 0.100000 5.000000 85.200000 -57.000000 1500.000000
3.000000 31000.000000 30500.000000 45.000000 0.000000 0.100000 5.000000 85.200000 -54.000000 1500.000000
"""

# The same run without --determine-tilt. CTFFIND zeroes columns 8 and 9, the row
# still states them (cisTEM ctffind.cpp, DoCalculation).
CTFFIND5_NO_TILT = re.sub(r" 85\.200000 -\d+\.000000 ", " 0.000000 0.000000 ", CTFFIND5)

ARETOMO3_ALN = """# AreTomo Alignment / Priims bprmMn
# RawSize = 4096 4096 3
# NumPatches = 0
# AlphaOffset =     0.00
# BetaOffset =     0.00
# Thickness = 0
# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT
    0    85.2000    1.00000      1.234      5.678     1.00     1.00     1.00     0.00    -60.00
    1    85.3000    1.00000      2.345      6.789     1.00     1.00     1.00     0.00    -57.00
    2    85.4000    1.00000      3.456      7.890     1.00     1.00     1.00     0.00    -54.00
"""


class TestAretomoAlignFile:
    def test_angles_and_axis_angle_are_read(self, tmp_path):
        path = tmp_path / "ts.aln"
        path.write_text(ARETOMO3_ALN)
        series = TiltSeries.from_file(str(path))
        np.testing.assert_allclose(series.geometry.angles, [-60.0, -57.0, -54.0])
        np.testing.assert_allclose(series.geometry.axis_angle, [85.2, 85.3, 85.4])
        assert series.defocus is None
        assert series.exposure is None

    def test_local_alignment_block_skipped(self, tmp_path):
        path = tmp_path / "ts.aln"
        path.write_text(
            ARETOMO3_ALN.replace("# NumPatches = 0", "# NumPatches = 2")
            + "# Local Alignment\n"
            + "   0   0   100.00    200.00      0.50      0.60   1.0\n"
            + "   0   1   300.00    400.00      0.70      0.80   1.0\n"
        )
        series = TiltSeries.from_file(str(path))
        np.testing.assert_allclose(series.geometry.angles, [-60.0, -57.0, -54.0])

    def test_comment_only_table_rejected(self, tmp_path):
        path = tmp_path / "mystery.txt"
        path.write_text("# some other tool\n1 2 3 4 5 6 7\n2 3 4 5 6 7 8\n")
        with pytest.raises(ValueError):
            TiltSeries.from_file(str(path))


def _aretomo3_run(directory):
    """The three files AreTomo3 writes for one tilt series, dose symmetric."""
    (directory / "ts_TLT.txt").write_text(
        "    0.00     1      3.00\n    3.00     2      3.00\n   -3.00     3      3.00\n"
    )
    (directory / "ts_CTF.txt").write_text(ARETOMO3_CTF)
    (directory / "ts.aln").write_text(
        ARETOMO3_ALN.replace("-60.00", "  0.00")
        .replace("-57.00", "  3.00")
        .replace("-54.00", " -3.00")
    )
    return directory


def _aretomo3_aln(angles, offset=0.0, dark=()):
    header = [
        "# AreTomo Alignment / Priims bprmMn",
        f"# RawSize = 4096 4096 {len(angles)}",
        "# NumPatches = 0",
        *(f"# DarkFrame =  {i:4d} {i + 1:4d} {angles[i]:8.2f}" for i in dark),
        f"# AlphaOffset = {offset:8.2f}",
        "# BetaOffset =     0.00",
        "# Thickness = 0",
        "# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT",
    ]
    rows = [
        f"{i + 1:5d}  {85.2 + 0.1 * i:9.4f}  1.00000  0.000  0.000  1.00  1.00  1.00  0.00  {a:8.2f}"
        for i, a in enumerate(angles)
        if i not in dark
    ]
    return "\n".join(header + rows) + "\n"


class TestAretomo3FileComposition:
    def test_tlt_geometry_and_exposure(self, tmp_path):
        data = _aretomo3_run(tmp_path)
        series = TiltSeries.from_file(str(data / "ts_TLT.txt"))
        np.testing.assert_allclose(series.geometry.angles, [0.0, 3.0, -3.0])
        # The tilt at -3 was acquired last, so it arrived with 6 e/A2 on it.
        np.testing.assert_allclose(series.exposure, [0.0, 3.0, 6.0])
        assert series.defocus is None

    def test_missing_aln_averages_defocus_pair(self, tmp_path):
        data = _aretomo3_run(tmp_path)
        merged = TiltSeries.from_file(str(data / "ts_TLT.txt")).merge(
            TiltSeries.from_file(str(data / "ts_CTF.txt"))
        )
        with pytest.warns(UserWarning):
            parameters = merged.ctf_parameters()
        assert "astigmatism_angle" not in parameters
        assert "defocus_delta" not in parameters
        np.testing.assert_allclose(parameters["defocus"], [29750.0, 30250.0, 30750.0])

    def test_combined_files_supply_exposure_and_astigmatism(self, tmp_path):
        data = _aretomo3_run(tmp_path)
        series = TiltSeries.from_file(str(data / "ts_TLT.txt"))
        for name in ("ts_CTF.txt", "ts.aln"):
            series = series.merge(TiltSeries.from_file(str(data / name)))

        np.testing.assert_allclose(series.exposure, [0.0, 3.0, 6.0])
        parameters = series.ctf_parameters()
        np.testing.assert_allclose(
            np.degrees(parameters["astigmatism_angle"]),
            [45.0 - 85.2, 45.0 - 85.3, 45.0 - 85.4],
            rtol=1e-5,
        )
        np.testing.assert_allclose(parameters["defocus"], [29750.0, 30250.0, 30750.0])
        assert series.geometry.defocus_handedness == -1.0

    def test_aln_geometry_without_exposure(self, tmp_path):
        data = _aretomo3_run(tmp_path)
        series = TiltSeries.from_file(str(data / "ts.aln")).merge(
            TiltSeries.from_file(str(data / "ts_CTF.txt"))
        )
        np.testing.assert_allclose(series.geometry.angles, [0.0, 3.0, -3.0])
        assert series.exposure is None
        assert "astigmatism_angle" in series.ctf_parameters()

    def test_dark_frames_are_excluded(self, tmp_path):
        data = _aretomo3_run(tmp_path)
        (data / "ts.aln").write_text(_aretomo3_aln([0.0, 3.0, -3.0], dark=[1]))
        series = TiltSeries.from_file(str(data / "ts_TLT.txt"))
        for name in ("ts_CTF.txt", "ts.aln"):
            series = series.merge(TiltSeries.from_file(str(data / name)))

        assert series.n_tilts == 3
        np.testing.assert_array_equal(series.use_tilt, [True, False, True])
        used = series.used()
        np.testing.assert_allclose(used.geometry.angles, [0.0, -3.0])
        np.testing.assert_allclose(used.geometry.axis_angle, [85.2, 85.4], rtol=1e-6)
        np.testing.assert_allclose(used.exposure, [0.0, 6.0])
        np.testing.assert_allclose(used.defocus, [29750.0, 30750.0])

    @pytest.mark.parametrize("aln_first", [False, True])
    @pytest.mark.parametrize("dark_angle", [5.0, 3.25])
    def test_alpha_offset_keeps_aln_angles(self, tmp_path, aln_first, dark_angle):
        data = _aretomo3_run(tmp_path)
        (data / "ts.aln").write_text(
            _aretomo3_aln([2.0, dark_angle, -1.0], offset=2.0, dark=[1])
        )
        names = ["ts_TLT.txt", "ts_CTF.txt", "ts.aln"]
        if aln_first:
            names = names[::-1]
        series = TiltSeries.from_file(str(data / names[0]))
        for name in names[1:]:
            series = series.merge(TiltSeries.from_file(str(data / name)))

        np.testing.assert_allclose(
            series.geometry.tilt_angles(), [2.0, dark_angle, -1.0]
        )
        used = series.used()
        np.testing.assert_allclose(used.geometry.tilt_angles(), [2.0, -1.0])
        np.testing.assert_allclose(used.exposure, [0.0, 6.0])

    @pytest.mark.parametrize(
        "angles,offset,dark",
        [
            ([2.0, 5.0, -1.0], 0.0, []),
            ([3.0, 6.0, 0.0], 2.0, []),
            ([2.0, 5.5, -1.0], 2.0, []),
            ([2.0, 3.25, -1.5], 2.0, [1]),
            ([0.0, 3.0, -3.0, 6.0], 0.0, [3]),
        ],
    )
    def test_different_acquisition_is_refused(self, tmp_path, angles, offset, dark):
        data = _aretomo3_run(tmp_path)
        (data / "ts.aln").write_text(_aretomo3_aln(angles, offset=offset, dark=dark))
        angle_source = TiltSeries.from_file(str(data / "ts_TLT.txt"))
        with pytest.raises(ValueError):
            angle_source.merge(TiltSeries.from_file(str(data / "ts.aln")))


CTFFIND_AVROT = "\n".join(
    [
        "# Output from CTFFind version 5.0.2, run on 2026-01-01 12:00:00",
        "# Pixel size: 1.350 Angstroms ; acceleration voltage: 300.0 keV ; spherical aberration: 2.70 mm ; amplitude contrast: 0.070",
        "# 6 lines per micrograph: #1 - spatial frequency (1/Angstroms); #2 - 1D rotational average of spectrum",
        *(
            " ".join(f"{(r + 1) * 0.01 * (b + 1):.6f}" for b in range(12))
            for r in range(6)
        ),
        "",
    ]
)


def test_ctffind_rotational_averages_rejected(tmp_path):
    path = tmp_path / "diagnostic_output_avrot.txt"
    path.write_text(CTFFIND_AVROT)
    with pytest.raises(ValueError):
        TiltSeries.from_file(str(path))


class TestCtffind5TiltColumns:
    def test_tilt_axis_angle_read(self, tmp_path):
        path = tmp_path / "micrographs_ctffind5.txt"
        path.write_text(CTFFIND5)
        series = TiltSeries.from_file(str(path))
        np.testing.assert_allclose(series.geometry.axis_angle, [85.2, 85.2, 85.2])
        np.testing.assert_allclose(series.defocus, [29750.0, 30250.0, 30750.0])

    def test_astigmatism_placement(self, tmp_path):
        path = tmp_path / "micrographs_ctffind5.txt"
        path.write_text(CTFFIND5)
        ctf = TiltSeries.from_file(str(path))
        angles = TiltSeries(
            geometry=TiltGeometry(
                np.array([-60.0, -57.0, -54.0]), tilt_axis="y", beam="z"
            )
        )
        merged = ctf.merge(angles)
        np.testing.assert_allclose(merged.astigmatism_volume_frame(), [45.0 - 85.2] * 3)

    def test_untilted_ctffind5_omits_axis_angle(self, tmp_path):
        path = tmp_path / "micrographs_ctffind5.txt"
        path.write_text(CTFFIND5_NO_TILT)
        series = TiltSeries.from_file(str(path))
        assert series.geometry is None or series.geometry.axis_angle is None


def test_from_file_reads_ctffind4(tmp_path):
    path = tmp_path / "micrographs_ctffind4.txt"
    path.write_text(CTFFIND4)
    series = TiltSeries.from_file(str(path))
    assert series.geometry is None
    np.testing.assert_allclose(series.defocus, [29750.0, 30250.0, 30750.0])
    np.testing.assert_allclose(series.defocus_delta, [250.0, 250.0, 250.0])
    np.testing.assert_allclose(series.astigmatism_angle, [45.0, 45.0, 45.0])
    assert series.acceleration_voltage == 300.0
    assert series.amplitude_contrast == 0.07


def test_ctffind4_alone_is_incomplete(tmp_path):
    path = tmp_path / "micrographs_ctffind4.txt"
    path.write_text(CTFFIND4)
    series = TiltSeries.from_file(str(path))
    with pytest.raises(ValueError):
        series.require_complete()


def test_from_file_reads_aretomo_ctf(tmp_path):
    path = tmp_path / "AreTomo3_CTF.txt"
    path.write_text(ARETOMO3_CTF)
    series = TiltSeries.from_file(str(path))
    assert series.geometry.angles is None
    np.testing.assert_allclose(series.defocus, [29750.0, 30250.0, 30750.0])
    np.testing.assert_allclose(series.defocus_delta, [250.0, 250.0, 250.0])
    np.testing.assert_allclose(series.astigmatism_angle, [45.0, 45.0, 45.0])


def test_ctf_only_record_fails_require_complete():
    path_series = TiltSeries(defocus=[3.0, 3.1, 3.2])
    with pytest.raises(ValueError):
        path_series.require_complete()


def test_complete_record_passes_require_complete():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    TiltSeries(geometry=geom).require_complete()


def test_missing_angles_fail_completeness():
    series = TiltSeries(
        geometry=TiltGeometry(defocus_handedness=-1.0), defocus=[3.0, 3.1, 3.2]
    )
    with pytest.raises(ValueError):
        series.require_complete()


def test_missing_angles_reject_geometry_access():
    geom = TiltGeometry(defocus_handedness=-1.0)
    assert geom.n_tilts == 0
    for call in (geom.tilt_angles, geom.rotations):
        with pytest.raises(ValueError):
            call()


def test_merge_uses_axes_from_angle_source():
    stated = TiltGeometry([-30.0, 0.0, 30.0], tilt_axis="x", beam="z")
    hand_only = TiltGeometry(defocus_handedness=-1.0)

    for a, b in ((stated, hand_only), (hand_only, stated)):
        merged = TiltSeries(geometry=a).merge(TiltSeries(geometry=b)).geometry
        assert (merged.tilt_axis, merged.beam) == ("x", "z")
        assert merged.defocus_handedness == -1.0
        np.testing.assert_allclose(merged.tilt_angles(), [-30.0, 0.0, 30.0])


def test_merge_angles_and_ctffind4_is_complete(tmp_path):
    tlt_path = tmp_path / "t.tlt"
    tlt_path.write_text("-30\n0\n30\n")
    ctf_path = tmp_path / "micrographs_ctffind4.txt"
    ctf_path.write_text(CTFFIND4)

    angles_only = TiltSeries.from_file(str(tlt_path))
    ctf_only = TiltSeries.from_file(str(ctf_path))
    with pytest.raises(ValueError):
        ctf_only.require_complete()

    merged = angles_only.merge(ctf_only)
    merged.require_complete()
    assert merged.astigmatism_unplaceable()
    np.testing.assert_allclose(merged.geometry.tilt_angles(), [30.0, 0.0, -30.0])
    np.testing.assert_allclose(merged.defocus, [29750.0, 30250.0, 30750.0])


# Optics differ from CTF's defaults to catch a merge that keeps the defaults.
CTFFIND4_NONDEFAULT_OPTICS = """# Output from CTFFind version 4.1.14, run on 2020-01-01 12:00:00
# Input file: micrographs.mrc ; Number of micrographs: 3
# Pixel size: 1.350 Angstroms ; acceleration voltage: 200.0 keV ; spherical aberration: 2.00 mm ; amplitude contrast: 0.100
# Box size: 512 pixels ; resolution range: 30.0 - 5.0 Angstroms ; min defocus: 5000.0 ; max defocus: 50000.0
# Columns: #1 - micrograph number; #2 - defocus 1; #3 - defocus 2; #4 - azimuth; #5 - phase shift; #6 - cross correlation; #7 - spacing
1.000000 30000.000000 29500.000000 45.000000 0.000000 0.100000 5.000000
2.000000 30500.000000 30000.000000 45.000000 0.000000 0.100000 5.000000
3.000000 31000.000000 30500.000000 45.000000 0.000000 0.100000 5.000000
"""


def test_merge_fills_missing_scalar_optics(tmp_path):
    tlt_path = tmp_path / "t.tlt"
    tlt_path.write_text("-30\n0\n30\n")
    ctf_path = tmp_path / "micrographs_ctffind4.txt"
    ctf_path.write_text(CTFFIND4_NONDEFAULT_OPTICS)

    angles_only = TiltSeries.from_file(str(tlt_path))
    ctf_only = TiltSeries.from_file(str(ctf_path))
    assert angles_only.acceleration_voltage is None

    merged = angles_only.merge(ctf_only)
    assert merged.acceleration_voltage == 200.0
    assert merged.spherical_aberration == 2.0e7
    assert merged.amplitude_contrast == 0.1


def test_missing_astigmatism_axis_uses_mean():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z", axis_angle=None)
    series = TiltSeries(
        geometry=geom,
        defocus=[30000.0] * 3,
        defocus_delta=[250.0] * 3,
        astigmatism_angle=[0.5, 0.5, 0.5],
    )
    assert series.astigmatism_unplaceable()
    assert series.astigmatism_volume_frame() is None

    with pytest.warns(UserWarning):
        parameters = series.ctf_parameters()
    assert "astigmatism_angle" not in parameters
    assert "defocus_delta" not in parameters
    np.testing.assert_allclose(parameters["defocus"], [30000.0] * 3)


def test_zero_astigmatism_without_axis_angle_is_allowed():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    series = TiltSeries(geometry=geom, astigmatism_angle=[0.0, 0.0, 0.0])
    assert series.astigmatism_volume_frame() is None


def test_absent_astigmatism_returns_none():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    series = TiltSeries(geometry=geom)
    assert series.astigmatism_volume_frame() is None


def test_completeness_allows_missing_astigmatism_axis():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z")
    series = TiltSeries(
        geometry=geom, defocus_delta=[100.0] * 3, astigmatism_angle=[0.5] * 3
    )
    series.require_complete()
    assert series.astigmatism_unplaceable()


def test_astigmatism_rotates_into_volume_frame():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z", axis_angle=[5.0, 5.0, 5.0])
    series = TiltSeries(
        geometry=geom, defocus_delta=[100.0] * 3, astigmatism_angle=[10.0, 20.0, 30.0]
    )
    expected = np.array([10.0, 20.0, 30.0]) - np.array([5.0, 5.0, 5.0])
    np.testing.assert_allclose(series.astigmatism_volume_frame(), expected)


def test_astigmatism_along_zero_degrees_is_still_rotated():
    angles = [-30.0, 0.0, 30.0]
    geom = TiltGeometry(angles, tilt_axis="y", beam="z", axis_angle=[5.0] * 3)
    series = TiltSeries(
        geometry=geom, defocus_delta=[100.0] * 3, astigmatism_angle=[0.0] * 3
    )
    np.testing.assert_allclose(series.astigmatism_volume_frame(), [-5.0] * 3)

    unplaced = series.replace(geometry=geom.replace(axis_angle=None))
    assert unplaced.astigmatism_unplaceable()


# Warp's PhaseShift, both the Param and the GridCTFPhase nodes, is in units of pi
# (Warp CTF.cs, the PhaseShift property and ToStruct).
XML_PHASE_GRID = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
  <AxisAngle>85.0
85.0
85.0</AxisAngle>
  <CTF>
    <Param Name="PhaseShift" Value="0.0" />
    <Param Name="Amplitude" Value="0.07" />
    <Param Name="Defocus" Value="3.0" />
    <Param Name="DefocusDelta" Value="0.0" />
    <Param Name="Voltage" Value="300.0" />
    <Param Name="Cs" Value="2.7" />
    <Param Name="DefocusAngle" Value="0.0" />
    <Param Name="PixelSize" Value="1.0" />
  </CTF>
  <GridCTF>
    <Node Value="3.0" />
    <Node Value="3.1" />
    <Node Value="3.2" />
  </GridCTF>
  <GridCTFDefocusDelta>
    <Node Value="0.0" />
    <Node Value="0.0" />
    <Node Value="0.0" />
  </GridCTFDefocusDelta>
  <GridCTFPhase>
    <Node Value="0.5" />
    <Node Value="0.25" />
    <Node Value="0.0" />
  </GridCTFPhase>
  <GridCTFDefocusAngle>
    <Node Value="0.0" />
    <Node Value="0.0" />
    <Node Value="0.0" />
  </GridCTFDefocusAngle>
</TiltSeries>
"""

# A Warp XML that never ran a per tilt CTF fit, so no GridCTF section.
XML_PHASE_PARAM = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
  <AxisAngle>85.0
85.0
85.0</AxisAngle>
  <CTF>
    <Param Name="PhaseShift" Value="0.5" />
    <Param Name="Amplitude" Value="0.07" />
    <Param Name="Defocus" Value="3.0" />
    <Param Name="DefocusDelta" Value="0.0" />
    <Param Name="Voltage" Value="300.0" />
    <Param Name="Cs" Value="2.7" />
    <Param Name="DefocusAngle" Value="0.0" />
    <Param Name="PixelSize" Value="1.0" />
  </CTF>
</TiltSeries>
"""


def test_warp_grid_phase_shift_converts_to_degrees(tmp_path):
    from tme.io.tilts_formats import _ctf_from_xml

    path = tmp_path / "ts.xml"
    path.write_text(XML_PHASE_GRID)
    ctf = _ctf_from_xml(str(path))
    np.testing.assert_allclose(ctf["phase_shift"], [90.0, 45.0, 0.0], rtol=1e-6)


def test_warp_param_phase_shift_converts_to_degrees(tmp_path):
    from tme.io.tilts_formats import _ctf_from_xml

    path = tmp_path / "ts.xml"
    path.write_text(XML_PHASE_PARAM)
    ctf = _ctf_from_xml(str(path))
    np.testing.assert_allclose(ctf["phase_shift"], 90.0, rtol=1e-6)


def test_warp_series_phase_shift_in_degrees(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_PHASE_GRID)
    series = TiltSeries.from_file(str(path))
    assert series.phase_shift is not None
    np.testing.assert_allclose(series.phase_shift, [90.0, 45.0, 0.0], rtol=1e-5)


def test_aretomo_phase_shift_converts_to_degrees(tmp_path):
    path = tmp_path / "ctf.txt"
    path.write_text(
        "# Columns: #1 micrograph number; #2 defocus1; #3 defocus2; "
        "#4 azimuth; #5 additional phase shift [rad]; #6 cc; #7 spacing; #8 dfHand\n"
        f"1 30000 29500 45 {np.pi / 2:.12f} 0.1 5.0 1\n"
    )
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.phase_shift, [90.0], rtol=1e-6)


def test_aretomo_tlt_exclusive_exposure_starts_zero(tmp_path):
    # Warp assigns Dose = i * TiltExposure zero based (WarpTools
    # ImportTiltseries.cs, Run).
    path = tmp_path / "t.tlt"
    path.write_text("-30.0 1 2.0\n0.0 2 3.0\n30.0 3 4.0\n")
    series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.geometry.tilt_angles(), [-30.0, 0.0, 30.0])
    np.testing.assert_allclose(series.exposure, [0.0, 2.0, 5.0])


def test_aretomo_tlt_exposure_angle_pairing(tmp_path):
    path = tmp_path / "t.tlt"
    path.write_text("30.0 3 4.0\n-30.0 1 2.0\n0.0 2 3.0\n")
    series = TiltSeries.from_file(str(path))
    angles = series.geometry.tilt_angles()
    np.testing.assert_allclose(angles, [30.0, -30.0, 0.0])
    np.testing.assert_allclose(series.exposure, [5.0, 0.0, 2.0])
    paired = dict(zip(np.round(angles, 3), np.round(series.exposure, 3)))
    assert paired == {-30.0: 0.0, 0.0: 2.0, 30.0: 5.0}


def test_warp_xml_preserves_optics(tmp_path):
    xml = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
  <CTF>
    <Param Name="Voltage" Value="200" />
    <Param Name="Cs" Value="2.0" />
    <Param Name="Amplitude" Value="0.10" />
    <Param Name="Defocus" Value="3.0" />
    <Param Name="DefocusDelta" Value="0.0" />
    <Param Name="DefocusAngle" Value="0" />
    <Param Name="PhaseShift" Value="0" />
    <Param Name="PixelSize" Value="1.0" />
  </CTF>
</TiltSeries>
"""
    path = tmp_path / "optics.xml"
    path.write_text(xml)
    series = TiltSeries.from_file(str(path))

    assert series.acceleration_voltage == 200.0
    assert series.spherical_aberration == 2.0e7
    assert series.amplitude_contrast == pytest.approx(0.10)
    np.testing.assert_allclose(series.defocus, [30000.0] * 3)


class TestTiltAngleSign:
    def test_tlt_angles_negated(self, tmp_path):
        path = tmp_path / "ts.tlt"
        path.write_text("-50\n0\n30\n")
        series = TiltSeries.from_file(str(path))
        np.testing.assert_allclose(series.geometry.tilt_angles(), [50.0, 0.0, -30.0])

    def test_rawtlt_angles_negated(self, tmp_path):
        path = tmp_path / "ts.RAWTLT"
        path.write_text("-50\n0\n30\n")
        series = TiltSeries.from_file(str(path))
        np.testing.assert_allclose(series.geometry.tilt_angles(), [50.0, 0.0, -30.0])

    @pytest.mark.parametrize("name", ["angles.tilt", "tilt_angles.txt"])
    def test_one_column_other_name_rejected(self, tmp_path, name):
        path = tmp_path / name
        path.write_text("-50\n0\n30\n")
        with pytest.raises(ValueError):
            TiltSeries.from_file(str(path))

    def test_named_one_column_kept(self, tmp_path):
        path = tmp_path / "tilt_angles.txt"
        path.write_text("# fields: angle\n-50\n0\n30\n")
        series = TiltSeries.from_file(str(path))
        np.testing.assert_allclose(series.geometry.tilt_angles(), [-50.0, 0.0, 30.0])


ARETOMO_CTF_HAND = """# Columns: #1 micrograph number; #2 - defocus 1 [A]; #3 - defocus 2; #4 - azimuth of astigmatism; #5 - additional phase shift [radian]; #6 - cross correlation; #7 - spacing (in Angstroms) up to which CTF rings were fit successfully; #8 - dfHand
   1   20000.00  19000.00     30.00    0.0000    0.5000    3.5000   {hand}
   2   20100.00  19100.00     30.00    0.0000    0.5000    3.5000   {hand}
   3   20200.00  19200.00     30.00    0.0000    0.5000    3.5000   {hand}
"""


class TestAreTomoDefocusHandedness:
    @pytest.mark.parametrize("hand", [-1, 1], ids=["negative", "positive"])
    def test_aretomo_handedness_ignores_dfhand(self, tmp_path, hand):
        path = tmp_path / "ts_CTF.txt"
        path.write_text(ARETOMO_CTF_HAND.format(hand=hand))
        assert TiltSeries.from_file(str(path)).geometry.defocus_handedness == -1.0

    def test_seven_columns_read_alike(self, tmp_path):
        path = tmp_path / "ts_CTF.txt"
        path.write_text(ARETOMO_CTF_HAND.format(hand="").replace("   \n", "\n"))
        assert TiltSeries.from_file(str(path)).geometry.defocus_handedness == -1.0

    def test_merge_populates_geometry(self, tmp_path):
        ctf = tmp_path / "ts_CTF.txt"
        ctf.write_text(ARETOMO_CTF_HAND.format(hand=1))
        tlt = tmp_path / "ts.tlt"
        tlt.write_text("-30\n0\n30\n")

        merged = TiltSeries.from_file(str(tlt)).merge(TiltSeries.from_file(str(ctf)))
        assert merged.geometry.defocus_handedness == -1.0
        assert merged.geometry.defocus_sign() == -1.0

    def test_warp_inverted_merges_with_aretomo(self, tmp_path):
        xml = tmp_path / "ts.xml"
        xml.write_text(
            XML_MINIMAL.replace('AreAnglesInverted="False"', 'AreAnglesInverted="True"')
        )
        ctf = tmp_path / "ts_CTF.txt"
        ctf.write_text(ARETOMO_CTF_HAND.format(hand=1))

        merged = TiltSeries.from_file(str(xml)).merge(TiltSeries.from_file(str(ctf)))
        assert merged.geometry.defocus_sign() == -1.0

    def test_warp_default_rejected_with_aretomo(self, tmp_path):
        xml = tmp_path / "ts.xml"
        xml.write_text(XML_MINIMAL)
        ctf = tmp_path / "ts_CTF.txt"
        ctf.write_text(ARETOMO_CTF_HAND.format(hand=1))
        with pytest.raises(ValueError):
            TiltSeries.from_file(str(xml)).merge(TiltSeries.from_file(str(ctf)))

    def test_disagreement_rejected(self, tmp_path):
        ctf = tmp_path / "ts_CTF.txt"
        ctf.write_text(ARETOMO_CTF_HAND.format(hand=-1))
        angles = TiltSeries(
            geometry=TiltGeometry(
                np.array([-30.0, 0.0, 30.0]),
                tilt_axis="y",
                beam="z",
                defocus_handedness=1.0,
            )
        )
        with pytest.raises(ValueError):
            angles.merge(TiltSeries.from_file(str(ctf)))


def test_aretomo_tlt_accepts_gaps_in_acquisition_index(tmp_path):
    path = tmp_path / "ts_TLT.txt"
    path.write_text("-3.0 2 1.0\n0.0 1 1.0\n3.0 4 1.0\n")
    with pytest.warns(UserWarning):
        series = TiltSeries.from_file(str(path))
    np.testing.assert_allclose(series.exposure, [1.0, 0.0, 3.0])


STOPGAP_ASTIGMATIC = """
data_stopgap_wedgelist

loop_
_tilt_angle
_exposure
_defocus1
_defocus2
_astig_ang
_pshift
_voltage
_cs
_amp_contrast
-60.0 3.0 3.10 2.90 30.0 15.0 300.0 2.7 0.07
-57.0 6.0 3.20 3.00 30.0 15.0 300.0 2.7 0.07
"""

STOPGAP_ISOTROPIC = """
data_stopgap_wedgelist

loop_
_tilt_angle
_exposure
_defocus
_voltage
_cs
_amp_contrast
-60.0 3.0 3.00 300.0 2.7 0.07
-57.0 6.0 3.10 300.0 2.7 0.07
"""


class TestNamedTextColumns:
    def _write(self, tmp_path, body):
        path = tmp_path / "ts.txt"
        path.write_text(body)
        return str(path)

    def test_every_named_field_is_read(self, tmp_path):
        path = self._write(
            tmp_path,
            "# fields: angle exposure defocus defocus_delta astigmatism_angle "
            "axis_angle phase_shift acceleration_voltage\n"
            "-60.0  0.0  30000.0  250.0  45.0  85.2  10.0  300.0\n"
            "-57.0  3.0  30500.0  250.0  45.0  85.2  10.0  300.0\n",
        )
        series = TiltSeries.from_file(path)
        np.testing.assert_allclose(series.geometry.angles, [-60.0, -57.0])
        np.testing.assert_allclose(series.geometry.axis_angle, [85.2, 85.2])
        np.testing.assert_allclose(series.defocus, [30000.0, 30500.0])
        np.testing.assert_allclose(series.defocus_delta, [250.0, 250.0])
        np.testing.assert_allclose(series.astigmatism_angle, [45.0, 45.0])
        np.testing.assert_allclose(series.phase_shift, [10.0, 10.0])
        assert series.acceleration_voltage == 300.0
        np.testing.assert_allclose(series.exposure, [0.0, 3.0])

    def test_astigmatism_reaches_ctf(self, tmp_path):
        path = self._write(
            tmp_path,
            "# fields: angle defocus defocus_delta astigmatism_angle axis_angle\n"
            "-60.0  30000.0  250.0  45.0  85.2\n"
            "-57.0  30500.0  250.0  45.0  85.2\n",
        )
        parameters = TiltSeries.from_file(path).ctf_parameters()
        np.testing.assert_allclose(
            np.degrees(parameters["astigmatism_angle"]), [45.0 - 85.2] * 2, rtol=1e-5
        )

    def test_exposure_is_used_as_stated(self, tmp_path):
        path = self._write(
            tmp_path, "# fields: angle exposure\n-3.0  3.0\n0.0  0.0\n3.0  9.0\n"
        )
        series = TiltSeries.from_file(path)
        np.testing.assert_allclose(series.exposure, [3.0, 0.0, 9.0])

    def test_removed_tilts_still_accumulate_exposure(self, tmp_path):
        path = self._write(tmp_path, "-3.0  2  3.0\n0.0  1  3.0\n3.0  4  3.0\n")
        with pytest.warns(UserWarning):
            series = TiltSeries.from_file(path)
        np.testing.assert_allclose(series.exposure, [3.0, 0.0, 9.0])

    def test_spherical_aberration_is_read_in_millimetres(self, tmp_path):
        path = self._write(
            tmp_path,
            "# fields: angle spherical_aberration acceleration_voltage\n"
            "-60.0  2.7  300.0\n"
            "-57.0  2.7  300.0\n",
        )
        series = TiltSeries.from_file(path)
        assert series.spherical_aberration == 2.7e7
        assert series.acceleration_voltage == 300.0

    def test_unknown_field_rejected(self, tmp_path):
        path = self._write(tmp_path, "# fields: angle wobble\n-60.0  1.0\n")
        with pytest.raises(ValueError):
            TiltSeries.from_file(path)

    def test_header_requires_angle(self, tmp_path):
        path = self._write(tmp_path, "# fields: exposure defocus\n3.0  30000.0\n")
        with pytest.raises(ValueError):
            TiltSeries.from_file(path)

    def test_duplicate_field_rejected(self, tmp_path):
        path = self._write(
            tmp_path, "# fields: angle exposure exposure\n-60.0 1.0 2.0\n"
        )
        with pytest.raises(ValueError):
            TiltSeries.from_file(path)

    def test_header_column_count_mismatch_rejected(self, tmp_path):
        path = self._write(
            tmp_path, "# fields: angle exposure defocus\n-60.0  3.0\n-57.0  3.0\n"
        )
        with pytest.raises(ValueError):
            TiltSeries.from_file(path)

    def test_inconsistent_optics_rejected(self, tmp_path):
        path = self._write(
            tmp_path,
            "# fields: angle acceleration_voltage\n-60.0  300.0\n-57.0  200.0\n",
        )
        with pytest.raises(ValueError):
            TiltSeries.from_file(path)

    def test_use_tilt_reads_as_a_boolean_column(self, tmp_path):
        path = self._write(tmp_path, "# fields: angle use_tilt\n-60.0  1\n-57.0  0\n")
        np.testing.assert_array_equal(
            TiltSeries.from_file(path).use_tilt, [True, False]
        )


class TestStopgapCtfColumns:
    def test_astigmatic_pair_averaged(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", STOPGAP_ASTIGMATIC))

        np.testing.assert_allclose(series.defocus, [30000.0, 31000.0])
        assert series.defocus_delta is None
        assert series.astigmatism_angle is None
        np.testing.assert_allclose(series.phase_shift, [15.0, 15.0])

    def test_project_wedgelist_refused(self):
        rows = "1 -60.0 3.0\n1 -57.0 6.0\n2 -60.0 3.0\n2 -57.0 6.0\n"
        header = "data_stopgap_wedgelist\n\nloop_\n_tomo_num\n_tilt_angle\n_exposure\n"
        with tempfile.TemporaryDirectory() as d:
            single = TiltSeries.from_file(_write(d, "one.star", header + rows[:24]))
            with pytest.raises(ValueError):
                TiltSeries.from_file(_write(d, "all.star", header + rows))
        assert single.n_tilts == 2

    def test_astigmatic_wedgelist_reaches_ctf(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", STOPGAP_ASTIGMATIC))
        parameters = series.ctf_parameters()
        np.testing.assert_allclose(parameters["defocus"], [30000.0, 31000.0])
        assert "defocus_delta" not in parameters
        assert "astigmatism_angle" not in parameters

    def test_optics_units_converted(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", STOPGAP_ASTIGMATIC))
        assert series.acceleration_voltage == 300.0
        assert series.spherical_aberration == 2.7e7
        assert series.amplitude_contrast == 0.07

    def test_isotropic_wedgelist_read(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", STOPGAP_ISOTROPIC))
        np.testing.assert_allclose(series.defocus, [30000.0, 31000.0])
        assert series.defocus_delta is None or np.allclose(series.defocus_delta, 0.0)

    def test_paired_columns_override_single(self):
        both = (
            STOPGAP_ASTIGMATIC.replace("_defocus1\n", "_defocus\n_defocus1\n")
            .replace("3.0 3.10", "3.0 9.99 3.10")
            .replace("6.0 3.20", "6.0 9.99 3.20")
        )
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", both))
        np.testing.assert_allclose(series.defocus, [30000.0, 31000.0])

    def test_wedgelist_without_exposure(self):
        doseless = STOPGAP_ISOTROPIC.replace("_exposure\n", "")
        doseless = doseless.replace("-60.0 3.0 ", "-60.0 ")
        doseless = doseless.replace("-57.0 6.0 ", "-57.0 ")
        assert "_exposure" not in doseless
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", doseless))
        assert series.exposure is None
        np.testing.assert_allclose(series.geometry.angles, [-60.0, -57.0])
        np.testing.assert_allclose(series.defocus, [30000.0, 31000.0])

    def test_inconsistent_optics_rejected(self):
        varying = STOPGAP_ISOTROPIC.replace("3.10 300.0", "3.10 200.0")
        with tempfile.TemporaryDirectory() as d:
            path = _write(d, "ts.star", varying)
            with pytest.raises(ValueError):
                TiltSeries.from_file(path)


RELION_TILT_SERIES = """
data_TS_01

loop_
_rlnTomoNominalStageTiltAngle
_rlnMicrographPreExposure
_rlnDefocusU
_rlnDefocusV
_rlnDefocusAngle
_rlnPhaseShift
-60.0 0.0 31000.0 29000.0 30.0 90.0
-57.0 3.0 32000.0 30000.0 30.0 90.0
"""


class TestRelionPhaseShift:
    def test_phase_shift_read_in_degrees(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(d, "ts.star", RELION_TILT_SERIES)
            series = TiltSeries.from_file(path)
        assert series.phase_shift is not None
        np.testing.assert_allclose(series.phase_shift, [90.0, 90.0])

    def test_missing_phase_shift_is_unset(self):
        without = "\n".join(
            line for line in RELION_TILT_SERIES.splitlines() if line != "_rlnPhaseShift"
        ).replace(" 30.0 90.0", " 30.0")
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", without))
        assert series.phase_shift is None
        np.testing.assert_allclose(series.astigmatism_angle, [30.0, 30.0])


# Modelled on the RELION test project, tilt_series/220728_TS_01.star. Its
# _rlnTomoYTilt is the nominal tilt plus a solved 9.02 degree specimen pretilt.
RELION_ALIGNED = """
data_TS_01

loop_
_rlnTomoNominalStageTiltAngle
_rlnTomoNominalTiltAxisAngle
_rlnMicrographPreExposure
_rlnDefocusU
_rlnDefocusV
_rlnDefocusAngle
_rlnTomoXTilt
_rlnTomoYTilt
_rlnTomoZRot
0.00100 85.0 0.0 39424.76 38845.81 55.762489 0.0 9.02 85.267461
3.00113 85.0 3.0 39158.60 38873.54 -82.98737 0.0 12.02 85.275607
-2.99863 85.0 6.0 39430.15 39249.85 -0.70650 0.0 6.02 85.259464
"""

# Before AlignTiltSeries, RELION states only the nominal columns.
RELION_UNALIGNED = (
    "\n".join(
        line
        for line in RELION_ALIGNED.splitlines()
        if not line.startswith(("_rlnTomoXTilt", "_rlnTomoYTilt", "_rlnTomoZRot"))
    )
    .replace(" 0.0 9.02 85.267461", "")
    .replace(" 0.0 12.02 85.275607", "")
    .replace(" 0.0 6.02 85.259464", "")
)

RELION_INDEX = """
data_global

loop_
_rlnTomoName
_rlnTomoTiltSeriesStarFile
_rlnVoltage
_rlnSphericalAberration
_rlnAmplitudeContrast
220728_TS_01 tilt_series_metadata/tilt_series/220728_TS_01.star 300.0 2.7 0.1
220728_TS_03 tilt_series_metadata/tilt_series/220728_TS_03.star 300.0 2.7 0.1
"""


# Four tilts of the RELION test project, tilt_series/220728_TS_01.star, with
# the projection matrices RELION wrote beside its angles.
RELION_PROJECTED = """
data_TS_01

loop_
_rlnTomoNominalStageTiltAngle
_rlnTomoNominalTiltAxisAngle
_rlnMicrographPreExposure
_rlnDefocusU
_rlnDefocusV
_rlnDefocusAngle
_rlnTomoXTilt
_rlnTomoYTilt
_rlnTomoZRot
_rlnTomoProjZ
-59.99860 85.0 117.0 6200.37 5408.53 -0.04692 0.0 -50.98 85.076774 [0.776926219463,0,0.62959164381,-2498.23990464]
0.001000 85.0 0.0 39424.76 38845.81 55.762489 0.0 9.02 85.267461 [-0.156779229641,0,0.987633645535,-1167.89200902]
60.000600 85.0 120.0 13222.28 12879.91 -44.62485 0.0 69.02 85.635595 [-0.933705449104,0,0.358042091131,1330.34776151]
3.001130 85.0 3.0 39158.60 38873.54 -82.98737 0.0 12.02 85.275607 [-0.208253115416,0,0.978074967861,-1050.60622096]
"""


class TestRelionGeometry:
    def test_beam_follows_relions_projection_matrices(self):
        # The third row of RELION's projection is the beam in the volume.
        beam = [
            [float(v) for v in line.split()[-1].strip("[]").split(",")[:3]]
            for line in RELION_PROJECTED.splitlines()
            if line.endswith("]")
        ]
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", RELION_PROJECTED))
        geometry = series.geometry
        np.testing.assert_allclose(
            geometry.rotations()[:, :, geometry.beam_axis], beam, atol=1e-4
        )

    def test_refined_columns_preferred(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", RELION_ALIGNED))
        np.testing.assert_allclose(series.geometry.angles, [-9.02, -12.02, -6.02])
        np.testing.assert_allclose(
            series.geometry.axis_angle, [85.267461, 85.275607, 85.259464]
        )

    def test_unaligned_file_uses_nominal_columns(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", RELION_UNALIGNED))
        np.testing.assert_allclose(
            series.geometry.angles, [-0.001, -3.00113, 2.99863], rtol=1e-5
        )
        np.testing.assert_allclose(series.geometry.axis_angle, [85.0, 85.0, 85.0])

    def test_x_tilt_sets_level_angle(self):
        leveled = (
            RELION_ALIGNED.replace(" 0.0 9.02 ", " 1.5 9.02 ")
            .replace(" 0.0 12.02 ", " 1.5 12.02 ")
            .replace(" 0.0 6.02 ", " 1.5 6.02 ")
        )
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", leveled))
        assert series.geometry.level_x == 1.5

    def test_varying_x_tilt_averaged(self):
        varying = RELION_ALIGNED.replace(" 0.0 12.02 ", " 1.5 12.02 ")
        refined = RELION_ALIGNED.replace(" 0.0 12.02 ", " 0.05 12.02 ")
        with tempfile.TemporaryDirectory() as d:
            with pytest.warns(UserWarning):
                series = TiltSeries.from_file(_write(d, "ts.star", varying))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                close = TiltSeries.from_file(_write(d, "close.star", refined))
        assert series.geometry.level_x == pytest.approx(0.5)
        assert close.geometry.level_x == pytest.approx(0.05 / 3)

    def test_astigmatism_converted_to_volume_frame(self):
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", RELION_ALIGNED))
        series.require_complete()
        np.testing.assert_allclose(
            series.astigmatism_volume_frame(),
            np.subtract(
                [55.762489, -82.98737, -0.70650],
                [85.267461, 85.275607, 85.259464],
            ),
            rtol=1e-5,
        )


class TestRelionOptics:
    def test_per_tilt_optics_ignored(self):
        with_optics = (
            RELION_ALIGNED.replace(
                "_rlnTomoZRot\n", "_rlnTomoZRot\n_rlnSphericalAberration\n"
            )
            .replace(" 85.267461\n", " 85.267461 2.7\n")
            .replace(" 85.275607\n", " 85.275607 2.7\n")
            .replace(" 85.259464\n", " 85.259464 2.7\n")
        )
        with tempfile.TemporaryDirectory() as d:
            series = TiltSeries.from_file(_write(d, "ts.star", with_optics))
        assert series.spherical_aberration is None

    def test_project_index_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(d, "tilt_series.star", RELION_INDEX)
            with pytest.raises(ValueError):
                TiltSeries.from_file(path)


class TestCtfParameters:
    def _series(self, **kwargs):
        geometry = TiltGeometry(
            np.array([-30.0, 0.0, 30.0]),
            tilt_axis="y",
            beam="z",
            axis_angle=np.full(3, 85.0),
        )
        fields = {
            "defocus": np.full(3, 30000.0),
            "defocus_delta": np.full(3, 500.0),
            "astigmatism_angle": np.full(3, 20.0),
            "phase_shift": np.full(3, 90.0),
            "acceleration_voltage": 300.0,
        }
        fields.update(kwargs)
        return TiltSeries(geometry=geometry, **fields)

    def test_angles_returned_in_radians(self):
        parameters = self._series().ctf_parameters()
        np.testing.assert_allclose(
            parameters["phase_shift"], np.full(3, np.pi / 2), rtol=1e-6
        )

    def test_astigmatism_uses_volume_frame(self):
        parameters = self._series().ctf_parameters()
        np.testing.assert_allclose(
            parameters["astigmatism_angle"], np.full(3, np.radians(-65.0)), rtol=1e-6
        )

    def test_defocus_columns_preserve_units(self):
        parameters = self._series().ctf_parameters()
        np.testing.assert_allclose(parameters["defocus"], np.full(3, 30000.0))
        np.testing.assert_allclose(parameters["defocus_delta"], np.full(3, 500.0))
        assert parameters["acceleration_voltage"] == 300.0

    def test_unstated_field_is_absent(self):
        parameters = self._series(phase_shift=None, defocus_delta=None).ctf_parameters()
        assert "phase_shift" not in parameters
        assert "defocus_delta" not in parameters
        assert "spherical_aberration" not in parameters

    def test_incomplete_record_rejected(self):
        series = TiltSeries(defocus=np.full(3, 30000.0))
        with pytest.raises(ValueError):
            series.ctf_parameters()

    def test_ctf_dataclass_fields_preserved(self):
        parameters = self._series(
            spherical_aberration=2.7e7, amplitude_contrast=0.07
        ).ctf_parameters()
        assert set(parameters) == {
            "defocus",
            "defocus_delta",
            "astigmatism_angle",
            "phase_shift",
            "acceleration_voltage",
            "spherical_aberration",
            "amplitude_contrast",
        }


def test_unused_tilts_dropped_from_all_columns():
    series = TiltSeries(
        geometry=TiltGeometry([-30.0, 0.0, 30.0], axis_angle=[85.0, 86.0, 87.0]),
        exposure=[1.0, 2.0, 3.0],
        defocus=[1e4, 2e4, 3e4],
        use_tilt=[True, False, True],
    ).used()

    np.testing.assert_array_equal(series.geometry.angles, [-30.0, 30.0])
    np.testing.assert_array_equal(series.geometry.axis_angle, [85.0, 87.0])
    np.testing.assert_array_equal(series.exposure, [1.0, 3.0])
    np.testing.assert_array_equal(series.defocus, [1e4, 3e4])
    assert series.use_tilt is None
