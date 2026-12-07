"""
Tests for ``setup_filter`` and the files ``--tilt-file`` takes.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
from dataclasses import replace

import numpy as np
import pytest

from tme import filters
from tme.cli import _common as cli


def _args(tilt_weighting):
    parser = argparse.ArgumentParser()
    cli.add_filter_arguments(parser)
    args = parser.parse_args([])
    args.tilt_weighting = tilt_weighting
    return args


@pytest.fixture(params=["aretomo", "custom"])
def tilt_file(tmp_path, request):
    angles = (-60.0, -30.0, 0.0, 30.0, 60.0)
    if request.param == "aretomo":
        path = tmp_path / "tilt.tlt"
        rows = [f"{a:.1f} {i + 1} 1.0" for i, a in enumerate(angles)]
    else:
        path = tmp_path / "tilt.txt"
        rows = ["# fields: angle exposure"]
        rows += [f"{a:.1f} {i:.1f}" for i, a in enumerate(angles)]
    path.write_text("\n".join(rows))
    return str(path)


def _template_filters(args, tilt_file):
    args.tilt_file = [tilt_file]
    template_filter, _ = cli.setup_filter(
        args,
        cli.load_tilt_series(args.tilt_file),
        template_shape=(16, 16, 16),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros((16, 16, 16), dtype=np.float32),
    )
    return template_filter.transforms


@pytest.mark.parametrize("tilt_weighting", ["relion", "grigorieff"])
def test_tilt_angles_file_keeps_a_per_tilt_wedge(tilt_file, tilt_weighting):
    args = _args(tilt_weighting)
    transforms = _template_filters(args, tilt_file)
    wedge_like = [
        t
        for t in transforms
        if isinstance(t, (filters.Wedge, filters.WedgeReconstructed))
    ]
    assert any(type(t) is filters.Wedge for t in wedge_like), (
        f"expected a per-tilt Wedge for tilt_weighting={tilt_weighting!r}, got "
        f"{[type(t).__name__ for t in wedge_like]}"
    )


@pytest.mark.parametrize("tilt_weighting", ["binary", "angle"])
def test_tilt_angles_file_collapses_for_angle_and_binary(tilt_file, tilt_weighting):
    args = _args(tilt_weighting)
    transforms = _template_filters(args, tilt_file)
    wedge_like = [
        t
        for t in transforms
        if isinstance(t, (filters.Wedge, filters.WedgeReconstructed))
    ]
    assert wedge_like, "expected a wedge filter in the template chain"
    assert all(type(t) is filters.WedgeReconstructed for t in wedge_like), (
        f"expected collapse to WedgeReconstructed for tilt_weighting={tilt_weighting!r}, "
        f"got {[type(t).__name__ for t in wedge_like]}"
    )
    np.testing.assert_allclose(
        sorted(np.asarray(wedge_like[0].geometry.tilt_angles(), dtype=float)),
        [-60.0, -30.0, 0.0, 30.0, 60.0],
    )


XML_WITH_UNUSED_TILT = """<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False">
  <Angles>-30
0
30</Angles>
  <Dose>0
2
4</Dose>
  <UseTilt>True
False
True</UseTilt>
</TiltSeries>
"""


def test_unused_tilt_excluded_from_wedge(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_WITH_UNUSED_TILT)

    transforms = _template_filters(_args("angle"), str(path))
    wedge = next(t for t in transforms if type(t) is filters.WedgeReconstructed)

    assert wedge.geometry.n_tilts == 2
    np.testing.assert_allclose(np.asarray(wedge.weights, dtype=float), [0.0, 4.0])


# (--wedge-axes value, rotation axis, beam axis). The flag names the beam and
# the sweep, not the rotation axis.
WEDGE_AXES_CASES = [
    ("2,0", 1, 2),
    ("2,1", 0, 2),
    ("0,2", 1, 0),
    ("1,0", 2, 1),
]


@pytest.mark.parametrize("value,rotation,beam", WEDGE_AXES_CASES)
def test_wedge_axes_specifies_beam_and_sweep(value, rotation, beam):
    wedge_axes = tuple(int(i) for i in value.split(","))
    geometry = cli.geometry_from_wedge_axes(wedge_axes, [-60.0, 0.0, 60.0])

    assert geometry.rotation_axis == rotation
    assert geometry.beam_axis == beam
    assert geometry.sweep_axis == wedge_axes[1]
    assert geometry.n_tilts == 3


def test_wedge_axes_rejects_a_repeated_axis():
    with pytest.raises(ValueError):
        cli.geometry_from_wedge_axes((2, 2), [0.0])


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


def test_ctf_file_alone_builds_a_geometry(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_WITH_CTF)

    parser = argparse.ArgumentParser()
    cli.add_filter_arguments(parser)
    args = parser.parse_args([])
    args.tilt_file = [str(path)]

    template_filter, _ = cli.setup_filter(
        args,
        cli.load_tilt_series(args.tilt_file),
        template_shape=(16, 16, 16),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros((16, 16, 16), dtype=np.float32),
    )
    out = template_filter(shape=(16, 16, 16))
    assert out["data"].shape == (16, 16, 16)


@pytest.mark.parametrize(
    "with_tilt_file",
    [pytest.param(True, id="tilt-file"), pytest.param(False, id="none")],
)
def test_tilt_file_wedge_weights_whitening(tmp_path, monkeypatch, with_tilt_file):
    path = tmp_path / "ts.xml"
    path.write_text(XML_WITH_CTF)
    args = _args(None)
    args.whiten_spectrum = True

    seen = {}
    real = filters.whitening_curve

    def spy(**kwargs):
        seen["geometry"] = kwargs.get("geometry")
        return real(**kwargs)

    monkeypatch.setattr(filters, "whitening_curve", spy)
    _filters(args, [str(path)] if with_tilt_file else [], target_shape=(32, 32, 32))

    assert "geometry" in seen, "whitening_curve was never called"
    assert (seen["geometry"] is not None) is with_tilt_file


# Nonzero angular CTF fields, since a zero cannot tell degrees from radians.
XML_WITH_NONZERO_CTF_ANGLES = """<?xml version="1.0" encoding="utf-8"?>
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
    <Param Name="PhaseShift" Value="0.5" />
    <Param Name="Amplitude" Value="0.07" />
    <Param Name="Defocus" Value="3.0" />
    <Param Name="Voltage" Value="300.0" />
    <Param Name="Cs" Value="2.7" />
    <Param Name="DefocusAngle" Value="20.0" />
    <Param Name="PixelSize" Value="1.0" />
  </CTF>
  <GridCTF>
    <Node Value="3.0" />
    <Node Value="3.1" />
    <Node Value="3.2" />
  </GridCTF>
  <GridCTFDefocusDelta>
    <Node Value="0.2" />
    <Node Value="0.2" />
    <Node Value="0.2" />
  </GridCTFDefocusDelta>
  <GridCTFPhase>
    <Node Value="0.5" />
    <Node Value="0.5" />
    <Node Value="0.5" />
  </GridCTFPhase>
  <GridCTFDefocusAngle>
    <Node Value="20.0" />
    <Node Value="20.0" />
    <Node Value="20.0" />
  </GridCTFDefocusAngle>
</TiltSeries>
"""


def test_ctf_file_filter_angles_in_radians(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_WITH_NONZERO_CTF_ANGLES)

    parser = argparse.ArgumentParser()
    cli.add_filter_arguments(parser)
    args = parser.parse_args([])
    args.tilt_weighting = None
    args.tilt_file = [str(path)]

    template_filter, _ = cli.setup_filter(
        args,
        cli.load_tilt_series(args.tilt_file),
        template_shape=(16, 16, 16),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros((16, 16, 16), dtype=np.float32),
    )
    ctf = [t for t in template_filter.transforms if isinstance(t, filters.CTF)]
    assert len(ctf) == 1, f"expected one CTF filter, got {len(ctf)}"
    ctf = ctf[0]

    # Warp states the phase shift in units of pi (Warp CTF.cs, PhaseShift).
    np.testing.assert_allclose(
        np.asarray(ctf.phase_shift, dtype=float), [np.pi / 2] * 3, atol=1e-4
    )
    # 20 degrees of astigmatism in the volume frame of an 85 degree tilt axis is -65.
    np.testing.assert_allclose(
        np.asarray(ctf.astigmatism_angle, dtype=float),
        [np.radians(-65.0)] * 3,
        atol=1e-4,
    )


def test_phase_shift_is_degrees_without_a_ctf_file():
    parser = argparse.ArgumentParser()
    cli.add_filter_arguments(parser)
    args = parser.parse_args([])
    args.tilt_weighting = None
    args.tilt_file = []
    args.defocus = 30000.0
    args.phase_shift = 30.0

    template_filter, _ = cli.setup_filter(
        args,
        cli.load_tilt_series(args.tilt_file),
        template_shape=(16, 16, 16),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros((16, 16, 16), dtype=np.float32),
    )
    ctf = [
        t for t in template_filter.transforms if isinstance(t, filters.CTFReconstructed)
    ]
    assert len(ctf) == 1, f"expected one CTFReconstructed filter, got {len(ctf)}"

    np.testing.assert_allclose(
        float(np.asarray(ctf[0].phase_shift, dtype=float)),
        np.radians(30.0),
        atol=1e-9,
    )


def test_spherical_aberration_is_given_in_mm():
    parser = argparse.ArgumentParser()
    cli.add_filter_arguments(parser)
    args = parser.parse_args(["--spherical-aberration", "2.7"])
    args.tilt_weighting = None
    args.tilt_file = []
    args.defocus = 30000.0

    template_filter, _ = cli.setup_filter(
        args,
        cli.load_tilt_series(args.tilt_file),
        template_shape=(16, 16, 16),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros((16, 16, 16), dtype=np.float32),
    )
    (ctf,) = [
        t for t in template_filter.transforms if isinstance(t, filters.CTFReconstructed)
    ]
    np.testing.assert_allclose(float(np.asarray(ctf.spherical_aberration)), 2.7e7)


# Warp writes both level attributes on every tilt series, so only nonzero values
# tell an ingested level angle from a defaulted one.
XML_LEVELLED = XML_WITH_CTF.replace(
    '<TiltSeries AreAnglesInverted="False">',
    '<TiltSeries AreAnglesInverted="False" LevelAngleX="7.5" LevelAngleY="-1.25">',
)


def test_ctf_file_level_angles_reach_the_filters(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML_LEVELLED)

    parser = argparse.ArgumentParser()
    cli.add_filter_arguments(parser)
    args = parser.parse_args([])
    args.tilt_weighting = None
    args.tilt_file = [str(path)]

    template_filter, _ = cli.setup_filter(
        args,
        cli.load_tilt_series(args.tilt_file),
        template_shape=(16, 16, 16),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros((16, 16, 16), dtype=np.float32),
    )
    geometries = [
        t.geometry for t in template_filter.transforms if getattr(t, "geometry", None)
    ]
    assert geometries, "expected at least one geometry carrying filter"
    for geometry in geometries:
        assert geometry.level_x == 7.5
        assert geometry.level_y == -1.25


class TestTiltAnglesIsAFile:
    def test_comma_range_rejected(self):
        parser = argparse.ArgumentParser()
        cli._add_tilt_file_argument(parser.add_argument_group())
        with pytest.raises(SystemExit):
            parser.parse_args(["--tilt-angles", "50,45"])

    def test_two_angle_file_is_discrete_tilts(self, tmp_path):
        # The old range form read "50,45" as (-50, 45) and drew the hull between them.
        path = tmp_path / "two.tlt"
        path.write_text("-50.0\n45.0\n")

        args = _args("binary")
        transforms = _template_filters(args, str(path))
        wedge = next(t for t in transforms if isinstance(t, filters.WedgeReconstructed))
        assert not wedge.create_continuous_wedge

        shape = (32, 32, 32)
        theirs = np.asarray(wedge(shape=shape)["data"]) > 0
        hull = (
            np.asarray(
                replace(wedge, create_continuous_wedge=True)(shape=shape)["data"]
            )
            > 0
        )
        assert theirs.sum() < 0.5 * hull.sum()


class TestReconstructionWeighting:
    @staticmethod
    def _reconstruction(args, tilt_file):
        rec = [
            t
            for t in _template_filters(args, tilt_file)
            if isinstance(t, filters.ReconstructFromTilt)
        ]
        assert len(rec) == 1, rec
        return rec[0]

    @pytest.mark.parametrize(
        "per_tilt_ctf",
        [pytest.param(False, id="wedge-alone"), pytest.param(True, id="per-tilt-ctf")],
    )
    def test_default_is_amplitude(self, tilt_file, tmp_path, per_tilt_ctf):
        path = tmp_path / "ts.xml"
        path.write_text(XML_WITH_CTF)
        source = str(path) if per_tilt_ctf else tilt_file
        args = _args("relion")
        rec = self._reconstruction(args, source)
        assert rec.reconstruction_weighting == "amplitude"

    @pytest.mark.parametrize("choice", ["uniform", "amplitude"])
    def test_flag_overrides_default(self, tmp_path, choice):
        path = tmp_path / "ts.xml"
        path.write_text(XML_WITH_CTF)
        args = _args("relion")
        args.reconstruction_weighting = choice
        assert self._reconstruction(args, str(path)).reconstruction_weighting == choice

    def test_flag_defaults_unset(self):
        parser = argparse.ArgumentParser()
        cli.add_filter_arguments(parser)
        assert parser.parse_args([]).reconstruction_weighting is None
        assert (
            parser.parse_args(
                ["--reconstruction-weighting", "uniform"]
            ).reconstruction_weighting
            == "uniform"
        )
        with pytest.raises(SystemExit):
            parser.parse_args(["--reconstruction-weighting", "count"])


# From tests/io/test_tilts.py. The header text identifies the format.
CTFFIND4 = """# Output from CTFFind version 4.1.14, run on 2020-01-01 12:00:00
# Input file: micrographs.mrc ; Number of micrographs: 3
# Pixel size: 1.350 Angstroms ; acceleration voltage: 300.0 keV ; spherical aberration: 2.70 mm ; amplitude contrast: 0.070
# Box size: 512 pixels ; resolution range: 30.0 - 5.0 Angstroms ; min defocus: 5000.0 ; max defocus: 50000.0
# Columns: #1 - micrograph number; #2 - defocus 1; #3 - defocus 2; #4 - azimuth; #5 - phase shift; #6 - cross correlation; #7 - spacing
1.000000 30000.000000 29500.000000 45.000000 0.000000 0.100000 5.000000
2.000000 30500.000000 30000.000000 45.000000 0.000000 0.100000 5.000000
3.000000 31000.000000 30500.000000 45.000000 0.000000 0.100000 5.000000
"""

# Azimuth zeroed, since a nonzero azimuth needs a tilt axis angle neither file states.
ARETOMO3_CTF_NO_ASTIGMATISM = """# Columns: #1 micrograph number; #2 defocus1 [Angstroms]; #3 defocus2 [Angstroms]; #4 azimuth of astigmatism [deg]; #5 additional phase shift [rad]; #6 cross-correlation; #7 spacing [Angstroms]; #8 dfHand
1.000000 30000.000000 29500.000000 0.000000 0.000000 0.150000 5.000000 -1.000000
2.000000 30500.000000 30000.000000 0.000000 0.000000 0.150000 5.000000 -1.000000
3.000000 31000.000000 30500.000000 0.000000 0.000000 0.150000 5.000000 -1.000000
"""


def _filters(args, paths, target_shape=(16, 16, 16)):
    args.tilt_file = list(paths)
    return cli.setup_filter(
        args,
        cli.load_tilt_series(args.tilt_file),
        template_shape=(16, 16, 16),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros(target_shape, dtype=np.float32),
    )


def test_split_tilt_pair_merged(tmp_path):
    angles = tmp_path / "ts.tlt"
    angles.write_text("-30.0 1 0.0\n0.0 2 2.0\n30.0 3 4.0\n")
    ctf = tmp_path / "ts_CTF.txt"
    ctf.write_text(ARETOMO3_CTF_NO_ASTIGMATISM)
    args = _args("binary")

    template_filter, _ = _filters(args, [str(angles), str(ctf)])

    ctf_filters = [f for f in template_filter.transforms if type(f) is filters.CTF]
    assert len(ctf_filters) == 1
    np.testing.assert_allclose(ctf_filters[0].defocus, [29750.0, 30250.0, 30750.0])
    assert ctf_filters[0].geometry.n_tilts == 3


def test_disabled_ctf_suppresses_scalar_defocus():
    args = _args(None)
    args.defocus = 30000.0
    args.ctf_correction = "none"

    template_filter, _ = _filters(args, [])

    assert template_filter is None


def test_ctf_only_tilt_file_rejected(tmp_path):
    path = tmp_path / "ctffind4.txt"
    path.write_text(CTFFIND4)
    args = _args(None)

    with pytest.raises(ValueError):
        _filters(args, [str(path)])


class TestHasPerTiltCTF:
    @staticmethod
    def _kinds(args, paths):
        template_filter, _ = _filters(args, paths)
        return [type(f) for f in template_filter.transforms]

    def test_angles_alone_disable_per_tilt_ctf(self, tilt_file):
        args = _args("binary")
        series = cli.load_tilt_series([tilt_file])

        assert cli.has_per_tilt_ctf(args, series) is False
        kinds = self._kinds(args, [tilt_file])
        assert filters.WedgeReconstructed in kinds
        assert filters.CTF not in kinds

    def test_defocus_file_requires_position(self, tmp_path):
        path = tmp_path / "ts.xml"
        path.write_text(XML_WITH_CTF)
        args = _args(None)
        series = cli.load_tilt_series([str(path)])

        assert cli.has_per_tilt_ctf(args, series) is True
        template_filter, _ = _filters(args, [str(path)])
        kinds = [type(f) for f in template_filter.transforms]
        assert filters.CTF in kinds
        assert filters.Wedge in kinds or filters.WedgeReconstructed in kinds

    def test_disabled_ctf_needs_no_particle_position(self, tmp_path):
        path = tmp_path / "ts.xml"
        path.write_text(XML_WITH_CTF)
        args = _args(None)
        args.ctf_correction = "none"
        series = cli.load_tilt_series([str(path)])

        assert cli.has_per_tilt_ctf(args, series) is False
        assert filters.CTF not in self._kinds(args, [str(path)])

    def test_scalar_defocus_uses_reconstructed_ctf(self):
        args = _args(None)
        args.defocus = 30000.0

        assert cli.has_per_tilt_ctf(args, None) is False
        kinds = self._kinds(args, [])
        assert filters.CTF not in kinds
        assert filters.CTFReconstructed in kinds


@pytest.mark.parametrize("tilt_weighting", ["angle", "relion", "grigorieff"])
def test_tilt_weighting_without_a_tilt_file_warns(tilt_weighting):
    args = _args(tilt_weighting)
    args.tilt_file = None
    with pytest.warns(UserWarning):
        cli.setup_filter(
            args,
            cli.load_tilt_series(args.tilt_file),
            template_shape=(16, 16, 16),
            spacing=(1.0, 1.0, 1.0),
            target=np.zeros((16, 16, 16), dtype=np.float32),
        )


@pytest.mark.parametrize("angles", [(30.0,), (30.0, 30.0, 30.0)])
def test_wedge_requires_distinct_tilt_angles(angles, tmp_path):
    path = tmp_path / "single.tlt"
    path.write_text("\n".join(f"{a:.1f} {i + 1} 1.0" for i, a in enumerate(angles)))
    with pytest.raises(ValueError):
        _template_filters(_args("binary"), str(path))


def test_relion_weights_are_the_stated_exposure(tilt_file):
    (wedge,) = [
        t
        for t in _template_filters(_args("relion"), tilt_file)
        if type(t) is filters.Wedge
    ]
    np.testing.assert_allclose(wedge.weights, np.arange(5))


@pytest.mark.parametrize("voltage, factor", [(300.0, 1.0), (200.0, 0.8)])
def test_grigorieff_exposure_scales_with_voltage(tilt_file, voltage, factor):
    args = _args("grigorieff")
    args.acceleration_voltage = voltage
    (wedge,) = [
        t for t in _template_filters(args, tilt_file) if type(t) is filters.Wedge
    ]
    np.testing.assert_allclose(wedge.weights, np.arange(5) / factor)


@pytest.mark.parametrize("laplace", [False, True])
def test_laplace_reaches_template_and_target(laplace):
    args = _args("binary")
    args.laplace = laplace
    chains = cli.setup_filter(
        args,
        None,
        template_shape=(8, 8, 8),
        spacing=(1.0, 1.0, 1.0),
        target=np.zeros((16, 16, 16), dtype=np.float32),
    )
    for chain in chains:
        found = chain is not None and any(
            isinstance(f, filters.Laplace) for f in chain.transforms
        )
        assert found is laplace
