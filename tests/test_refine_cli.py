"""
Tests for ``pytme refine``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import io
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mrcfile
import numpy as np
import pytest

from tme.io import Density, Frame, PoseTable

pytestmark = pytest.mark.usefixtures("cli_compilation_cache")

REPO = Path(__file__).resolve().parent.parent

# Keep the planted corner at least eight voxels from each face for the patch margin.
BOX = 10
SHAPE = (44, 42, 40)
OFFSET = (16, 15, 14)
TARGET_ORIGIN = (13.0, 7.0, 5.0)


@pytest.fixture
def in_process_cli(monkeypatch):
    from tme.cli._common import _LevelFormatter
    from tme.cli.refine import main

    def invoke(command, *argv, cwd):
        assert command == "refine"
        output = io.StringIO()
        handler = logging.StreamHandler(output)
        handler.setFormatter(_LevelFormatter())
        logger = logging.getLogger("tme")
        with monkeypatch.context() as patch:
            patch.chdir(cwd)
            patch.setattr(sys, "argv", ["pytme_refine", *argv])
            patch.setattr(logger, "handlers", [handler])
            patch.setattr(logger, "level", logger.level)
            patch.setattr(logger, "propagate", False)
            main()
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr=output.getvalue())

    return invoke


@pytest.fixture
def cli_refinement(monkeypatch):
    from tme.runtime import refine

    state = SimpleNamespace(failed=(), calls=[])

    def run(target, template, mask, poses, plan, **kwargs):
        state.calls.append((poses, kwargs))
        n = len(poses.translation)
        success = np.ones(n, bool)
        success[list(state.failed)] = False
        scores = np.where(success, np.arange(n, dtype=np.float32) + 1, np.nan)
        return refine.RefineResult(poses, scores, success, np.zeros(n, bool))

    monkeypatch.setattr(refine, "run", run)
    return state


def _write(path, array, spacing=5.0, origin=None):
    with mrcfile.new(str(path), overwrite=True) as handle:
        handle.set_data(np.asarray(array, dtype=np.float32))
        handle.voxel_size = spacing
        if origin is not None:
            handle.header.origin = tuple(origin)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    from tme._testing.fixtures import blob_template

    out = tmp_path_factory.mktemp("refine")
    rng = np.random.default_rng(3)
    template = blob_template(BOX, seed=8, ndim=3)
    target = np.zeros(SHAPE, dtype=np.float32)
    target[tuple(slice(o, o + BOX) for o in OFFSET)] = template
    target += rng.normal(scale=0.05 * template.std(), size=SHAPE)

    # Write origins in the frame returned by the MRC reader.
    corner = tuple(int(x) for x in np.asarray(OFFSET)[::-1])
    # Nonzero origins catch lost metadata. Shifting both keeps the docking offset.
    _write(out / "target.mrc", target, origin=TARGET_ORIGIN)
    template_origin = tuple(5.0 * c + t for c, t in zip(corner, TARGET_ORIGIN))
    _write(out / "template.mrc", template, origin=template_origin)
    center = tuple(float(c + BOX // 2) for c in corner)
    return out, center


@pytest.fixture(scope="module")
def planted_at_a_face(tmp_path_factory):
    from tme._testing.fixtures import blob_template

    out = tmp_path_factory.mktemp("refine_face")
    rng = np.random.default_rng(3)
    template = blob_template(BOX, seed=8, ndim=3)
    offset = (OFFSET[0], OFFSET[1], 1)
    target = np.zeros(SHAPE, dtype=np.float32)
    target[tuple(slice(o, o + BOX) for o in offset)] = template
    target += rng.normal(scale=0.05 * template.std(), size=SHAPE)

    _write(out / "target.mrc", target)
    _write(out / "template.mrc", template)
    corner = tuple(int(x) for x in np.asarray(offset)[::-1])
    return out, tuple(float(c + BOX // 2) for c in corner)


def _picks(path, translations, scores=None, frame=None, blocks=None):
    n = len(translations)
    if scores is None:
        scores = np.full(n, 0.5, dtype=np.float32)
    PoseTable.from_arrays(
        translations=np.asarray(translations, dtype=np.float32),
        angles=np.zeros((n, 3), dtype=np.float32),
        columns={"_pytmeScore": np.asarray(scores, dtype=np.float32)},
        frame=frame,
        blocks=blocks,
    ).to_file(str(path))


def _columns(path):
    from tme.io.star import read_star

    return list(read_star(path)["data_particles"])


def test_refine_writes_output(planted, tmp_path, pytme):
    inputs, center = planted
    picks, out = tmp_path / "picks.star", tmp_path / "refined.star"
    _picks(picks, [np.add(center, [0.6, -0.4, 0.5]), center])

    result = pytme(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--poses",
        str(picks),
        "--search-radius",
        "15",
        "--steps",
        "100",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()
    assert not out.with_name(out.name + ".partial").exists()

    refined = PoseTable.from_file(str(out))
    started = PoseTable.from_file(str(picks))
    assert len(refined) == 2
    assert np.all(
        np.linalg.norm(refined.translations - np.asarray(center), axis=1) < 0.1
    )
    assert np.all(np.isfinite(refined.scores))
    # Different starting errors catch one shift applied to every particle.
    shift = np.linalg.norm(refined.translations - started.translations, axis=1)
    assert shift[0] > 0.5 > shift[1]
    assert _columns(out) == _columns(picks)


def test_refine_docks_without_input_poses(planted, tmp_path, pytme):
    inputs, center = planted
    out = tmp_path / "docked.star"
    result = pytme(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--search-radius",
        "15",
        "--steps",
        "60",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    docked = PoseTable.from_file(str(out))
    assert len(docked) == 1
    assert np.linalg.norm(docked.translations[0] - np.asarray(center)) < 0.1
    assert float(docked.scores[0]) > 0.9


def test_refine_records_target_without_input_star(
    planted, tmp_path, in_process_cli, cli_refinement
):
    inputs, _ = planted
    out = tmp_path / "docked.star"
    result = in_process_cli(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--search-radius",
        "15",
        "--steps",
        "10",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    table = PoseTable.from_file(str(out))
    target = Density.from_file(str(inputs / "target.mrc"))
    assert table.blocks == {}
    assert table.frame == Frame(target.shape, target.spacing, target.origin)


def test_refine_places_picks_on_crop_and_preserves_blocks(
    planted, tmp_path, in_process_cli, cli_refinement
):
    inputs, center = planted
    source = Density.from_file(str(inputs / "target.mrc"))
    nx, ny, nz = source.shape
    cropped = source.adjust_box((slice(4, nx), slice(0, ny), slice(0, nz)))
    target_path = tmp_path / "cropped.mrc"
    cropped.to_file(str(target_path))
    picks, out = tmp_path / "picks.star", tmp_path / "overwritten.star"
    _picks(
        picks,
        [center],
        frame=Frame(source.shape, source.spacing, source.origin),
        blocks={"data_optics": {"_rlnOpticsGroupName": "opticsGroup1"}},
    )

    result = in_process_cli(
        "refine",
        "-m",
        str(target_path),
        "-i",
        str(inputs / "template.mrc"),
        "--poses",
        str(picks),
        "--search-radius",
        "15",
        "--steps",
        "10",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    table = PoseTable.from_file(str(out))
    assert table.frame == Frame(cropped.shape, cropped.spacing, cropped.origin)
    np.testing.assert_array_equal(
        table.to_voxels().translations, [np.subtract(center, (4, 0, 0))]
    )
    assert table.blocks == {"data_optics": {"_rlnOpticsGroupName": ["opticsGroup1"]}}


def test_overhanging_particle_refines_with_padding(planted_at_a_face, tmp_path, pytme):
    inputs, center = planted_at_a_face
    picks, out = tmp_path / "face.star", tmp_path / "face_refined.star"
    _picks(picks, [np.add(center, [0.0, 0.0, 0.5])])

    result = pytme(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--poses",
        str(picks),
        "--search-radius",
        "10",
        "--steps",
        "60",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    refined = PoseTable.from_file(str(out))
    assert len(refined) == 1
    assert np.isfinite(refined.scores[0])
    assert np.linalg.norm(refined.translations[0] - np.asarray(center)) < 0.1


def test_small_search_radius_flags_boundary(planted, tmp_path, pytme):
    inputs, center = planted
    picks, out = tmp_path / "far.star", tmp_path / "far_refined.star"
    far = np.add(center, [5.0, 0.0, 0.0])
    _picks(picks, [center, far])

    result = pytme(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--poses",
        str(picks),
        "--search-radius",
        "5",
        "--steps",
        "60",
        "--lr",
        "0.25",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    refined = PoseTable.from_file(str(out))
    assert np.isnan(refined.scores[1])
    assert np.allclose(refined.translations[1], far)


def test_partial_refinement_failure_completes(
    planted, tmp_path, in_process_cli, cli_refinement, monkeypatch
):
    inputs, center = planted
    picks, out = tmp_path / "mixed.star", tmp_path / "mixed_refined.star"
    _picks(picks, [center, (2.0, center[1], center[2])])

    # Otherwise the first main() of a worker routes the warning into logging.
    monkeypatch.setattr("logging.captureWarnings", lambda capture: None)
    cli_refinement.failed = (1,)
    with pytest.warns(UserWarning):
        result = in_process_cli(
            "refine",
            "-m",
            str(inputs / "target.mrc"),
            "-i",
            str(inputs / "template.mrc"),
            "--poses",
            str(picks),
            "--search-radius",
            "10",
            "--steps",
            "40",
            "-o",
            str(out),
            cwd=tmp_path,
        )
    assert result.returncode == 0, result.stderr
    scores = PoseTable.from_file(str(out)).scores
    assert np.isfinite(scores[0]) and np.isnan(scores[1])


@pytest.fixture(scope="module")
def planted_model(tmp_path_factory):
    """The target origin puts the model coordinates on the plant."""
    from tme.io import Density, Structure

    out = tmp_path_factory.mktemp("refine_model")
    cif = REPO / "tests" / "data" / "Structures" / "5khe.cif"
    spacing = 4.0

    density = Structure.from_file(str(cif)).to_density(spacing=spacing, center=True)
    rng = np.random.default_rng(5)
    target = np.zeros(tuple(3 * x for x in density.shape), np.float32)
    start = (12, 10, 10)
    target[tuple(slice(s, s + n) for s, n in zip(start, density.shape))] = density.data
    target += rng.normal(scale=0.05 * density.data.std(), size=target.shape)

    origin = np.subtract(density.origin, np.multiply(start, spacing))
    Density(target, origin=tuple(origin), spacing=(spacing,) * 3).to_file(
        str(out / "target.mrc")
    )
    center = tuple(float(c) for c in np.add(start, np.floor_divide(density.shape, 2)))
    return out, str(cif), center, density.shape


def test_refine_reads_an_atomic_model(planted_model, tmp_path, pytme):
    inputs, cif, center, _ = planted_model
    picks, out = tmp_path / "picks.star", tmp_path / "refined.star"
    _picks(picks, [np.add(center, [0.7, -0.5, 0.4])])

    result = pytme(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        cif,
        "--poses",
        str(picks),
        "--search-radius",
        "15",
        "--steps",
        "100",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    refined = PoseTable.from_file(str(out))
    assert len(refined) == 1
    assert np.linalg.norm(refined.translations[0] - np.asarray(center)) < 0.2
    # Require movement so returning the initial pose cannot pass.
    started = PoseTable.from_file(str(picks))
    assert (
        float(np.linalg.norm(refined.translations[0] - started.translations[0])) > 0.5
    )


def test_refine_docks_atomic_model_at_native_coordinates(
    planted_model, tmp_path, pytme
):
    inputs, cif, center, _ = planted_model
    out = tmp_path / "docked.star"
    result = pytme(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        cif,
        "--search-radius",
        "15",
        "--steps",
        "60",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    docked = PoseTable.from_file(str(out))
    assert len(docked) == 1
    assert np.linalg.norm(docked.translations[0] - np.asarray(center)) < 0.2
    assert float(docked.scores[0]) > 0.9


def test_score_uses_interpolation_order(planted, tmp_path, pytme):
    inputs, center = planted
    picks = tmp_path / "picks.star"
    _picks(picks, [np.add(center, [0.6, -0.4, 0.5])])

    initial = {}
    for order in (1, 3):
        out = tmp_path / f"order{order}.star"
        result = pytme(
            "refine",
            "-m",
            str(inputs / "target.mrc"),
            "-i",
            str(inputs / "template.mrc"),
            "--poses",
            str(picks),
            "--search-radius",
            "15",
            "--steps",
            "1",
            "--interpolation-order",
            str(order),
            "-o",
            str(out),
            cwd=tmp_path,
        )
        assert result.returncode == 0, result.stderr
        initial[order] = float(PoseTable.from_file(str(out)).scores[0])

    assert initial[1] != initial[3], "--interpolation-order did not reach the score"


def test_target_inversion_preserves_pose(planted, tmp_path, pytme):
    inputs, center = planted
    flipped = tmp_path / "flipped.mrc"
    with mrcfile.open(str(inputs / "target.mrc")) as handle:
        _write(flipped, -np.asarray(handle.data), origin=TARGET_ORIGIN)

    picks = tmp_path / "picks.star"
    _picks(picks, [np.add(center, [0.6, -0.4, 0.5])])

    poses = {}
    for name, target, extra in (
        ("plain", inputs / "target.mrc", []),
        ("flipped", flipped, ["--invert-target-contrast"]),
    ):
        out = tmp_path / f"{name}.star"
        result = pytme(
            "refine",
            "-m",
            str(target),
            "-i",
            str(inputs / "template.mrc"),
            "--poses",
            str(picks),
            "--search-radius",
            "15",
            "--steps",
            "60",
            "-o",
            str(out),
            *extra,
            cwd=tmp_path,
        )
        assert result.returncode == 0, result.stderr
        poses[name] = PoseTable.from_file(str(out)).translations[0]

    np.testing.assert_allclose(poses["plain"], poses["flipped"], atol=1e-3)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--min-score", "0.1"], id="min-score-is-gone"),
        pytest.param(["--interpolation-order", "0"], id="interpolation-order-zero"),
    ],
)
def test_invalid_flag_rejected(argv, planted, tmp_path):
    from tme.cli.refine import parse_args

    inputs, center = planted
    picks = tmp_path / "picks.star"
    _picks(picks, [center])
    with pytest.raises(SystemExit) as excinfo:
        parse_args(
            [
                "-m",
                str(inputs / "target.mrc"),
                "-i",
                str(inputs / "template.mrc"),
                "--poses",
                str(picks),
                "--search-radius",
                "15",
                "-o",
                str(tmp_path / "unused.star"),
                *argv,
            ]
        )
    assert excinfo.value.code == 2
    assert not (tmp_path / "unused.star").exists()


@pytest.mark.parametrize(
    "flag, kwarg",
    [
        pytest.param("--lr", "lr", id="step-size"),
        pytest.param("--tolerance", "tol", id="tolerance"),
    ],
)
def test_lengths_convert_from_angstrom_to_voxels(
    flag, kwarg, planted, tmp_path, monkeypatch, cli_refinement
):
    inputs, center = planted
    picks, out = tmp_path / "p.star", tmp_path / "p_refined.star"
    _picks(picks, [center])

    from tme.cli.refine import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "pytme",
            "-m",
            str(inputs / "target.mrc"),
            "-i",
            str(inputs / "template.mrc"),
            "--poses",
            str(picks),
            "--search-radius",
            "10",
            "--steps",
            "5",
            flag,
            "1.0",
            "-o",
            str(out),
        ],
    )
    main()

    assert len(cli_refinement.calls) == 1
    assert cli_refinement.calls[0][1][kwarg] == pytest.approx(0.2)


@pytest.mark.parametrize(
    "radius, voxels",
    [
        pytest.param(12, 2, id="angstrom-not-voxels"),
        pytest.param(2, 1, id="sub-voxel-reaches-one"),
        pytest.param(15, 3, id="exact-multiple-gains-none"),
    ],
)
def test_search_radius_uses_angstrom(
    radius, voxels, planted, tmp_path, in_process_cli, cli_refinement
):
    inputs, center = planted
    picks, out = tmp_path / "p.star", tmp_path / "p_refined.star"
    _picks(picks, [center])

    in_process_cli(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--poses",
        str(picks),
        "--search-radius",
        str(radius),
        "--steps",
        "10",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert len(cli_refinement.calls) == 1
    assert cli_refinement.calls[0][1]["search_radius"] == voxels


ARETOMO3_ANGLES = "-30.0 1 0.0\n0.0 2 2.0\n30.0 3 4.0\n"
ARETOMO3_CTF = """# Columns: #1 micrograph number; #2 defocus1 [Angstroms]; #3 defocus2 [Angstroms]; #4 azimuth of astigmatism [deg]; #5 additional phase shift [rad]; #6 cross-correlation; #7 spacing [Angstroms]; #8 dfHand
1.000000 30000.000000 29500.000000 0.000000 0.000000 0.150000 5.000000 -1.000000
2.000000 30500.000000 30000.000000 0.000000 0.000000 0.150000 5.000000 -1.000000
3.000000 31000.000000 30500.000000 0.000000 0.000000 0.150000 5.000000 -1.000000
"""


def test_per_tilt_ctf_uses_particle_position(
    planted, tmp_path, monkeypatch, cli_refinement
):
    from tme.cli import refine as refine_script

    data, center = planted
    picks = tmp_path / "picks.star"
    translations = np.array([center, np.add(center, (0.0, 0.0, 3.0))], dtype=np.float64)
    _picks(picks, translations)

    angles, ctf = tmp_path / "ts.tlt", tmp_path / "ts_CTF.txt"
    angles.write_text(ARETOMO3_ANGLES)
    ctf.write_text(ARETOMO3_CTF)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pytme_refine",
            "--target",
            str(data / "target.mrc"),
            "--template",
            str(data / "template.mrc"),
            "--poses",
            str(picks),
            "--output",
            str(tmp_path / "refined.star"),
            "--search-radius",
            "10",
            "--steps",
            "2",
            "--interpolation-order",
            "1",
            "--tilt-file",
            str(angles),
            str(ctf),
        ],
    )

    refine_script.main()

    assert len(cli_refinement.calls) == 1
    positions = cli_refinement.calls[0][1]["particle_args"]["centered_position"]
    # Use the command's coordinate frame after the MRC axis reversal.
    from tme.io import Density

    target_shape = Density.from_file(str(data / "target.mrc"), use_memmap=True).shape
    expected = translations - np.asarray(target_shape, np.float64) // 2

    np.testing.assert_allclose(positions, expected)
    assert not np.allclose(positions[0], positions[1]), (
        "both particles got one position"
    )


def test_output_adds_star_suffix(planted, tmp_path):
    from tme.cli.refine import parse_args

    inputs, center = planted
    args = parse_args(
        [
            "-m",
            str(inputs / "target.mrc"),
            "-i",
            str(inputs / "template.mrc"),
            "--search-radius",
            "15",
            "-o",
            str(tmp_path / "refined"),
        ]
    )
    assert args.output == str(tmp_path / "refined.star")


def test_refine_clears_applied_relion4_origins(
    planted, tmp_path, in_process_cli, cli_refinement
):
    inputs, center = planted
    picks, out = tmp_path / "shifted.star", tmp_path / "shifted_refined.star"
    shift = {f"_rlnOrigin{x}Angst": np.array([20.0]) for x in "XYZ"}
    PoseTable.from_arrays(
        np.asarray([center], dtype=np.float32), np.zeros((1, 3)), columns=shift
    ).to_file(str(picks))

    result = in_process_cli(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--poses",
        str(picks),
        "--search-radius",
        "15",
        "--steps",
        "10",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert not set(shift) & set(PoseTable.from_file(str(out)).columns)


def test_coordinate_scale_unbins_picks(
    planted, tmp_path, in_process_cli, cli_refinement
):
    inputs, center = planted
    picks, out = tmp_path / "binned.star", tmp_path / "binned_refined.star"
    _picks(picks, [np.divide(center, 2)])

    result = in_process_cli(
        "refine",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--poses",
        str(picks),
        "--coordinate-scale",
        "2",
        "--search-radius",
        "15",
        "--steps",
        "10",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    refined = PoseTable.from_file(str(out)).translations[0]
    assert np.linalg.norm(refined - np.asarray(center)) < 1.0
