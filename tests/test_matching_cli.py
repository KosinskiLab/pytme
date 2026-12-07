"""
End to end tests for ``pytme match`` and ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import re
from collections import namedtuple
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import mrcfile
import numpy as np
import pytest

from tme.core.reducer import (
    constrained,
    max_filter_peaks,
    max_over_rotations,
    max_over_translations,
    recursive_masking_peaks,
)
from tme.core.registry import SCORES
from tme.core.types import Poses
from tme.io.serialize import HDF5Sink, deserialize
from tme.runtime.match import run
from tme.runtime.plan import plan_target

pytestmark = pytest.mark.usefixtures("cli_compilation_cache")

REPO = Path(__file__).resolve().parent.parent


def _write(path, array, spacing=5.0):
    with mrcfile.new(str(path), overwrite=True) as handle:
        handle.set_data(np.asarray(array, dtype=np.float32))
        handle.voxel_size = spacing


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    from tme._testing.fixtures import planted_target

    out = tmp_path_factory.mktemp("cli")
    target, template, offset = planted_target((30, 26, 24), 8, seed=8)
    _write(out / "target.mrc", target)
    _write(out / "template.mrc", template)
    # The MRC round trip reverses the axis order.
    center = tuple(int(x) for x in np.add(offset, np.divide(template.shape, 2))[::-1])
    return out, center


@pytest.fixture(scope="module")
def matched(planted, tmp_path_factory, cli_compilation_cache, pytme):
    inputs, _ = planted
    work = tmp_path_factory.mktemp("matched")
    out = work / "out.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "90",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        cwd=work,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()
    return out


@pytest.mark.slow
def test_background_correction_uses_all_devices(planted, tmp_path, pytme):
    inputs, _ = planted
    out = tmp_path / "out.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "90",
        "--devices",
        "cpu",
        "--background-correction",
        "phase-scrambling",
        "-o",
        str(out),
        cwd=tmp_path,
        env={"JAX_NUM_CPU_DEVICES": "2"},
    )
    assert result.returncode == 0, result.stderr
    assert int(re.search(r"Target Chunks:\s+(\d+)", result.stderr).group(1)) == 2
    assert out.exists()


def test_pytme_match_finds_the_planted_particle(planted, matched):
    inputs, center = planted
    out = matched
    scores, index, rotations, mean_square, meta = deserialize(str(out))
    peak = np.unravel_index(int(np.argmax(scores)), scores.shape)
    assert tuple(int(x) for x in peak) == center
    assert float(scores[peak]) > 0.9

    assert scores.shape == index.shape
    assert 0 <= int(index[peak]) < len(rotations)
    assert float(mean_square) > 0
    assert meta.schema_version == 1
    assert meta.target_path == str(inputs / "target.mrc")
    assert meta.template_path == str(inputs / "template.mrc")
    assert meta.source_shape == scores.shape
    assert meta.crop_ratio == (1, 1)

    import h5py

    with h5py.File(out, "r") as handle:
        assert handle["value/scores"].compression is None
        assert handle["value/scores"].chunks == scores.shape
        assert handle["value/rotation_index"].compression is None


def test_pytme_pick_picks_the_planted_particle(planted, matched, tmp_path, pytme):
    _, center = planted
    out = matched

    result = pytme(
        "pick",
        "--input",
        str(out),
        "--output-format",
        "relion4",
        "--output",
        str(tmp_path / "picks.star"),
        "--n-peaks",
        "5",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    from tme.io import PoseTable

    picks = PoseTable.from_file(str(tmp_path / "picks.star"))
    assert len(picks) <= 5
    assert tuple(int(x) for x in picks.translations[0]) == center
    assert float(picks.scores[0]) > 0.9


def test_relion_formats_write_their_coordinates(matched, tmp_path, pytme):
    out = matched

    written = {}
    for fmt in ("relion4", "relion5"):
        result = pytme(
            "pick",
            "--input",
            str(out),
            "--output-format",
            fmt,
            "--output",
            str(tmp_path / f"{fmt}.star"),
            "--n-peaks",
            "3",
            cwd=tmp_path,
        )
        assert result.returncode == 0, result.stderr
        written[fmt] = (tmp_path / f"{fmt}.star").read_text()

    assert "_rlnCoordinateX" in written["relion4"]
    assert "_rlnCenteredCoordinateXAngst" in written["relion5"]


@pytest.mark.slow
def test_relion5_picks_can_be_reused_as_matching_seeds(
    planted, matched, tmp_path, pytme
):
    from tme.io import PoseTable

    inputs, center = planted
    picked = pytme(
        "pick",
        "--input",
        str(matched),
        "--output-format",
        "relion5",
        "--output",
        str(tmp_path / "picks.star"),
        "--n-peaks",
        "1",
        cwd=tmp_path,
    )
    assert picked.returncode == 0, picked.stderr
    path = tmp_path / "picks.star"
    table = PoseTable.from_file(str(path))
    assert table.space == "centered_angstroms"
    assert np.any(table.translations < 0)

    scores = _match(
        pytme,
        inputs,
        tmp_path / "seeded.hdf5",
        "--constraints",
        str(path),
        "--orientations-uncertainty",
        "1",
        cwd=tmp_path,
    )

    assert np.unravel_index(int(np.argmax(scores)), scores.shape) == center
    assert float(scores[center]) > 0.9
    accepted = np.argwhere(np.isfinite(scores))
    assert len(accepted) > 0
    assert np.all(np.linalg.norm(accepted - np.asarray(center), axis=1) <= 1)


def test_removed_dynamo_format_reports_error(tmp_path):
    from tme.io import PoseTable

    table = PoseTable.from_arrays(
        translations=np.zeros((1, 3)), angles=np.zeros((1, 3))
    )
    with pytest.raises(ValueError):
        table.to_file(str(tmp_path / "x.tbl"))
    with pytest.raises(ValueError):
        PoseTable.from_file(str(tmp_path / "x.tbl"))


@pytest.fixture(scope="module")
def planted_model(tmp_path_factory):
    from tme.io import Density, Structure

    out = tmp_path_factory.mktemp("cli_model")
    cif = REPO / "tests" / "data" / "Structures" / "5khe.cif"
    spacing = 4.0

    density = Structure.from_file(str(cif)).to_density(spacing=spacing, center=True)
    target = np.zeros(tuple(3 * x for x in density.shape), np.float32)
    start = (10, 6, 8)
    target[tuple(slice(s, s + n) for s, n in zip(start, density.shape))] = density.data
    Density(target, origin=(0.0, 0.0, 0.0), spacing=(spacing,) * 3).to_file(
        str(out / "target.mrc")
    )

    center = np.divide(np.subtract(density.shape, 1), 2)
    com = np.multiply(np.add(start, center), spacing)
    return out, str(cif), com


@pytest.fixture(scope="module")
def matched_model(planted_model, tmp_path_factory, cli_compilation_cache, pytme):
    inputs, cif, _ = planted_model
    work = tmp_path_factory.mktemp("matched-model")
    out = work / "out.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        cif,
        "-a",
        "180",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        cwd=work,
    )
    assert result.returncode == 0, result.stderr
    return out


def test_atomic_model_centered_by_default(planted_model, matched_model):
    from tme.cli._common import load_template
    from tme.io import Structure

    _, cif, _ = planted_model
    *_, meta = deserialize(str(matched_model))
    template, _ = load_template(cif, meta.spacing)

    center = np.divide(np.subtract(template.shape, 1), 2)
    box_center = np.add(template.origin, np.multiply(center, template.spacing))
    assert np.allclose(box_center, Structure.from_file(cif).center_of_mass())


@pytest.mark.slow
def test_alignment_recovers_model_position(
    planted_model, matched_model, tmp_path, pytme
):
    from tme.io import Structure

    _, cif, com = planted_model
    out = matched_model

    picks = tmp_path / "picks.star"
    assert (
        pytme(
            "pick",
            "--input",
            str(out),
            "--output-format",
            "relion4",
            "--output",
            str(tmp_path / "picks.star"),
            "--n-peaks",
            "1",
            cwd=tmp_path,
        ).returncode
        == 0
    )

    result = pytme(
        "utils",
        "align",
        "--poses",
        str(picks),
        "-i",
        cif,
        "-o",
        str(tmp_path / "aligned"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    written = sorted(tmp_path.glob("aligned_*.cif"))
    assert len(written) == 1
    placed = Structure.from_file(str(written[0])).center_of_mass()
    assert np.allclose(placed, com, atol=1.0)


def test_alignment_recovers_even_box_position(planted, matched, tmp_path, pytme):
    from tme.io import Density

    inputs, center = planted
    out = matched

    picks = tmp_path / "picks.star"
    assert (
        pytme(
            "pick",
            "--input",
            str(out),
            "--output-format",
            "relion4",
            "--output",
            str(tmp_path / "picks.star"),
            "--n-peaks",
            "1",
            cwd=tmp_path,
        ).returncode
        == 0
    )

    result = pytme(
        "utils",
        "align",
        "--poses",
        str(picks),
        "-i",
        str(inputs / "template.mrc"),
        "-o",
        str(tmp_path / "aligned"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    written = sorted(tmp_path.glob("aligned_*.mrc"))
    assert len(written) == 1
    placed = Density.from_file(str(written[0]))
    target = Density.from_file(str(inputs / "target.mrc"))
    template = Density.from_file(str(inputs / "template.mrc"))

    assert template.shape[0] % 2 == 0
    corner = np.subtract(center, np.floor_divide(template.shape, 2))
    expected = np.add(target.origin, np.multiply(corner, target.spacing))
    assert np.allclose(placed.origin, expected)

    voxel = np.divide(np.subtract(placed.origin, target.origin), target.spacing)
    region = tuple(slice(int(v), int(v) + n) for v, n in zip(voxel, placed.shape))
    assert np.corrcoef(target.data[region].ravel(), placed.data.ravel())[0, 1] > 0.95


def test_pick_model_box_matches_matching(planted_model):
    from tme.cli import _common as cli
    from tme.io import Structure

    _, cif, _ = planted_model
    density, structure = cli.load_template(cif, spacing=4.0)
    center = np.divide(np.subtract(density.shape, 1), 2)
    reference = Structure.from_file(cif).to_density(spacing=4.0, center=True)

    assert structure is not None
    assert density.shape == reference.shape
    assert np.allclose(density.origin, reference.origin)
    assert np.allclose(
        np.add(density.origin, np.multiply(center, density.spacing)),
        Structure.from_file(cif).center_of_mass(),
    )


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--backend", "pytorch"], id="backend"),
        pytest.param(["--use-memmap"], id="use-memmap"),
        pytest.param(["--centering"], id="centering"),
        pytest.param(["--invert-cone", "1"], id="invert-cone"),
        pytest.param(["--cone-sampling", "5"], id="cone-sampling"),
        pytest.param(["--cone-angle", "30"], id="cone-angle"),
        pytest.param(["--cone-axis", "0,0,1"], id="cone-axis"),
        pytest.param(["--axis-angle", "30"], id="axis-angle"),
        pytest.param(["--axis-sampling", "5"], id="axis-sampling"),
        pytest.param(["--axis-symmetry", "2"], id="axis-symmetry"),
        pytest.param(["--no-filter-target"], id="no-filter-target"),
        pytest.param(["--pass-format", "voxel"], id="pass-format"),
        pytest.param(["--no-flip-phase"], id="no-flip-phase"),
        pytest.param(["--reconstruction-filter", "ramp"], id="reconstruction-filter"),
        pytest.param(
            ["--reconstruction-interpolation-order", "3"],
            id="reconstruction-interpolation-order",
        ),
    ],
)
def test_legacy_computation_flag_rejected(argv, tmp_path):
    from tme.cli.match import parse_args

    for name in ("target.mrc", "template.mrc"):
        (tmp_path / name).touch()
    with pytest.raises(SystemExit) as excinfo:
        parse_args(
            [
                "-m",
                str(tmp_path / "target.mrc"),
                "-i",
                str(tmp_path / "template.mrc"),
                "-a",
                "180",
                "-o",
                str(tmp_path / "out.hdf5"),
                *argv,
            ]
        )
    assert excinfo.value.code == 2
    assert not (tmp_path / "out.hdf5").exists()


def test_scheduling_mask_alias_sets_search_mask(tmp_path):
    from tme.cli.match import parse_args

    for name in ("target.mrc", "template.mrc", "region.mrc"):
        (tmp_path / name).touch()
    with pytest.warns(FutureWarning):
        args = parse_args(
            [
                "-m",
                str(tmp_path / "target.mrc"),
                "-i",
                str(tmp_path / "template.mrc"),
                "-a",
                "180",
                "--scheduling-mask",
                str(tmp_path / "region.mrc"),
            ]
        )
    assert args.search_mask == str(tmp_path / "region.mrc")


def test_settings_readable_without_tme(planted, tmp_path, pytme):
    inputs, _ = planted
    out = tmp_path / "out.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "180",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    *_, meta = deserialize(str(out))
    args = meta[-1]
    foreign = {
        key: type(value)
        for key, value in args._asdict().items()
        if type(value).__module__.split(".")[0] in ("tme",)
    }
    assert not foreign, f"settings carry types only tme defines: {foreign}"
    assert args.devices == "cpu:1"


def test_legacy_memory_flag_rejected(planted, tmp_path, pytme):
    inputs, _ = planted
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "180",
        "-n",
        "cpu:1",
        "-o",
        str(tmp_path / "out.hdf5"),
        "--memory",
        "100",
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert not (tmp_path / "out.hdf5").exists()


TARGET, TEMPLATE = (24, 20, 18), (6, 6, 6)


def _seeds():
    return Poses(
        rotation=jnp.stack([jnp.eye(3)] * 3),
        translation=jnp.asarray([[6, 6, 6], [10, 8, 9], [15, 12, 11]], jnp.int32),
    )


def _reducers():
    return {
        "max_over_rotations": max_over_rotations,
        "constrained": partial(
            constrained, seeds=_seeds(), radius=(2.0, 2.0, 2.0), cone_angle=45.0
        ),
        "max_filter_peaks": partial(max_filter_peaks, k=5, min_distance=2),
        "recursive_masking_peaks": partial(
            recursive_masking_peaks, k=5, min_distance=2
        ),
        "max_over_translations": partial(max_over_translations, n_rotations=2),
    }


def _small_run(reducer, out=None):
    rng = np.random.default_rng(4)
    target = rng.normal(size=TARGET).astype(np.float32)
    template = rng.normal(size=TEMPLATE).astype(np.float32)
    rotations = jnp.stack([jnp.eye(3), jnp.eye(3)[::-1]]).astype(jnp.float32)
    return run(
        target,
        jnp.asarray(template),
        jnp.ones(TEMPLATE, jnp.float32),
        rotations,
        plan_target(
            TARGET, TEMPLATE, budget=1 << 30, pad_target=True, ms=SCORES["FLC"]
        ),
        ms=SCORES["FLCSphericalMask"],
        reducer=reducer,
        interp_order=1,
        out=out,
    )


@pytest.mark.parametrize("name", sorted(_reducers()))
def test_every_reducer_result_round_trips(name, tmp_path):
    meta = ("target.mrc", (1.0, 1.0, 1.0))
    path = tmp_path / f"{name}.hdf5"

    with HDF5Sink(str(path)) as sink:
        result = _small_run(_reducers()[name], out=sink.allocate)
        assert hasattr(result, "_fields")
        expected = [np.asarray(value).copy() for value in jax.tree.leaves(result)]
        output_type = namedtuple("Result", (*result._fields, "metadata"))
        sink.commit(output_type(*result, meta))

    loader = deserialize(str(path))
    loaded = loader.value

    assert loaded.metadata == meta
    assert loaded._fields == (*result._fields, "metadata")
    after = jax.tree.leaves(loaded[:-1])
    assert len(after) == len(expected)
    for want, got in zip(expected, after):
        np.testing.assert_array_equal(np.asarray(want), np.asarray(got))
    loader.close()


def test_max_over_rotations_stores_mean_squared_scores():
    from tme.core.geometry import Geometry

    mean_square = _small_run(max_over_rotations).mean_square
    folded = _small_run(lambda geom: max_over_rotations(geom)._replace(result=None))
    size = int(np.prod(Geometry.build(TARGET, TEMPLATE, pad_target=True).target_shape))

    assert float(folded.square.count) == 2 * size
    assert float(folded.square.total) > 1.0
    assert float(mean_square) == pytest.approx(
        float(folded.square.total) / (2 * size), rel=1e-5
    )


def test_max_over_rotations_returns_rotation_table():
    rotation = jnp.stack([jnp.eye(3), jnp.eye(3)[::-1]]).astype(jnp.float32)
    score, index, rotations, mean_square = _small_run(max_over_rotations)

    assert isinstance(rotations, np.ndarray)
    np.testing.assert_array_equal(rotations, np.asarray(rotation))
    assert score.shape == index.shape
    assert float(mean_square) > 0.0


def _sphere_shell(shape, center, inner, outer):
    grid = np.indices(shape).astype(float)
    radius = np.sqrt(sum((grid[i] - center[i]) ** 2 for i in range(len(shape))))
    return ((radius > inner) & (radius < outer)).astype(np.float32)


@pytest.fixture(scope="module")
def constrained_inputs(tmp_path_factory):
    """The mesh passes through the particle so its seed reaches it."""
    from tme._testing.fixtures import planted_target
    from tme.io import PoseTable

    out = tmp_path_factory.mktemp("constrained")
    shape, edge = (40, 36, 32), 9
    target, template, offset = planted_target(shape, edge, seed=3)
    _write(out / "target.mrc", target, spacing=4.0)
    _write(out / "template.mrc", template, spacing=4.0)

    center = np.add(offset, edge // 2)
    _write(
        out / "segmentation.mrc",
        _sphere_shell(shape, np.add(center, (8, 0, 0)), 7, 9),
        spacing=4.0,
    )

    reversed_centre = tuple(int(x) for x in center[::-1])
    PoseTable.from_arrays(
        translations=np.asarray([reversed_centre], dtype=float),
        angles=np.zeros((1, 3)),
    ).to_file(str(out / "seeds.star"))

    return out, reversed_centre


def _match(pytme, inputs, out, *extra, cwd):
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "60",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        *extra,
        cwd=cwd,
    )
    assert result.returncode == 0, result.stderr
    loader = deserialize(str(out))
    try:
        return np.asarray(loader[0])
    finally:
        loader.close()


def test_full_search_preserves_seeds_and_statistics(
    constrained_inputs, tmp_path, pytme
):
    inputs, _ = constrained_inputs
    seeds = ("--constraints", str(inputs / "seeds.star"))
    seeds += ("--orientations-uncertainty", "2")

    def run(name, *extra):
        out = tmp_path / name
        _match(pytme, inputs, out, *extra, cwd=tmp_path)
        scores, _, _, mean_square, _ = deserialize(str(out))
        return np.asarray(scores), float(np.asarray(mean_square))

    _, plain = run("plain.hdf5", "--pad-edges")
    local_scores, local = run("local.hdf5", *seeds, "--search-mode", "local")
    full_scores, full = run("full.hdf5", *seeds)

    accepted = np.isfinite(local_scores)
    np.testing.assert_array_equal(np.isfinite(full_scores), accepted)
    np.testing.assert_allclose(full_scores[accepted], local_scores[accepted], atol=1e-5)
    # Batch reductions sum float32 scores in different orders.
    assert full == pytest.approx(plain, rel=1e-4)
    assert local != pytest.approx(plain, rel=1e-3)


def test_seeds_from_a_star_file_restrict_the_search(
    constrained_inputs, tmp_path, pytme
):
    inputs, center = constrained_inputs
    scores = _match(
        pytme,
        inputs,
        tmp_path / "seeded.hdf5",
        "--constraints",
        str(inputs / "seeds.star"),
        "--orientations-uncertainty",
        "2",
        cwd=tmp_path,
    )

    assert np.unravel_index(int(np.argmax(scores)), scores.shape) == center
    assert float(scores[center]) > 0.9

    scored = np.count_nonzero(np.isfinite(scores) & (scores != 0))
    assert scored < 0.02 * scores.size, scored


def test_fractional_seed_rounds_to_nearest_voxel(constrained_inputs, tmp_path, pytme):
    from tme.io import PoseTable

    inputs, center = constrained_inputs
    PoseTable.from_arrays(
        translations=np.subtract([center], (0.4, 0.0, 0.0)),
        angles=np.zeros((1, 3)),
    ).to_file(str(tmp_path / "seed.star"))

    scores = _match(
        pytme,
        inputs,
        tmp_path / "seeded.hdf5",
        "--constraints",
        str(tmp_path / "seed.star"),
        "--orientations-uncertainty",
        "1",
        cwd=tmp_path,
    )
    accepted = np.argwhere(np.isfinite(scores))
    np.testing.assert_array_equal(accepted.mean(axis=0), center)


def test_legacy_normal_offset_shifts_along_normals(constrained_inputs, tmp_path, pytme):
    inputs, center = constrained_inputs
    scores = _match(
        pytme,
        inputs,
        tmp_path / "offset.hdf5",
        "--constraints",
        str(inputs / "seeds.star"),
        "--orientations-uncertainty",
        "2",
        "--orientations-offset",
        "3",
        cwd=tmp_path,
    )

    scored = np.count_nonzero(np.isfinite(scores) & (scores != 0))
    assert scored > 0, "the offset seed reached nothing"
    assert np.unravel_index(int(np.argmax(scores)), scores.shape) != center


@pytest.mark.parametrize(
    "angstrom, voxels",
    [
        (("--search-radius", "8"), ("--orientations-uncertainty", "2")),
        (
            ("--search-radius", "8", "--normal-offset", "12"),
            ("--orientations-uncertainty", "2", "--orientations-offset", "3"),
        ),
    ],
    ids=["search-radius", "normal-offset"],
)
@pytest.mark.parametrize(
    "crop",
    [
        pytest.param((), id="full"),
        pytest.param(
            ("--lowpass", "20", "--fourier-crop"), id="cropped", marks=pytest.mark.slow
        ),
    ],
)
def test_seed_lengths_match_voxel_spelling(
    constrained_inputs, tmp_path, angstrom, voxels, crop, pytme
):
    inputs, _ = constrained_inputs
    seeds = ("--constraints", str(inputs / "seeds.star"), *crop)

    new = _match(pytme, inputs, tmp_path / "a.hdf5", *seeds, *angstrom, cwd=tmp_path)
    old = _match(pytme, inputs, tmp_path / "v.hdf5", *seeds, *voxels, cwd=tmp_path)

    np.testing.assert_array_equal(np.isfinite(new), np.isfinite(old))
    searched = np.isfinite(old)
    assert np.max(np.abs(new[searched] - old[searched])) < 1e-5


@pytest.mark.slow
def test_cropped_pick_lengths_use_the_score_grid(constrained_inputs, tmp_path, pytme):
    from tme.io import PoseTable

    inputs, _ = constrained_inputs
    scores = tmp_path / "cropped.hdf5"
    _match(pytme, inputs, scores, "--lowpass", "20", "--fourier-crop", cwd=tmp_path)

    def picks(*extra):
        out = tmp_path / "picks.star"
        result = pytme(
            "pick",
            *("--input", str(scores), "--n-peaks", "30", "--edge-distance", "0"),
            *("--output", str(out), *extra),
            cwd=tmp_path,
        )
        assert result.returncode == 0, result.stderr
        return PoseTable.from_file(str(out)).translations.tolist()

    # The scores sit on an 8 Å grid, twice the 4 Å target.
    angstrom = picks("--exclusion-radius", "24")
    assert angstrom == picks("--min-distance", "3")
    assert angstrom != picks("--min-distance", "6")


def test_constrained_match_output_layout(constrained_inputs, tmp_path, pytme):
    inputs, center = constrained_inputs
    out = tmp_path / "constrained_layout.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "60",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        "--constraints",
        str(inputs / "seeds.star"),
        "--orientations-uncertainty",
        "2",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    import h5py

    with h5py.File(out, "r") as handle:
        assert handle["value/scores"].compression == "lzf"
        assert handle["value/scores"].chunks is not None
        assert handle["value/rotation_index"].compression == "lzf"
        assert handle["value/mean_square"].shape == ()

    scores, index, rotations, mean_square, meta = deserialize(str(out))
    assert scores.shape == index.shape

    assert 0 <= int(index[center]) < len(rotations)
    assert len(rotations) > 1, "the fixture has to have sampled more than one rotation"
    assert np.asarray(rotations).shape[1:] == (3, 3)

    assert float(mean_square) > 0
    assert meta.schema_version == 1


def test_mesh_normal_field_restricts_search(constrained_inputs, tmp_path, pytme):
    pytest.importorskip("open3d")
    inputs, center = constrained_inputs

    mesh = tmp_path / "mesh.obj"
    result = pytme(
        "utils",
        "mesh",
        "-i",
        str(inputs / "segmentation.mrc"),
        "-o",
        str(mesh),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert mesh.exists()

    # Padding keeps different bounding boxes from wrapping around differently.
    scores = _match(
        pytme,
        inputs,
        tmp_path / "mesh.hdf5",
        "--pad-edges",
        "--constraints",
        str(mesh),
        "--orientations-uncertainty",
        "3",
        "--constraints-cone",
        "90",
        cwd=tmp_path,
    )

    assert np.unravel_index(int(np.argmax(scores)), scores.shape) == center
    assert float(scores[center]) > 0.9

    marked = (scores != 0) & np.isfinite(scores)
    assert 0.01 < marked.mean() < 0.2, marked.mean()

    free = _match(pytme, inputs, tmp_path / "free.hdf5", "--pad-edges", cwd=tmp_path)
    both = marked & np.isfinite(free)
    assert both.any()
    assert np.all(scores[both] <= free[both] + 1e-5)


def test_whitening_preserves_planted_peak(planted, tmp_path, pytme):
    inputs, center = planted
    argv = (
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "180",
        "-n",
        "cpu:1",
    )
    plain = tmp_path / "plain.hdf5"
    whitened = tmp_path / "whitened.hdf5"
    for out, extra in ((plain, ()), (whitened, ("--whiten-spectrum",))):
        result = pytme(*argv, "-o", str(out), *extra, cwd=tmp_path)
        assert result.returncode == 0, result.stderr

    before, after = deserialize(str(plain))[0], deserialize(str(whitened))[0]
    assert not np.allclose(before, after)
    assert np.unravel_index(int(np.argmax(after)), after.shape) == center


def test_search_mask_limits_planned_boxes(planted, tmp_path, pytme):
    inputs, center = planted
    with mrcfile.open(str(inputs / "target.mrc")) as handle:
        shape = handle.data.shape

    # MRC axes are reversed relative to the score volume.
    mask = np.zeros(shape, dtype=np.float32)
    box = tuple(slice(max(0, c - 3), c + 4) for c in center[::-1])
    mask[box] = 1.0
    assert mask.sum() > 100, "a mask this small cannot show the difference"

    _write(tmp_path / "mask.mrc", mask)
    out = tmp_path / "scheduled.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "180",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        "--search-mask",
        str(tmp_path / "mask.mrc"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    chunks = int(re.search(r"Target Chunks:\s*(\d+)", result.stderr).group(1))
    assert chunks <= 8, f"{chunks} boxes for {int(mask.sum())} mask voxels"

    scores = deserialize(str(out))[0]
    assert np.unravel_index(int(np.argmax(scores)), scores.shape) == center

    assert not np.isfinite(scores).all(), "the mask restricted nothing"


def test_particle_diameter_uses_spacing_override(planted, tmp_path, pytme):
    inputs, _ = planted
    with mrcfile.open(str(inputs / "target.mrc")) as handle:
        _write(tmp_path / "target.mrc", handle.data, spacing=1.0)

    out = tmp_path / "diameter.hdf5"
    result = pytme(
        "match",
        "-m",
        str(tmp_path / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "--spacing",
        "5",
        "--particle-diameter",
        "6",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with deserialize(str(out)) as loaded:
        assert loaded.rotations.shape[0] == 1


def test_seed_mask_covers_isotropic_radius():
    from argparse import Namespace

    from scipy.spatial.transform import Rotation

    from tme.cli.match import _search_mask

    shape, radius = (20, 22, 18), 4
    positions = np.array([[10, 11, 9], [2, 20, 9]])
    rotations = Rotation.random(2, random_state=3).as_matrix()
    mask, spacing = _search_mask(
        Namespace(search_mask=None), positions, rotations, (radius,) * 3, shape
    )

    grid = np.indices(shape)
    want = np.zeros(shape, bool)
    for position in positions:
        offset = grid - position.reshape(-1, 1, 1, 1)
        want |= np.sum(np.square(offset), axis=0) <= radius**2
    assert spacing is None
    np.testing.assert_array_equal(mask, want)


def test_binned_search_mask_uses_own_spacing(planted, tmp_path, pytme):
    inputs, center = planted
    with mrcfile.open(str(inputs / "target.mrc")) as handle:
        shape, spacing = handle.data.shape, float(handle.voxel_size.x)

    binned = tuple(n // 2 for n in shape)
    mask = np.zeros(binned, dtype=np.float32)
    box = tuple(slice(max(0, c // 2 - 2), c // 2 + 3) for c in center[::-1])
    mask[box] = 1.0
    _write(tmp_path / "binned.mrc", mask, spacing=2 * spacing)

    out = tmp_path / "binned.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "180",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        "--search-mask",
        str(tmp_path / "binned.mrc"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    scores = deserialize(str(out))[0]
    assert np.unravel_index(int(np.argmax(scores)), scores.shape) == center


def test_search_mask_on_target_grid_ignores_its_header(planted, tmp_path, pytme):
    inputs, center = planted
    with mrcfile.open(str(inputs / "target.mrc")) as handle:
        shape, spacing = handle.data.shape, float(handle.voxel_size.x)

    mask = np.zeros(shape, dtype=np.float32)
    mask[tuple(slice(c - 2, c + 3) for c in center[::-1])] = 1.0
    _write(tmp_path / "unstamped.mrc", mask, spacing=spacing / 4)

    out = tmp_path / "masked.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "180",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        "--search-mask",
        str(tmp_path / "unstamped.mrc"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    scores = deserialize(str(out))[0]
    assert np.unravel_index(int(np.argmax(scores)), scores.shape) == center


def test_plan_passes_rotation_batch_to_execution(planted, tmp_path, monkeypatch):
    import tme.runtime.match as runtime
    import tme.runtime.plan as plan_module

    inputs, _ = planted
    seen = {}
    original_plan, original_run = plan_module.plan_target, runtime.run

    def capture_plan(*args, **kwargs):
        seen["plan"] = kwargs.get("rotation_batch")
        seen["order"] = kwargs.get("interp_order")
        return original_plan(*args, **kwargs)

    def capture_run(*args, **kwargs):
        seen["run"] = args[4].rotation_batch
        assert isinstance(args[1], np.ndarray)
        assert args[2] is None or isinstance(args[2], np.ndarray)
        assert isinstance(args[3], np.ndarray)
        return original_run(*args, **kwargs)

    monkeypatch.setattr(plan_module, "plan_target", capture_plan)
    monkeypatch.setattr(runtime, "run", capture_run)
    from tme.cli.match import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "pytme",
            "-m",
            str(inputs / "target.mrc"),
            "-i",
            str(inputs / "template.mrc"),
            "-a",
            "90",
            "--rotation-batch",
            "2",
            "--interpolation-order",
            "1",
            "-o",
            str(tmp_path / "out.hdf5"),
        ],
    )
    main()
    assert seen == {"plan": 2, "order": 1, "run": 2}


@pytest.mark.parametrize(
    "extra",
    [
        ["-a", "0"],
        ["--particle-diameter", "0"],
        ["-a", "30", "--lowpass", "0"],
        ["-a", "30", "--highpass", "0"],
    ],
)
def test_match_rejects_zero_search_parameters(extra, tmp_path):
    from tme.cli.match import get_parser

    for name in ("target.mrc", "template.mrc"):
        (tmp_path / name).touch()
    argv = ["-m", str(tmp_path / "target.mrc"), "-i", str(tmp_path / "template.mrc")]
    with pytest.raises(SystemExit):
        get_parser().parse_args([*argv, *extra])


def test_match_refuses_a_zero_seed_radius(tmp_path):
    from tme.cli.match import parse_args

    for name in ("target.mrc", "template.mrc", "seeds.star"):
        (tmp_path / name).touch()
    with pytest.raises(SystemExit):
        parse_args(
            [
                *("-m", str(tmp_path / "target.mrc")),
                *("-i", str(tmp_path / "template.mrc")),
                *("-a", "30", "-o", str(tmp_path / "out.hdf5")),
                *("--constraints", str(tmp_path / "seeds.star")),
                *("--orientations-uncertainty", "0"),
            ]
        )


def test_fractional_seed_radius_accepted(constrained_inputs, tmp_path, pytme):
    inputs, center = constrained_inputs
    scores = _match(
        pytme,
        inputs,
        tmp_path / "seeded.hdf5",
        "--constraints",
        str(inputs / "seeds.star"),
        "--orientations-uncertainty",
        "1.5",
        cwd=tmp_path,
    )
    accepted = np.argwhere(np.isfinite(scores))
    distance = np.linalg.norm(accepted - np.asarray(center), axis=1)
    assert distance.max() > 1 and distance.max() <= 1.5


@pytest.mark.parametrize(
    "extra",
    [
        ["-o", "scores.mrc"],
        ["--constraints", "seeds.star"],
        ["--constraints", "seeds.star", "--orientations-uncertainty", "4,4"],
        ["--constraints", "seeds.star", "--orientations-uncertainty", "a"],
        ["--constraints", "seeds.star", "--orientations-uncertainty", "nan"],
        ["--constraints", "seeds.star", "--orientations-uncertainty", "4,inf,4"],
        ["--constraints", "seeds.star", "--search-radius", "4,4"],
        [
            *("--constraints", "seeds.star", "--search-radius", "4"),
            *("--orientations-uncertainty", "1"),
        ],
        ["--fourier-crop"],
    ],
)
def test_match_argument_mistakes_are_usage_errors(extra, tmp_path, monkeypatch):
    from tme.cli.match import parse_args

    monkeypatch.chdir(tmp_path)
    for name in ("target.mrc", "template.mrc", "seeds.star"):
        (tmp_path / name).touch()
    with pytest.raises(SystemExit) as error:
        parse_args(["-m", "target.mrc", "-i", "template.mrc", "-a", "30", *extra])
    assert error.value.code == 2


def test_output_input_collision_rejected(planted, tmp_path):
    from tme.cli.match import parse_args

    inputs, _ = planted
    target = tmp_path / "target.h5"
    target.write_bytes(b"")
    with pytest.raises(SystemExit) as excinfo:
        parse_args(
            [
                "-m",
                str(target),
                "-i",
                str(inputs / "template.mrc"),
                "-a",
                "60",
                "-o",
                str(target),
            ]
        )
    assert excinfo.value.code == 2


def test_legacy_orientations_scaling_rejected(planted, tmp_path):
    from tme.cli.match import parse_args

    inputs, _ = planted
    with pytest.raises(SystemExit) as excinfo:
        parse_args(
            [
                "-m",
                str(inputs / "target.mrc"),
                "-i",
                str(inputs / "template.mrc"),
                "-a",
                "60",
                "--orientations-scaling",
                "2",
            ]
        )
    assert excinfo.value.code == 2


@pytest.mark.parametrize("lowpass", [17, 20, 30, 40])
def test_fourier_crop_keeps_the_lowpass_band(lowpass):
    from argparse import Namespace

    from tme.cli.match import _crop_ratio
    from tme.filters import BandPassReconstructed
    from tme.filters.utils import frequency_magnitude

    shape, spacing = (60, 60, 60), 5.0
    ratio = _crop_ratio(Namespace(fourier_crop=True, lowpass=lowpass), spacing)
    bandpass = BandPassReconstructed(lowpass=lowpass, spacing=spacing)
    weights = np.asarray(bandpass(shape=shape)["data"])
    magnitude = np.asarray(frequency_magnitude(shape, spacing=1))

    assert ratio > 1
    assert np.all(weights[magnitude > 0.5 / ratio] == 0)


def test_fourier_crop_picks_in_target_coordinates(tmp_path, pytme):
    from tme._testing.fixtures import planted_target
    from tme.io import Density, PoseTable

    target, template, offset = planted_target((48, 44, 40), 16, seed=5)
    _write(tmp_path / "target.mrc", target)
    _write(tmp_path / "template.mrc", template)
    center = np.add(offset, 8)[::-1]

    out = tmp_path / "out.hdf5"
    result = pytme(
        "match",
        "-m",
        str(tmp_path / "target.mrc"),
        "-i",
        str(tmp_path / "template.mrc"),
        "-a",
        "90",
        "-n",
        "cpu:1",
        "--lowpass",
        "20",
        "--fourier-crop",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert deserialize(str(out))[0].shape == (24, 27, 29)

    result = pytme(
        "pick",
        "--input",
        str(out),
        "--output-format",
        "relion4",
        "--output",
        str(tmp_path / "picks.star"),
        "--n-peaks",
        "1",
        "--mask-edges",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    picks = PoseTable.from_file(str(tmp_path / "picks.star"))
    assert picks.frame.shape == Density.from_file(str(tmp_path / "target.mrc")).shape
    assert np.allclose(picks.frame.spacing, 5.0)
    assert np.allclose(picks.translations[0], center, atol=1.0)


def test_fourier_crop_rescales_seeds(constrained_inputs, tmp_path, pytme):
    inputs, center = constrained_inputs
    scores = _match(
        pytme,
        inputs,
        tmp_path / "seeded.hdf5",
        "--constraints",
        str(inputs / "seeds.star"),
        "--orientations-uncertainty",
        "4",
        "--lowpass",
        "20",
        "--fourier-crop",
        cwd=tmp_path,
    )

    assert scores.shape == (16, 18, 20)
    accepted = np.argwhere(np.isfinite(scores) & (scores != 0))
    assert 0 < len(accepted) < 0.01 * scores.size
    assert np.allclose(accepted.mean(axis=0), np.divide(center, 2), atol=0.75)


def test_fourier_crop_scales_seeds_after_placing_them_on_the_target(
    constrained_inputs, tmp_path, pytme
):
    from tme.io import Density, Frame, PoseTable

    inputs, _ = constrained_inputs
    source = Density.from_file(str(inputs / "target.mrc"))
    nx, ny, nz = source.shape
    target = source.adjust_box((slice(4, nx), slice(0, ny), slice(0, nz)))
    target_path = tmp_path / "cropped.mrc"
    target.to_file(str(target_path))
    seeds_path = tmp_path / "full.star"
    seeds = PoseTable.from_arrays(
        [[12, 12, 16]],
        [[0, 0, 0]],
        frame=Frame(source.shape, source.spacing, source.origin),
    )
    seeds.to_centered_angstroms().to_file(str(seeds_path))

    scores = _match(
        pytme,
        inputs,
        tmp_path / "seeded.hdf5",
        "--target",
        str(target_path),
        "--constraints",
        str(seeds_path),
        "--orientations-uncertainty",
        "4",
        "--coordinate-scale",
        "1.5",
        "--lowpass",
        "20",
        "--fourier-crop",
        cwd=tmp_path,
    )

    assert scores.shape == (14, 18, 20)
    accepted = np.argwhere(np.isfinite(scores) & (scores != 0))
    assert 0 < len(accepted) < 0.01 * scores.size
    # Subtract the crop offset, apply the multiplier, then divide by two.
    np.testing.assert_allclose(accepted.mean(axis=0), [6, 9, 12], atol=0.75)


def test_fourier_crop_places_search_mask_of_the_given_target(planted, tmp_path, pytme):
    inputs, center = planted
    with mrcfile.open(str(inputs / "target.mrc")) as handle:
        shape, spacing = handle.data.shape, float(handle.voxel_size.x)

    mask = np.zeros(shape, dtype=np.float32)
    mask[tuple(slice(c - 3, c + 4) for c in center[::-1])] = 1.0
    _write(tmp_path / "unstamped.mrc", mask, spacing=spacing / 4)

    out = tmp_path / "masked.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-a",
        "180",
        "-n",
        "cpu:1",
        "-o",
        str(out),
        "--lowpass",
        "17",
        "--fourier-crop",
        "--search-mask",
        str(tmp_path / "unstamped.mrc"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    scores = np.asarray(deserialize(str(out))[0])
    assert scores.shape != shape[::-1]
    scored = np.argwhere(np.isfinite(scores) & (scores != 0))
    step = np.divide(shape[::-1], scores.shape)
    assert 0 < len(scored) < 0.2 * scores.size
    assert np.allclose(scored.mean(axis=0), np.divide(center, step), atol=1.0)


@pytest.mark.slow
def test_fourier_crop_rescales_seed_offset(constrained_inputs, tmp_path, pytme):
    inputs, _ = constrained_inputs
    seeded = (
        "--constraints",
        str(inputs / "seeds.star"),
        "--orientations-uncertainty",
        "3",
        "--lowpass",
        "20",
        "--fourier-crop",
    )
    plain = _match(pytme, inputs, tmp_path / "plain.hdf5", *seeded, cwd=tmp_path)
    offset = _match(
        pytme,
        inputs,
        tmp_path / "offset.hdf5",
        *seeded,
        "--orientations-offset",
        "5",
        cwd=tmp_path,
    )

    centroids = [
        np.argwhere(np.isfinite(x) & (x != 0)).mean(axis=0) for x in (plain, offset)
    ]
    shift = np.linalg.norm(np.subtract(*centroids))
    assert np.isclose(shift, 5 / (40 / 24), atol=0.4)


@pytest.mark.slow
def test_fourier_crop_voxelises_mesh_on_the_coarse_grid(
    constrained_inputs, tmp_path, pytme
):
    pytest.importorskip("open3d")
    inputs, center = constrained_inputs

    mesh = tmp_path / "mesh.obj"
    result = pytme(
        "utils",
        "mesh",
        "-i",
        str(inputs / "segmentation.mrc"),
        "-o",
        str(mesh),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    scores = _match(
        pytme,
        inputs,
        tmp_path / "mesh.hdf5",
        "--constraints",
        str(mesh),
        "--orientations-uncertainty",
        "3",
        "--constraints-cone",
        "90",
        "--lowpass",
        "20",
        "--fourier-crop",
        cwd=tmp_path,
    )

    coarse = np.multiply(center, np.divide(scores.shape, (32, 36, 40)))
    marked = (scores != 0) & np.isfinite(scores)
    assert 0.01 < marked.mean() < 0.12, marked.mean()
    peak = np.unravel_index(int(np.argmax(scores)), scores.shape)
    assert np.allclose(peak, coarse, atol=1.0)


def test_fourier_crop_interpolates_target_mask(planted, tmp_path, pytme):
    inputs, center = planted
    with mrcfile.open(str(inputs / "target.mrc")) as handle:
        shape = handle.data.shape
    with mrcfile.open(str(inputs / "template.mrc")) as handle:
        box = handle.data.shape

    _write(tmp_path / "target_mask.mrc", np.ones(shape, np.float32))
    _write(tmp_path / "template_mask.mrc", np.ones(box, np.float32))

    out = tmp_path / "mcc.hdf5"
    result = pytme(
        "match",
        "-m",
        str(inputs / "target.mrc"),
        "-M",
        str(tmp_path / "target_mask.mrc"),
        "-i",
        str(inputs / "template.mrc"),
        "-I",
        str(tmp_path / "template_mask.mrc"),
        "-s",
        "MCC",
        "-a",
        "180",
        "-n",
        "cpu:1",
        "--lowpass",
        "17",
        "--fourier-crop",
        "-o",
        str(out),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr

    scores = np.asarray(deserialize(str(out))[0])
    assert scores.shape != shape[::-1]
    peak = np.unravel_index(int(np.argmax(scores)), scores.shape)
    step = np.divide(shape[::-1], scores.shape)
    assert np.allclose(peak, np.divide(center, step), atol=1.0)
