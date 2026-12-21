"""
Tests for ``pytme batch``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging
import shlex
import sys
from pathlib import Path

import pytest

from tme.cli import batch


def _emittable_slots(kind):
    tool = batch.TOOLS[kind]
    return {slot.child for slot in tool.slots} | {tool.output[0]}


def _discover(kind, only=None, **patterns):
    given = {
        f"--{name.replace('_', '-')}": value if isinstance(value, list) else [value]
        for name, value in patterns.items()
        if value is not None
    }
    return batch.discover(batch.TOOLS[kind], given, only=only)


def _dataset(tmp_path, name="TS_037", metadata=True, mask=False):
    (tmp_path / f"{name}.mrc").touch()
    if metadata:
        (tmp_path / f"{name}.xml").touch()
    if mask:
        (tmp_path / f"{name}_mask.mrc").touch()
    return tmp_path


def _template(tmp_path, name="template.mrc"):
    # Outside the discovery directory, so the tomogram glob does not pick it up.
    holder = tmp_path / "inputs"
    holder.mkdir(exist_ok=True)
    path = holder / name
    path.touch()
    return str(path)


def _matching_tasks(tmp_path, tail, patterns=(), targets=None):
    argv = ["match", "--targets", targets or str(tmp_path / "*.mrc")]
    argv += list(patterns)
    argv += ["--output-dir", str(tmp_path / "out"), "--"] + list(tail)
    args = batch.parse_args(argv)
    return batch.setup(args), args


@pytest.mark.parametrize("quiet", [["--quiet"], ["--quiet", "yes"]])
def test_quiet_is_rejected(quiet: list[str]):
    with pytest.raises(SystemExit) as error:
        batch.parse_args(["match", "--targets", "*.mrc", *quiet])
    assert error.value.code == 2


def test_child_command_preserves_tail(tmp_path):
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "-a", "7", "-s", "FLC", "--lowpass", "40"]

    tasks, _ = _matching_tasks(tmp_path, tail)

    assert len(tasks) == 1
    assert tasks[0].argv()[: len(tail)] == tail


def test_dataset_slots_follow_tail(tmp_path):
    # argparse is last-wins, so batch's paths must sit behind whatever the user typed.
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "-a", "7"]

    tasks, _ = _matching_tasks(
        tmp_path, tail, ["--tilt-files", str(tmp_path / "*.xml")]
    )
    argv = tasks[0].argv()

    assert argv.index("--target") > argv.index("-i")
    assert argv[argv.index("--target") + 1] == str(tmp_path / "TS_037.mrc")
    assert argv[argv.index("--tilt-file") + 1] == str(tmp_path / "TS_037.xml")


@pytest.mark.parametrize(
    "name",
    [
        "TS 038",
        "TS;038",
        "TS$038",
        pytest.param(
            "TS*038",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows forbids '*' in filenames"
            ),
        ),
    ],
)
def test_script_quotes_hostile_filenames(tmp_path, name):
    _dataset(tmp_path, name=name, metadata=False)
    tail = ["-i", _template(tmp_path), "-a", "7"]

    tasks, _ = _matching_tasks(tmp_path, tail)
    script = tmp_path / "job.sh"
    batch.ExecutionBackend(script_dir=tmp_path, dry_run=True).create_script(
        tasks[0], path=script
    )

    text = script.read_text()
    body = [ln for ln in text.splitlines() if ln and not ln.startswith(("#", "cd "))]
    tokens = shlex.split(" ".join(body).replace("\\\n", " "))
    target = str(tmp_path / f"{name}.mrc")

    assert tokens[:4] == [Path(sys.executable).as_posix(), "-m", "tme.cli.main", "match"]
    assert target in tokens
    assert shlex.quote(target) in text
    assert target not in text.replace(shlex.quote(target), "")


@pytest.mark.parametrize(
    "sneak",
    [
        ["--output", "mine.hdf5"],
        ["--output=mine.hdf5"],
        ["-o", "mine.hdf5"],
        ["--outp", "mine.hdf5"],
        ["--target", "other.mrc"],
        ["--ctf-file", "other.xml"],
    ],
)
def test_tail_rejects_batch_owned_slots(tmp_path, sneak):
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "-a", "7"] + sneak

    with pytest.raises(SystemExit):
        _matching_tasks(tmp_path, tail, ["--tilt-files", str(tmp_path / "*.xml")])


@pytest.mark.parametrize(
    "near_miss", ["constraints-cone", "orientations-uncertainty", "target-mask"]
)
def test_tail_preserves_similar_options(tmp_path, near_miss):
    _dataset(tmp_path)
    values = {
        "constraints-cone": "30",
        "orientations-uncertainty": "10,10,10",
        "target-mask": _template(tmp_path, "global_mask.mrc"),
    }
    tail = ["-i", _template(tmp_path), "-a", "7", f"--{near_miss}", values[near_miss]]

    tasks, _ = _matching_tasks(tmp_path, tail)

    assert tasks[0].argv()[: len(tail)] == tail


def test_discovery_owns_filled_slots(tmp_path):
    _dataset(tmp_path, mask=True)
    tail = ["-i", _template(tmp_path), "-a", "7", "--target-mask", "global.mrc"]

    with pytest.raises(SystemExit):
        _matching_tasks(
            tmp_path,
            tail,
            ["--target-masks", str(tmp_path / "*_mask.mrc")],
            targets=str(tmp_path / "TS_???.mrc"),
        )


@pytest.mark.parametrize("kind", list(batch.TOOLS))
def test_slots_are_valid_child_options(kind):
    child = batch.child_parser(kind)
    options = _emittable_slots(kind)

    aliases = batch.slot_aliases(child, options)

    assert set(aliases) == options
    assert all(
        alias in child._option_string_actions for a in aliases.values() for alias in a
    )


@pytest.mark.parametrize("kind", list(batch.TOOLS))
def test_slots_use_current_child_options(kind):
    child = batch.child_parser(kind)
    for option in _emittable_slots(kind):
        action = child._option_string_actions[option]
        assert option not in getattr(action, "deprecated", ()), option


def test_renamed_child_option_detected(tmp_path):
    child = batch.child_parser("match")

    with pytest.raises(SystemExit):
        batch.slot_aliases(child, {"--ctf-parameters"})


def test_invalid_child_command_skips_submission(tmp_path):
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "-s", "FLC"]

    with pytest.raises(SystemExit):
        _matching_tasks(tmp_path, tail)


def test_postparse_checks_precede_submission(tmp_path):
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "-a", "7", "--orientations-uncertainty"]

    _matching_tasks(tmp_path, [*tail, "5"])
    with pytest.raises(SystemExit):
        _matching_tasks(tmp_path, [*tail, "-1"])


def test_assembled_command_parses_as_child(tmp_path):
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "-a", "7", "--lowpass", "40"]

    tasks, _ = _matching_tasks(
        tmp_path, tail, ["--tilt-files", str(tmp_path / "*.xml")]
    )
    namespace = batch.child_parser("match").parse_args(tasks[0].argv())

    assert namespace.output.endswith(".hdf5")
    assert namespace.target == str(tmp_path / "TS_037.mrc")


@pytest.mark.parametrize("suffix", [".star", ".obj"])
def test_match_pairs_constraints_with_targets(tmp_path, suffix):
    _dataset(tmp_path)
    seed = tmp_path / f"seeds_TS_037{suffix}"
    seed.touch()
    pattern = str(tmp_path / f"seeds_*{suffix}")
    tail = ["-i", _template(tmp_path), "-a", "7", "--search-radius", "20"]

    tasks, _ = _matching_tasks(tmp_path, tail, ["--constraints", pattern])

    assert tasks[0].slots()["--constraints"] == [str(seed)]
    with pytest.raises(SystemExit, match="--constraints"):
        _matching_tasks(
            tmp_path, [*tail, "--orientations", str(seed)], ["--constraints", pattern]
        )


@pytest.mark.parametrize("kind", ["match", "refine"])
def test_batch_rejects_old_orientations_slot(kind, capsys):
    with pytest.raises(SystemExit) as error:
        batch.parse_args([kind, "--targets", "*.mrc", "--orientations", "*.star"])
    assert error.value.code == 2
    assert "unrecognized arguments: --orientations" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name,expected",
    [
        ("TS_037.mrc", "TS_037"),
        ("rec_TS_037_bin4.mrc", "rec_TS_037_bin4"),
        ("rec_TS_037_bin2.mrc", "rec_TS_037_bin2"),
        ("TS_037_dose_filt.mrc", "TS_037_dose_filt"),
        ("TS_037_10.00Apx.mrc", "TS_037_10.00Apx"),
        ("TS_037_4.00Apx_bin4.mrc", "TS_037_4.00Apx_bin4"),
        ("tomo_TS_037.mrc", "tomo_TS_037"),
        ("TS_037.hdf5", "TS_037"),
    ],
)
def test_dataset_name_uses_source_file(tmp_path, name, expected):
    (tmp_path / name).write_text("x")

    (found,) = _discover("match", targets=str(tmp_path / name))

    assert found.dataset_id == expected


def test_different_wildcard_keys_with_same_dataset_name_warn(tmp_path, caplog):
    earlier = tmp_path / "a" / "X_1.hdf5"
    later = tmp_path / "b" / "X_1.hdf5"
    for path in (earlier, later):
        path.parent.mkdir()
        path.touch()

    (found,) = _discover(
        "pick",
        input_files=[str(earlier.parent / "*.hdf5"), str(later.parent / "X_*.hdf5")],
    )

    assert found.inputs == [later]
    assert len(caplog.records) == 1
    assert "Batch dataset name collision for 'X_1'" in caplog.text
    assert str(earlier) in caplog.text
    assert str(later) in caplog.text


def _paired(tmp_path, tomogram_pattern, tomograms, side_pattern=None, side_files=()):
    tomo_dir = tmp_path / "tomo"
    tomo_dir.mkdir(exist_ok=True)
    for name in tomograms:
        (tomo_dir / name).write_text("x")

    # Side files live apart, so neither glob can pick up the other's files.
    side_dir = tmp_path / "side"
    side_dir.mkdir(exist_ok=True)
    for name in side_files:
        (side_dir / name).write_text("x")

    found = _discover(
        "match",
        targets=str(tomo_dir / tomogram_pattern),
        tilt_files=[str(side_dir / side_pattern)] if side_pattern else None,
    )
    return {
        f.dataset_id: sorted(p.name for p in f.sides.get("--tilt-files", []))
        for f in found
    }


@pytest.mark.parametrize(
    "tomogram_pattern,tomograms,side_pattern,side_files,expected",
    [
        (
            "*_10.00Apx.mrc",
            ("TS_037_10.00Apx.mrc", "TS_041_10.00Apx.mrc"),
            "*.xml",
            ("TS_037.xml", "TS_041.xml"),
            {
                "TS_037_10.00Apx": ["TS_037.xml"],
                "TS_041_10.00Apx": ["TS_041.xml"],
            },
        ),
        (
            "*_Vol.mrc",
            ("TS_037_Vol.mrc",),
            "*_CTF.txt",
            ("TS_037_CTF.txt",),
            {"TS_037_Vol": ["TS_037_CTF.txt"]},
        ),
        (
            "rec_*_bin?.mrc",
            ("rec_TS_037_bin4.mrc", "rec_TS_037_bin2.mrc"),
            "*.xml",
            ("TS_037.xml",),
            {
                "rec_TS_037_bin2": ["TS_037.xml"],
                "rec_TS_037_bin4": ["TS_037.xml"],
            },
        ),
        (
            "*_rec.mrc",
            ("TS_037_rec.mrc",),
            "ctfphaseflip_*.txt",
            ("ctfphaseflip_TS_037.txt",),
            {"TS_037_rec": ["ctfphaseflip_TS_037.txt"]},
        ),
        (
            "*_bin4.mrc",
            ("TS_31_bin4.mrc", "TS_38_bin4.mrc"),
            "shared.xml",
            ("shared.xml",),
            {"TS_31_bin4": ["shared.xml"], "TS_38_bin4": ["shared.xml"]},
        ),
    ],
)
def test_files_pair_by_wildcard_capture(
    tmp_path, caplog, tomogram_pattern, tomograms, side_pattern, side_files, expected
):
    with caplog.at_level(logging.WARNING):
        assert (
            _paired(tmp_path, tomogram_pattern, tomograms, side_pattern, side_files)
            == expected
        )

    assert not caplog.text


def test_unmatched_side_file_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        found = _paired(
            tmp_path,
            "*_bin4.mrc",
            ("TS_31_bin4.mrc", "TS_38_bin4.mrc"),
            "*.xml",
            (
                "TS_31.xml",
                "TS_38.xml",
                "TS_037.xml",
                "TS_099.xml",
                "TS_31_bin4.xml",
                "TS_3.xml",
            ),
        )

    assert found == {"TS_31_bin4": ["TS_31.xml"], "TS_38_bin4": ["TS_38.xml"]}
    assert len(caplog.records) == 1


def test_ambiguous_pattern_pairs_nothing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError):
        _paired(tmp_path, "*.mrc", ("rec_TS_037_bin4.mrc",), "*.xml", ("TS_037.xml",))

    assert len(caplog.records) == 1


def test_pairing_is_case_sensitive(tmp_path, caplog):
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError):
        _paired(tmp_path, "*_bin4.mrc", ("TS_037_bin4.mrc",), "*.xml", ("ts_037.xml",))


@pytest.mark.parametrize("pattern", ["*_*.mrc", "**.mrc", "*_bin*.mrc"])
def test_tomogram_pattern_rejects_multiple_wildcards(tmp_path, pattern):
    with pytest.raises(SystemExit):
        _discover("match", targets=str(tmp_path / pattern))


def test_side_pattern_rejects_multiple_wildcards(tmp_path):
    (tmp_path / "TS_037.mrc").write_text("x")

    with pytest.raises(SystemExit):
        _discover(
            "match",
            targets=str(tmp_path / "*.mrc"),
            tilt_files=[str(tmp_path / "*_*.xml")],
        )


def test_multiple_matches_require_wildcard(tmp_path):
    with pytest.raises(SystemExit):
        _paired(
            tmp_path,
            "*_bin4.mrc",
            ("TS_031_bin4.mrc", "TS_032_bin4.mrc"),
            "TS_03?.xml",
            ("TS_031.xml", "TS_032.xml"),
        )


def test_character_set_matches_glob(tmp_path):
    # A leading ^ is an ordinary glob member and a negation in a regular expression.
    side_dir = tmp_path / "side"
    side_dir.mkdir()
    for name in ("xa_TS_037.xml", "x^_TS_038.xml"):
        (side_dir / name).write_text("x")

    found = batch.captured_keys(str(side_dir / "x[^ab]_*.xml"))

    assert sorted(key for _, key, _ in found) == ["TS_037", "TS_038"]


def test_literal_tomogram_pattern_single_dataset(tmp_path):
    found = _paired(
        tmp_path,
        "rec_TS_037_bin4.mrc",
        ("rec_TS_037_bin4.mrc", "rec_TS_038_bin4.mrc"),
        "*.xml",
        ("rec_TS_037_bin4.xml",),
    )

    assert found == {"rec_TS_037_bin4": ["rec_TS_037_bin4.xml"]}


def test_different_binnings_have_separate_outputs(tmp_path):
    tomograms = tmp_path / "tomograms"
    tomograms.mkdir()
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    for name in ("rec_TS_037_bin4.mrc", "rec_TS_037_bin2.mrc"):
        (tomograms / name).write_text("x")
    (metadata / "TS_037.xml").write_text("x")

    tasks, _ = _matching_tasks(
        tmp_path,
        ["-i", _template(tmp_path), "-a", "7"],
        ["--tilt-files", str(metadata / "*.xml")],
        targets=str(tomograms / "rec_*_bin?.mrc"),
    )

    assert [t.dataset_id for t in tasks] == ["rec_TS_037_bin2", "rec_TS_037_bin4"]
    assert len({t.output for t in tasks}) == 2
    assert all(t.dataset.sides["--tilt-files"][0].name == "TS_037.xml" for t in tasks)


def test_side_file_spellings_group_by_tomogram(tmp_path):
    tomograms = tmp_path / "tomograms"
    tomograms.mkdir()
    (tomograms / "rec_TS_037_bin4.mrc").write_text("x")
    side_dir = tmp_path / "side"
    side_dir.mkdir()
    for name in ("TS_037_CTF.txt", "TS_037.tlt", "TS_037_ctffind4.txt"):
        (side_dir / name).write_text("x")

    found = _discover(
        "match",
        targets=str(tomograms / "rec_*_bin4.mrc"),
        tilt_files=[
            str(side_dir / "*.tlt"),
            str(side_dir / "*_CTF.txt"),
            str(side_dir / "*_ctffind4.txt"),
        ],
    )

    assert [p.name for p in found[0].sides["--tilt-files"]] == [
        "TS_037.tlt",
        "TS_037_CTF.txt",
        "TS_037_ctffind4.txt",
    ]


def test_duplicate_side_file_key_rejected(tmp_path, caplog):
    tomograms = tmp_path / "tomograms"
    tomograms.mkdir()
    (tomograms / "rec_TS_037_bin4.mrc").write_text("x")
    masks = tmp_path / "masks"
    masks.mkdir()
    for name in ("TS_037_mask1.mrc", "TS_037_mask2.mrc"):
        (masks / name).write_text("x")

    with caplog.at_level(logging.WARNING):
        found = _discover(
            "match",
            targets=str(tomograms / "rec_*_bin4.mrc"),
            target_masks=str(masks / "*_mask?.mrc"),
        )

    assert [p.name for p in found[0].sides["--target-masks"]] == ["TS_037_mask1.mrc"]
    assert len(caplog.records) == 1


def test_overlapping_patterns_deduplicate_side_files(tmp_path, caplog):
    (tmp_path / "TS_037.h5").write_text("x")
    (tmp_path / "TS_037.hdf5").write_text("x")
    (tmp_path / "TS_037_mask.mrc").write_text("x")

    with caplog.at_level(logging.WARNING):
        found = _discover(
            "pick",
            input_files=[str(tmp_path / "*.h5"), str(tmp_path / "*.hdf5")],
            search_masks=str(tmp_path / "*_mask.mrc"),
        )

    assert len(found) == 1
    assert len(found[0].inputs) == 2
    assert [p.name for p in found[0].sides["--search-masks"]] == ["TS_037_mask.mrc"]
    assert not caplog.text


@pytest.mark.parametrize(
    "targets, only, selected, warns",
    [
        pytest.param(
            "*.mrc",
            ["rec_TS_037_bin4", "TS_037"],
            ["rec_TS_037_bin4"],
            True,
            id="matches-nothing-is-reported",
        ),
        pytest.param(
            "rec_*_bin4.mrc",
            ["TS_037"],
            ["rec_TS_037_bin4"],
            False,
            id="the-captured-key",
        ),
        pytest.param(
            "rec_*_bin4.mrc",
            ["rec_TS_037_bin4"],
            [],
            True,
            id="not-the-whole-identifier",
        ),
        pytest.param("rec_*_bin4.mrc", [], [], False, id="empty-selection"),
    ],
)
def test_dataset_selection_uses_captured_key(
    tmp_path, caplog, targets, only, selected, warns
):
    (tmp_path / "rec_TS_037_bin4.mrc").write_text("x")
    (tmp_path / "rec_TS_038_bin4.mrc").write_text("x")

    with caplog.at_level(logging.WARNING):
        found = _discover("match", targets=str(tmp_path / targets), only=only)

    assert [f.dataset_id for f in found] == selected
    assert len(caplog.records) == warns


def test_multiple_patterns_fill_tilt_slot(tmp_path):
    _dataset(tmp_path)
    (tmp_path / "TS_037.tlt").write_text("-30.0 1 0.0\n0.0 2 2.0\n30.0 3 4.0\n")
    (tmp_path / "TS_037_CTF.txt").write_text("# dummy\n")
    tail = ["-i", _template(tmp_path), "-a", "7"]

    tasks, _ = _matching_tasks(
        tmp_path,
        tail,
        ["--tilt-files", str(tmp_path / "*.tlt"), str(tmp_path / "*_CTF.txt")],
    )
    argv = tasks[0].argv()
    start = argv.index("--tilt-file") + 1

    assert argv[start : start + 2] == [
        str(tmp_path / "TS_037.tlt"),
        str(tmp_path / "TS_037_CTF.txt"),
    ]


def test_deprecated_metadata_option_fills_slot(tmp_path):
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "-a", "7"]

    with pytest.warns(FutureWarning):
        tasks, _ = _matching_tasks(
            tmp_path, tail, ["--metadata", str(tmp_path / "*.xml")]
        )

    argv = tasks[0].argv()
    assert argv[argv.index("--tilt-file") + 1] == str(tmp_path / "TS_037.xml")


def _numeric_layout(tmp_path, metadata=(1, 4, 10)):
    """The Warp layout, whose ids are bare numbers that nest in one another."""
    for index in (1, 4, 10):
        (tmp_path / f"rec_Position_{index}_10.00Apx.mrc").write_text("x")
    for index in metadata:
        (tmp_path / f"Position_{index}_10.00Apx.xml").write_text("x")

    found = _discover(
        "match",
        targets=str(tmp_path / "rec_*.mrc"),
        tilt_files=[str(tmp_path / "*.xml")],
    )
    return {
        f.dataset_id: sorted(p.name for p in f.sides["--tilt-files"]) for f in found
    }


def test_numeric_ids_match_exactly(tmp_path):
    assert _numeric_layout(tmp_path) == {
        "rec_Position_1_10.00Apx": ["Position_1_10.00Apx.xml"],
        "rec_Position_4_10.00Apx": ["Position_4_10.00Apx.xml"],
        "rec_Position_10_10.00Apx": ["Position_10_10.00Apx.xml"],
    }


def test_numeric_pairing_rejects_missing_metadata(tmp_path):
    with pytest.raises(ValueError):
        _numeric_layout(tmp_path, metadata=(1,))


@pytest.mark.parametrize(
    "name, side, pattern",
    [
        pytest.param(
            "background_files",
            "background/TS_037.hdf5",
            "background/*.hdf5",
            id="background-files",
        ),
        pytest.param(
            "search_masks", "TS_037_mask.mrc", "*_mask.mrc", id="search-masks"
        ),
    ],
)
def test_pick_side_file_pairs_by_input_wildcard(tmp_path, name, side, pattern):
    (tmp_path / "rec_TS_037_bin4.hdf5").write_text("x")
    (tmp_path / side).parent.mkdir(exist_ok=True)
    (tmp_path / side).write_text("x")

    found = _discover(
        "pick",
        input_files=[str(tmp_path / "rec_*_bin4.hdf5")],
        **{name: [str(tmp_path / pattern)]},
    )

    assert len(found) == 1
    assert found[0].dataset_id == "rec_TS_037_bin4"
    flag = f"--{name.replace('_', '-')}"
    assert [p.name for p in found[0].sides[flag]] == [Path(side).name]


def _refine_tasks(tmp_path, tail, patterns=()):
    argv = ["refine", "--targets", str(tmp_path / "*.mrc")]
    argv += list(patterns)
    argv += ["--output-dir", str(tmp_path / "out"), "--"] + list(tail)
    return batch.setup(batch.parse_args(argv))


def test_refine_command_parses_as_child(tmp_path):
    _dataset(tmp_path)
    picks = tmp_path / "picks"
    picks.mkdir()
    (picks / "TS_037.star").write_text("x")
    tail = ["-i", _template(tmp_path), "--search-radius", "30"]

    tasks = _refine_tasks(tmp_path, tail, ["--poses", str(picks / "*.star")])
    namespace = batch.child_parser("refine").parse_args(tasks[0].argv())

    assert tasks[0].argv()[: len(tail)] == tail
    assert namespace.target == str(tmp_path / "TS_037.mrc")
    assert namespace.poses == str(picks / "TS_037.star")
    assert namespace.output == str(tmp_path / "out" / "TS_037_refined.star")
    assert tasks[0].output == Path(namespace.output)


def test_refine_job_preserves_tilt_file(tmp_path):
    _dataset(tmp_path)
    tail = ["-i", _template(tmp_path), "--search-radius", "30"]

    tasks = _refine_tasks(tmp_path, tail, ["--tilt-files", str(tmp_path / "*.xml")])
    argv = tasks[0].argv()

    assert argv[argv.index("--tilt-file") + 1] == str(tmp_path / "TS_037.xml")


@pytest.mark.parametrize(
    "tail,expected",
    [
        (["--n-peaks", "5"], "TS_037.star"),
        (["--n-peaks", "5", "--output-format", "relion5"], "TS_037.star"),
    ],
)
def test_pick_output_is_star_for_both_conventions(tmp_path, tail, expected):
    (tmp_path / "TS_037.hdf5").write_text("x")
    argv = ["pick", "--input-files", str(tmp_path / "*.hdf5")]
    argv += ["--output-dir", str(tmp_path / "out"), "--"] + tail

    tasks = batch.setup(batch.parse_args(argv))

    assert tasks[0].output == tmp_path / "out" / expected
    assert tasks[0].argv()[-2:] == ["--output", str(tmp_path / "out" / expected)]


def test_dataset_missing_pattern_match_rejected(tmp_path):
    for name in ("TS_037.mrc", "TS_038.mrc", "TS_037_mask.mrc"):
        (tmp_path / name).write_text("x")
    patterns = dict(
        targets=str(tmp_path / "TS_03?.mrc"),
        target_masks=str(tmp_path / "*_mask.mrc"),
    )

    with pytest.raises(ValueError):
        _discover("match", **patterns)


@pytest.mark.parametrize("missing_pattern", ["*.xml", "shared.xml"])
def test_unmatched_pattern_rejected(tmp_path, missing_pattern):
    _dataset(tmp_path, metadata=False)

    with pytest.raises(ValueError):
        _discover(
            "match",
            targets=str(tmp_path / "*.mrc"),
            tilt_files=str(tmp_path / missing_pattern),
        )


def test_side_patterns_must_match_each_dataset(tmp_path):
    _dataset(tmp_path)
    _dataset(tmp_path, name="TS_038")
    (tmp_path / "TS_037.tlt").touch()

    with pytest.raises(ValueError):
        _discover(
            "match",
            targets=str(tmp_path / "*.mrc"),
            tilt_files=[str(tmp_path / "*.xml"), str(tmp_path / "*.tlt")],
        )


def test_deselected_datasets_ignore_missing_files(tmp_path):
    _dataset(tmp_path)
    _dataset(tmp_path, name="TS_038", metadata=False)

    found = _discover(
        "match",
        targets=str(tmp_path / "*.mrc"),
        tilt_files=str(tmp_path / "*.xml"),
        only=["TS_037"],
    )

    assert [dataset.dataset_id for dataset in found] == ["TS_037"]


def test_empty_datasets_file_stops_batch(tmp_path, monkeypatch):
    _dataset(tmp_path)
    listing = tmp_path / "datasets.txt"
    listing.write_text(" \n\t\n")
    scripts = tmp_path / "scripts"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pytme batch",
            "match",
            "--targets",
            str(tmp_path / "*.mrc"),
            "--datasets",
            str(listing),
            "--script-dir",
            str(scripts),
            "--dry-run",
            "--",
            "-i",
            _template(tmp_path),
            "-a",
            "7",
        ],
    )

    with pytest.raises(SystemExit) as error:
        batch.main()

    assert error.value.code == 1
    assert not scripts.exists()


def test_missing_inputs_prevent_submission(tmp_path, monkeypatch):
    _dataset(tmp_path, metadata=False)
    submitted = []
    monkeypatch.setattr(batch.ExecutionBackend, "submit_jobs", submitted.append)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pytme batch",
            "match",
            "--targets",
            str(tmp_path / "*.mrc"),
            "--tilt-files",
            str(tmp_path / "*.xml"),
            "--",
            "-i",
            _template(tmp_path),
            "-a",
            "7",
        ],
    )

    with pytest.raises(SystemExit):
        batch.main()

    assert not submitted


@pytest.mark.parametrize(
    "old,new", [("--tomograms", "--targets"), ("--tomo-list", "--datasets")]
)
def test_legacy_options_still_parse(tmp_path, old, new):
    _dataset(tmp_path)
    listing = tmp_path / "list.txt"
    listing.write_text("TS_037\n")
    spelled = {"--targets": str(tmp_path / "*.mrc"), "--datasets": str(listing)}
    argv = ["match"]
    for option, value in spelled.items():
        argv += [old if option == new else option, value]
    argv += ["--output-dir", str(tmp_path / "out"), "--", "-i", _template(tmp_path)]
    argv += ["-a", "7"]

    with pytest.warns(FutureWarning):
        tasks = batch.setup(batch.parse_args(argv))

    assert [t.dataset_id for t in tasks] == ["TS_037"]


@pytest.mark.parametrize("force", [False, True])
def test_dry_run_skips_finished_unless_forced(tmp_path, force):
    _dataset(tmp_path)
    tasks, _ = _matching_tasks(tmp_path, ["-i", _template(tmp_path), "-a", "7"])
    tasks[0].output.parent.mkdir(exist_ok=True)
    tasks[0].output.write_text("x")
    scripts = tmp_path / "scripts"

    backend = batch.ExecutionBackend(script_dir=scripts, dry_run=True, force=force)
    ((status, message),) = backend.submit_jobs(tasks)

    assert status == ("sent" if force else "skipped")
    assert list(scripts.iterdir()) == ([scripts / "pytme_TS_037.sh"] if force else [])
    if not force:
        assert "force" in message


@pytest.mark.parametrize(
    "available, expected",
    [({"sbatch", "qsub"}, "sbatch"), ({"bsub"}, "bsub"), (set(), "bash")],
    ids=["slurm-first", "lsf", "none"],
)
def test_auto_uses_first_available_scheduler(monkeypatch, available, expected):
    monkeypatch.setattr(batch.shutil, "which", lambda x: x if x in available else None)
    assert batch.resolve_submit_command("auto") == expected
    assert batch.resolve_submit_command("qsub") == "qsub"


@pytest.mark.parametrize("launcher, ok", [(("echo", "ran"), True), (("false",), False)])
def test_shell_runs_the_script(tmp_path, monkeypatch, launcher, ok):
    _dataset(tmp_path)
    tasks, _ = _matching_tasks(tmp_path, ["-i", _template(tmp_path), "-a", "7"])
    monkeypatch.setattr(batch.Task, "launcher", property(lambda self: launcher))
    backend = batch.ExecutionBackend(submit_command="bash", script_dir=tmp_path / "s")

    ((status, message),) = backend.submit_jobs(tasks)

    assert status == ("sent" if ok else "failed")
    if ok:
        assert message.startswith("ran")


def _run_main(monkeypatch, tmp_path, submit_command="bash"):
    argv = ["pytme-batch", "match", "--targets", str(tmp_path / "*.mrc")]
    argv += ["--output-dir", str(tmp_path / "out"), "--script-dir", str(tmp_path / "s")]
    argv += ["--submit-command", submit_command, "--", "-i", _template(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["-a", "7"])
    try:
        batch.main()
    except SystemExit as exit:
        return exit.code
    return 0


def test_dry_run_writes_scripts(tmp_path, monkeypatch):
    import tempfile

    _dataset(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    argv = ["pytme-batch", "match", "--targets", str(tmp_path / "*.mrc"), "--dry-run"]
    argv += ["--output-dir", str(tmp_path / "out"), "--", "-i", _template(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["-a", "7"])

    batch.main()

    (scripts,) = (tmp_path / "tmp").iterdir()
    (script,) = scripts.glob("*.sh")
    contents = script.read_bytes()
    assert contents.startswith(b"#!/bin/bash\n")
    assert b"\r\n" not in contents


@pytest.mark.parametrize("launcher, code", [(("true",), 0), (("false",), 1)])
def test_failed_job_fails_batch(tmp_path, monkeypatch, launcher, code):
    _dataset(tmp_path)
    _dataset(tmp_path, name="TS_038")
    monkeypatch.setattr(batch.Task, "launcher", property(lambda self: launcher))

    assert _run_main(monkeypatch, tmp_path) == code


def test_finished_dataset_does_not_fail_batch(tmp_path, monkeypatch):
    _dataset(tmp_path)
    tasks, _ = _matching_tasks(tmp_path, ["-i", _template(tmp_path), "-a", "7"])
    tasks[0].output.parent.mkdir(exist_ok=True)
    tasks[0].output.write_text("x")
    monkeypatch.setattr(batch.Task, "launcher", property(lambda self: ("false",)))

    assert _run_main(monkeypatch, tmp_path) == 0


@pytest.mark.parametrize("code, stream", [(0, "stdout"), (1, "stderr")])
@pytest.mark.parametrize(
    "output, expected",
    [
        (b"scheduler message\xff\n\tdetail\n", "scheduler message\ufffd\n\tdetail"),
        (
            b"\x1b[32mscheduler message\x1b[0m\n",
            "Could not display scheduler output containing control characters.",
        ),
    ],
    ids=["invalid-bytes", "terminal-controls"],
)
def test_scheduler_output_is_plain_text(
    tmp_path, pytme, code, stream, output, expected
):
    _dataset(tmp_path)
    scheduler = tmp_path / "scheduler.py"
    scheduler.write_text(
        f"import sys\nsys.{stream}.buffer.write({output!r})\nsys.exit({code})\n"
    )

    result = pytme(
        "batch",
        "match",
        "--targets",
        "*.mrc",
        "--output-dir",
        "out",
        "--script-dir",
        "scripts",
        "--submit-command",
        shlex.join([sys.executable, str(scheduler)]),
        "--",
        "-i",
        _template(tmp_path),
        "-a",
        "7",
        cwd=tmp_path,
        env={"PYTHONUTF8": "1"},
    )

    assert result.returncode == code, result.stderr
    assert expected in result.stderr
    assert "\x1b" not in result.stderr


@pytest.mark.parametrize(
    "slot, child",
    [("--search-masks", "--search-mask"), ("--target-masks", "--target-mask")],
)
def test_match_masks_forwarded_to_child_flags(tmp_path, slot, child):
    _dataset(tmp_path, mask=True)
    tasks, _ = _matching_tasks(
        tmp_path,
        ["-i", _template(tmp_path), "-a", "7"],
        [slot, str(tmp_path / "*_mask.mrc")],
        targets=str(tmp_path / "TS_???.mrc"),
    )
    argv = tasks[0].argv()
    assert argv[argv.index(child) + 1].endswith("TS_037_mask.mrc")


def test_job_uses_batch_working_directory(tmp_path, monkeypatch):
    _dataset(tmp_path)
    tasks, _ = _matching_tasks(tmp_path, ["-i", _template(tmp_path), "-a", "7"])
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "job.sh"
    batch.ExecutionBackend(script_dir=tmp_path, dry_run=True).create_script(
        tasks[0], path=script
    )
    assert f"cd {shlex.quote(tmp_path.as_posix())}" in script.read_text().splitlines()


def test_run_scripts_use_separate_directories(tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    first, second = batch.ExecutionBackend(), batch.ExecutionBackend()
    assert first.script_dir != second.script_dir


def test_input_patterns_merge_on_their_key(tmp_path):
    for folder, name in (("ribo", "TS01_ribo.hdf5"), ("prot", "TS01_prot.hdf5")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).write_text("x")

    found = _discover(
        "pick",
        input_files=[
            str(tmp_path / "ribo" / "*_ribo.hdf5"),
            str(tmp_path / "prot" / "*_prot.hdf5"),
        ],
    )
    assert [(d.dataset_id, len(d.inputs)) for d in found] == [("TS01_ribo", 2)]


def test_submit_args_keep_paths_with_spaces_whole(tmp_path):
    import shlex

    _dataset(tmp_path)
    argv = ["match", "--targets", str(tmp_path / "*.mrc")]
    argv += ["--output-dir", str(tmp_path / "out dir"), "--", "-i", _template(tmp_path)]
    tasks = batch.setup(batch.parse_args(argv + ["-a", "7"]))
    backend = batch.ExecutionBackend(
        script_dir=tmp_path / "scripts",
        dry_run=True,
        submit_command="sbatch",
        submit_args="--output={output_file} --job-name={job_name}",
    )
    backend.submit_jobs(tasks)

    (script,) = (tmp_path / "scripts").iterdir()
    lines = script.read_text().splitlines()
    submitted = shlex.split(lines[lines.index("# Submission command") + 1][2:])
    assert submitted[0] == "sbatch" and submitted[-1] == str(script)
    assert len(submitted) == 4
    assert "out dir" in submitted[1]


def test_submit_args_may_start_with_an_option_prefix(tmp_path):
    args = batch.parse_args(
        ["match", "--targets", "*.mrc", "--submit-args", "--output={output_file} -N 1"]
        + ["--", "-i", "t.mrc"]
    )
    assert args.submit_args == "--output={output_file} -N 1"


def test_multi_word_submit_command_is_split(tmp_path):
    import shlex

    _dataset(tmp_path)
    tasks, _ = _matching_tasks(tmp_path, ["-i", _template(tmp_path), "-a", "7"])
    backend = batch.ExecutionBackend(
        script_dir=tmp_path / "scripts",
        dry_run=True,
        submit_command="sbatch --parsable",
    )
    backend.submit_jobs(tasks)

    (script,) = (tmp_path / "scripts").iterdir()
    lines = script.read_text().splitlines()
    submitted = shlex.split(lines[lines.index("# Submission command") + 1][2:])
    assert submitted[:2] == ["sbatch", "--parsable"]


def _jobs(monkeypatch, tmp_path, jobs, extra=()):
    argv = ["pytme-batch", "match", "--targets", str(tmp_path / "*.mrc"), "--dry-run"]
    argv += ["--jobs", str(jobs), "--script-dir", str(tmp_path / "s"), *extra]
    argv += ["--output-dir", str(tmp_path / "out"), "--", "-i", _template(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["-a", "7"])
    batch.main()
    scripts = sorted((tmp_path / "s").glob("*.sh"))
    listings = sorted((tmp_path / "s").glob("*.txt"))
    return scripts, listings


@pytest.mark.parametrize("jobs, sizes", [(2, [3, 2]), (8, [1, 1, 1, 1, 1])])
def test_jobs_run_each_dataset_once(tmp_path, monkeypatch, jobs, sizes):
    for index in range(5):
        _dataset(tmp_path, name=f"TS_{index}")

    scripts, listings = _jobs(monkeypatch, tmp_path, jobs)

    lines = [[shlex.split(x) for x in p.read_text().splitlines()] for p in listings]
    assert [len(job) for job in lines] == sizes
    assert {x[0] for job in lines for x in job} == {"match"}
    outputs = sorted(x[x.index("--output") + 1] for job in lines for x in job)
    assert outputs == [str(tmp_path / "out" / f"TS_{i}.hdf5") for i in range(5)]
    for script, listing in zip(scripts, listings, strict=True):
        command = shlex.split(script.read_text().replace("\\\n", " "), comments=True)
        assert command[-3:] == ["-m", "tme.cli._group", str(listing)]


@pytest.mark.parametrize("force", [False, True])
def test_jobs_leave_out_finished_unless_forced(tmp_path, monkeypatch, caplog, force):
    for index in range(3):
        _dataset(tmp_path, name=f"TS_{index}")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "TS_1.hdf5").write_text("x")

    extra = ["--force"] if force else []
    with caplog.at_level(logging.WARNING):
        (_,), (listing,) = _jobs(monkeypatch, tmp_path, 1, extra)

    assert len(listing.read_text().splitlines()) == (3 if force else 2)
    assert ("TS_1.hdf5" in listing.read_text()) == force
    assert bool(caplog.records) == (not force)


@pytest.mark.parametrize("failing, code", [((), 0), (("b",), 1), (("c",), 1)])
def test_group_runs_every_command(tmp_path, monkeypatch, failing, code):
    from tme.cli import _group, match, pick

    seen = []

    def main(kind):
        argv = sys.argv[1:]
        seen.append((kind, argv))
        if argv[0] == "b" and "b" in failing:
            raise RuntimeError
        if argv[0] == "c" and "c" in failing:
            sys.exit(1)

    listing = tmp_path / "job.txt"
    listing.write_text("match a\npick b\nmatch c 'd e'\nmatch f\n")
    monkeypatch.setattr(match, "main", lambda: main("match"))
    monkeypatch.setattr(pick, "main", lambda: main("pick"))
    monkeypatch.setattr(sys, "argv", ["group", str(listing)])

    with pytest.raises(SystemExit) as exit:
        _group.main()

    expected = [["a"], ["b"], ["c", "d e"], ["f"]]
    assert seen == list(zip(["match", "pick", "match", "match"], expected))
    assert exit.value.code == code
