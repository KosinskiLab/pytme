"""
Tests that the flags renamed in version 1.0 still accept their old spellings.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import importlib

import pytest

RENAMED = [
    ("pick", "--n-peaks", "--num-peaks", "n_peaks", "7", ["--input", "{file}"]),
    (
        "pick",
        "--search-mask",
        "--target-mask",
        "search_mask",
        "{file}",
        ["--input", "{file}"],
    ),
    ("pick", "--search-mask", "-M", "search_mask", "{file}", ["--input", "{file}"]),
    ("pick", "--input", "--input-file", "input_file", "{file}", []),
    ("pick", "--input", "--input-files", "input_file", "{file}", []),
    (
        "pick",
        "--background-file",
        "--background-files",
        "background_file",
        "{file}",
        ["-i", "{file}"],
    ),
    (
        "average",
        "--targets",
        "--tomograms",
        "targets",
        "{file}",
        ["--poses", "{file}", "-b", "4"],
    ),
    (
        "average",
        "--coordinate-scale",
        "--scale",
        "coordinate_scale",
        "2",
        ["-t", "{file}", "--poses", "{file}", "-b", "4"],
    ),
    (
        "template",
        "--input",
        "--data",
        "input",
        "{file}",
        ["-o", "out.mrc", "--spacing", "4"],
    ),
    (
        "template",
        "--input",
        "-m",
        "input",
        "{file}",
        ["-o", "out.mrc", "--spacing", "4"],
    ),
    (
        "template",
        "--spacing",
        "--sampling-rate",
        "spacing",
        "4",
        ["-i", "{file}", "-o", "out.mrc"],
    ),
    (
        "template",
        "--input-spacing",
        "--input-sampling-rate",
        "input_spacing",
        "2",
        ["-i", "{file}", "-o", "out.mrc", "--spacing", "4"],
    ),
    (
        "match",
        "--spacing",
        "--sampling-rate",
        "spacing",
        "4",
        ["-m", "{file}", "-i", "{file}", "-a", "180"],
    ),
    (
        "match",
        "--constraints",
        "--orientations",
        "constraints",
        "{file}",
        ["-m", "{file}", "-i", "{file}", "-a", "180"],
    ),
    (
        "match",
        "--constraints-cone",
        "--orientations-cone",
        "constraints_cone",
        "30",
        ["-m", "{file}", "-i", "{file}", "-a", "180"],
    ),
    (
        "match",
        "--mesh-mode",
        "--orientations-mode",
        "mesh_mode",
        "inward",
        ["-m", "{file}", "-i", "{file}", "-a", "180"],
    ),
    (
        "average",
        "--poses",
        "--orientations",
        "poses",
        "{file}",
        ["-t", "{file}", "-b", "4"],
    ),
    (
        "align",
        "--poses",
        "--orientations",
        "poses",
        "{file}",
        ["-i", "{file}"],
    ),
    (
        "refine",
        "--poses",
        "--orientations",
        "poses",
        "{file}",
        ["-m", "{file}", "-i", "{file}", "--search-radius", "10"],
    ),
]


@pytest.mark.parametrize("module,new,old,dest,value,rest", RENAMED)
def test_deprecated_flag_parses_and_warns(
    tmp_path, module, new, old, dest, value, rest
):
    present = tmp_path / "present.mrc"
    present.touch()
    parser = importlib.import_module(f"tme.cli.{module}").get_parser()
    fill = [x.format(file=present) for x in [*rest, value]]
    rest, value = fill[:-1], fill[-1]

    with pytest.warns(FutureWarning):
        old_args = parser.parse_args([*rest, old, value])
    new_args = parser.parse_args([*rest, new, value])

    assert getattr(old_args, dest) == getattr(new_args, dest)
    assert getattr(new_args, dest) not in (None, parser.get_default(dest))
    if old.startswith("--orientations"):
        help_text = parser.format_help()
        assert new in help_text
        assert old not in help_text


@pytest.mark.parametrize(
    "module,argv",
    [
        ("average", ["-t", "{file}", "--poses", "{file}", "-b", "4"]),
        ("template", ["-i", "{file}", "-o", "out.mrc", "--spacing", "4"]),
        ("pick", ["-i", "{file}", "-b", "{file}"]),
    ],
)
def test_current_short_flag_has_no_warning(tmp_path, module, argv, recwarn):
    present = tmp_path / "present.mrc"
    present.touch()
    parser = importlib.import_module(f"tme.cli.{module}").get_parser()
    parser.parse_args([x.format(file=present) for x in argv])
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]
