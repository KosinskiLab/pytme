"""
Tests for the output path of ``pytme match``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import pytest


def _output(argv, tmp_path, target="tomo2.mrc"):
    from tme.cli.match import parse_args

    for name in (target, "template.mrc"):
        (tmp_path / name).write_bytes(b"")

    args = parse_args(
        [
            "-m",
            str(tmp_path / target),
            "-i",
            str(tmp_path / "template.mrc"),
            "-a",
            "7",
            *argv,
        ]
    )
    return args.output


@pytest.mark.parametrize(
    "target,expected",
    [
        ("tomo2.mrc", "tomo2.hdf5"),
        ("tomo2.map.gz", "tomo2.hdf5"),
        ("tomo2_subset.h5", "tomo2_subset.hdf5"),
    ],
)
def test_output_name_uses_target(tmp_path, target, expected):
    assert _output([], tmp_path, target=target) == expected


def test_explicit_output_preserved(tmp_path):
    assert _output(["-o", "run7.hdf5"], tmp_path) == "run7.hdf5"


def test_pickle_is_not_a_match_output_format(tmp_path):
    with pytest.raises(SystemExit) as error:
        _output(["-o", "run7.pickle"], tmp_path)
    assert error.value.code == 2


def test_output_directory_created(tmp_path):
    output = tmp_path / "results" / "run7" / "out.hdf5"
    assert _output(["-o", str(output)], tmp_path) == str(output)
    assert output.parent.is_dir()
