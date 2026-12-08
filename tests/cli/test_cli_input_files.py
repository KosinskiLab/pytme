"""
Tests that a missing input file is an argument error.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import importlib
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "module,arguments",
    [
        ("template", ["-m", "{missing}", "--spacing", "2", "-o", "out.mrc"]),
        ("mask", ["-i", "{missing}", "--radius", "2", "-o", "out.mrc"]),
        ("average", ["-t", "{missing}", "--poses", "{present}", "-b", "4"]),
        ("average", ["-t", "{present}", "--poses", "{missing}", "-b", "4"]),
        ("pick", ["--input", "{missing}"]),
        ("pick", ["--input", "{present}", "--background-file", "{missing}"]),
        ("pick", ["--input", "{present}", "--search-mask", "{missing}"]),
        ("pick", ["--input", "{present}", "--template-mask", "{missing}"]),
    ],
)
def test_missing_input_is_an_argument_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    module: str,
    arguments: list[str],
):
    present = tmp_path / "present.dat"
    present.touch()
    missing = tmp_path / "missing.dat"
    parser = importlib.import_module(f"tme.cli.{module}").get_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args(
            [
                argument.format(present=present, missing=missing)
                for argument in arguments
            ]
        )

    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "Traceback" not in stderr
