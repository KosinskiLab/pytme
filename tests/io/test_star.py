"""
Tests for generic STAR serialization.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import pytest

from tme.io import read_star, write_star


def test_write_star_writes_arbitrary_blocks(tmp_path: Path):
    path = tmp_path / "tables.star"
    data = {
        "data_images": {
            "_imageName": ["first.mrc", "second.mrc"],
            "_imageWeight": [0.25, 0.75],
        },
        "data_models": {
            "_modelName": ["reference"],
        },
    }

    write_star(path, data)

    text = path.read_text()
    assert text.index("data_images") < text.index("data_models")
    assert read_star(path)["data_images"] == {
        "_imageName": ["first.mrc", "second.mrc"],
        "_imageWeight": ["0.25", "0.75"],
    }


def test_write_star_multiple_rows(tmp_path: Path):
    path = tmp_path / "optics.star"
    write_star(
        path,
        {
            "data_optics": {
                "_rlnOpticsGroup": [1, 2],
                "_rlnImagePixelSize": [4.5, 2.25],
            }
        },
    )

    assert read_star(path)["data_optics"] == {
        "_rlnOpticsGroup": ["1", "2"],
        "_rlnImagePixelSize": ["4.5", "2.25"],
    }


def test_write_star_rejects_unequal_column_lengths(tmp_path: Path):
    with pytest.raises(ValueError):
        write_star(
            tmp_path / "invalid.star",
            {"data_particles": {"_x": [1, 2], "_y": [3]}},
        )


def test_write_star_atomic_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "output.star"
    path.write_text("previous")
    real_replace = Path.replace

    def fail_replace(self: Path, target: str | Path) -> Path:
        if self.name.endswith(".partial"):
            raise RuntimeError("interrupted")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(RuntimeError, match="interrupted"):
        write_star(path, {"data_values": {"_value": [1]}})

    assert path.read_text() == "previous"
    assert path.with_name("output.star.partial").exists()


ROUND_TRIP_VALUES = [
    "/data/my tomo.mrc",
    "",
    "it's",
    "tab\tseparated",
    '"leading',
    "'leading",
    'trailing"',
    'say "hi" now',
    "it's 'quoted' text",
    "_underscore",
    "#hash",
    "dataset",
    "loop",
]


def test_star_roundtrip_quoted_values(tmp_path: Path):
    path = tmp_path / "values.star"
    n = len(ROUND_TRIP_VALUES)
    write_star(
        path,
        {
            "data_values": {
                "_name": ROUND_TRIP_VALUES,
                "_score": list(range(n)),
                "_other": list(reversed(ROUND_TRIP_VALUES)),
            }
        },
    )

    assert read_star(path)["data_values"] == {
        "_name": ROUND_TRIP_VALUES,
        "_score": [str(i) for i in range(n)],
        "_other": list(reversed(ROUND_TRIP_VALUES)),
    }


@pytest.mark.parametrize("value", ["two\nlines", "carriage\rreturn", "a\" b' c"])
def test_write_star_rejects_unrepresentable_values(tmp_path: Path, value: str):
    path = tmp_path / "invalid.star"
    path.write_text("previous")
    with pytest.raises(ValueError):
        write_star(path, {"data_values": {"_value": [value]}})
    assert path.read_text() == "previous"


def test_read_star_reads_relion_quoted_values(tmp_path: Path):
    path = tmp_path / "relion.star"
    path.write_text(
        "data_particles\n\nloop_\n_rlnTomoName #1\n_rlnCoordinateX #2\n"
        "\"/data/my tomo.mrc\"   12.5\n'other tomo.mrc' 3\nplain.mrc\t4\n"
    )

    assert read_star(path)["data_particles"] == {
        "_rlnTomoName": ["/data/my tomo.mrc", "other tomo.mrc", "plain.mrc"],
        "_rlnCoordinateX": ["12.5", "3", "4"],
    }


def test_read_star_comments_and_quoted_hashes(tmp_path: Path):
    path = tmp_path / "comments.star"
    path.write_text(
        "  # comment before the first block\n"
        "data_particles\n\nloop_\n_name #1\n_score #2\n"
        '"#quoted name" 1 # trailing comment\n'
        "  # comment between rows\n"
        "'name # inside' 2 # another comment\n"
        "plain#hash.mrc 3 # more than two tokens in this comment\n"
    )

    assert read_star(path)["data_particles"] == {
        "_name": ["#quoted name", "name # inside", "plain#hash.mrc"],
        "_score": ["1", "2", "3"],
    }


def test_read_star_delimited_comments(tmp_path: Path):
    path = tmp_path / "tabs.star"
    path.write_text(
        "data_particles\n\nloop_\n_name\n_score\n"
        "  # comment between header and rows\n"
        "my file.mrc\t1\t# trailing comment\n"
        "plain#hash.mrc\t2 # another comment\n"
    )

    assert read_star(path, delimiter="\t")["data_particles"] == {
        "_name": ["my file.mrc", "plain#hash.mrc"],
        "_score": ["1", "2"],
    }


def test_read_star_validates_width_after_comments(tmp_path: Path):
    path = tmp_path / "broken.star"
    path.write_text("data_particles\n\nloop_\n_a\n_b\n1 # missing second value\n")

    with pytest.raises(ValueError):
        read_star(path)


@pytest.mark.parametrize("row", ["1.0 2.0 3.0", "1.0", "/data/my tomo.mrc 2.0"])
def test_read_star_rejects_rows_with_wrong_width(tmp_path: Path, row: str):
    path = tmp_path / "broken.star"
    path.write_text(f"data_particles\n\nloop_\n_rlnA\n_rlnB\n5.0 6.0\n{row}\n7.0 8.0\n")

    with pytest.raises(ValueError):
        read_star(path)


@pytest.mark.parametrize(
    "text",
    ["loop_\n_rlnCoordinateX\n1\n", "data_ particles\nloop_\n_rlnCoordinateX\n1\n"],
    ids=["no-block", "spaced-name"],
)
def test_read_star_rejects_content_outside_blocks(tmp_path: Path, text: str):
    path = tmp_path / "bad.star"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_star(path)


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_read_star_delimited_width_validation(tmp_path: Path, newline: str):
    path = tmp_path / "tabs.star"
    path.write_text(
        "data_\n\nloop_\n_a\n_b\nmy file.mrc\t1\nother\t2\t3\n", newline=newline
    )

    with pytest.raises(ValueError):
        read_star(path, delimiter="\t")

    path.write_text("data_\n\nloop_\n_a\n_b\nmy file.mrc\t1\n", newline=newline)
    assert read_star(path, delimiter="\t")["data_"] == {
        "_a": ["my file.mrc"],
        "_b": ["1"],
    }


def test_read_star_reads_non_loop_blocks(tmp_path: Path):
    path = tmp_path / "general.star"
    path.write_text(
        'data_general\n\n_rlnTomoSizeX 4096\n_rlnTomoName "my tomo"\n\n'
        "data_particles\n\nloop_\n_rlnCoordinateX\n_rlnCoordinateY\n1 2\n"
    )

    data = read_star(path)
    assert data["data_general"] == {
        "_rlnTomoSizeX": ["4096"],
        "_rlnTomoName": ["my tomo"],
    }
    assert data["data_particles"] == {
        "_rlnCoordinateX": ["1"],
        "_rlnCoordinateY": ["2"],
    }


def test_read_star_marker_prefixed_values(tmp_path: Path):
    path = tmp_path / "names.star"
    path.write_text("data_particles\nloop_\n_name\n_kind\ndata/TS_01.mrc loop_a\n")
    assert read_star(path)["data_particles"] == {
        "_name": ["data/TS_01.mrc"],
        "_kind": ["loop_a"],
    }


def test_read_star_trims_headers(tmp_path: Path):
    path = tmp_path / "spaced.star"
    path.write_text("data_particles\nloop_\n  _a \t\n_b #2  \n1 2\n")
    assert read_star(path)["data_particles"] == {"_a": ["1"], "_b": ["2"]}


def test_read_star_empty_loop_columns(tmp_path: Path):
    path = tmp_path / "empty.star"
    path.write_text("data_particles\nloop_\n_a\n_b\n")
    assert read_star(path)["data_particles"] == {"_a": [], "_b": []}


def test_read_star_data_prefixed_row(tmp_path: Path):
    path = tmp_path / "rows.star"
    path.write_text("data_particles # note\nloop_\n_name\n_score\ndata_001.mrc 5\n")
    assert read_star(path)["data_particles"] == {
        "_name": ["data_001.mrc"],
        "_score": ["5"],
    }


def test_star_values_survive_quoting(tmp_path):
    values = ["3'-5' exonuclease", "a b", '"x" y', "_x", "#x", "data_x", "loop_x", "C"]
    path = tmp_path / "quoted.star"
    write_star(path, {"data_values": {"_rlnText": values}})
    assert read_star(path)["data_values"]["_rlnText"] == values
