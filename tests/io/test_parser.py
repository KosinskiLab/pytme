"""
Tests for the file format parsers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import pytest

from tme.io.parser import (
    MMCIFParser,
    PDBParser,
    StarParser,
    XMLParser,
)

STRUCTURES = Path(__file__).resolve().parents[1] / "data" / "Structures"
CIF, PDB = str(STRUCTURES / "5khe.cif"), str(STRUCTURES / "5khe.pdb")


PDB_KEYS = [
    "record_type",
    "atom_serial_number",
    "atom_name",
    "alternate_location_indicator",
    "residue_name",
    "chain_identifier",
    "residue_sequence_number",
    "code_for_residue_insertion",
    "atom_coordinate",
    "occupancy",
    "temperature_factor",
    "segment_identifier",
    "element_symbol",
    "charge",
    "details",
]


def test_parser_is_a_mapping():
    parser = PDBParser(PDB)

    assert list(parser.keys()) == PDB_KEYS
    assert all(key in parser for key in PDB_KEYS)
    assert "NOTPRESENT" not in parser

    assert [key for key, _ in parser.items()] == PDB_KEYS
    assert all(value is parser[key] for key, value in parser.items())
    assert all(a is parser[k] for a, k in zip(parser.values(), PDB_KEYS, strict=True))

    assert parser.get("NOTPRESENT", None) is None
    assert parser.get("NOTPRESENT", 5) == 5
    assert parser.get("record_type", None) is parser["record_type"]
    assert parser["record_type"][0].strip() == "ATOM"


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_mmcif_parser_reads_atom_site(tmp_path, newline):
    path = tmp_path / "structure.cif"
    text = Path(CIF).read_text(encoding="utf-8")
    path.write_text(text, encoding="utf-8", newline=newline)

    parser = MMCIFParser(str(path))
    assert "atom_site" in parser
    assert len(parser["atom_site"]["Cartn_x"]) == 1599


def test_star_parser_reads_loop_blocks(tmp_path):
    path = tmp_path / "particles.star"
    path.write_text(
        "data_optics\n\nloop_\n_rlnImagePixelSize\n2.62\n\n"
        "data_particles\n\nloop_\n_rlnCoordinateX\n_rlnCoordinateY\n1.0\t2.0\n"
    )
    parser = StarParser(str(path), delimiter=None)

    assert parser["data_optics"]["_rlnImagePixelSize"] == ["2.62"]
    assert parser["data_particles"]["_rlnCoordinateX"] == ["1.0"]
    assert parser["data_particles"]["_rlnCoordinateY"] == ["2.0"]


XML = """<?xml version="1.0"?>
<TiltSeries Name="ts_001" Binning="2">
  <Angles>
-60.0
-57.0
  </Angles>
  <CTF>
    <Param Name="Voltage" Value="300" />
    <Param Name="Cs" Value="2.7" />
  </CTF>
  <Empty>text</Empty>
</TiltSeries>
"""


def test_xml_parser_reads_attributes_children_and_repeats(tmp_path):
    path = tmp_path / "ts.xml"
    path.write_text(XML)
    parser = XMLParser(str(path))

    assert parser["@attributes"] == {"Name": "ts_001", "Binning": 2}

    assert parser["Angles"] == [-60.0, -57.0]
    assert parser["Empty"] == "text"

    params = [p["@attributes"] for p in parser["CTF"]["Param"]]
    assert params == [
        {"Name": "Voltage", "Value": 300},
        {"Name": "Cs", "Value": 2.7},
    ]


def test_xml_parser_converts_booleans(tmp_path):
    path = tmp_path / "b.xml"
    path.write_text('<Root><A V="true"/><B V="False"/></Root>')
    parser = XMLParser(str(path))
    assert parser["A"]["@attributes"]["V"] is True
    assert parser["B"]["@attributes"]["V"] is False
