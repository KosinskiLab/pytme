"""
Parsers for atomic structure and metadata file formats.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import gzip
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from re import compile as re_compile
from typing import Any

import numpy as np

from ._files import is_gzipped

__all__ = [
    "GROParser",
    "MMCIFParser",
    "PDBParser",
    "StarParser",
    "XMLParser",
    "parse_column",
]


def parse_column(values: Sequence) -> np.ndarray:
    """
    Text column as an int, float or str array.

    Zero-padded integers such as ``001`` stay text, since they are usually names.
    """
    values = [str(x) for x in values]
    integers = []
    for value in values:
        try:
            integers.append(int(value))
        except ValueError:
            continue
        if str(integers[-1]) != value:
            return np.asarray(values)

    if len(integers) == len(values):
        return np.asarray(integers)
    try:
        return np.asarray(values, dtype=float)
    except ValueError:
        return np.asarray(values)


class Parser(ABC):
    """
    Base class for structure file parsers.

    Subclasses implement :py:meth:`Parser.parse_input`. Empty lines and lines
    starting with ``#`` are dropped before parsing.

    Parameters
    ----------
    filename : str
        File to parse, optionally gzipped, read as UTF-8 with a UTF-16 fallback.
    kwargs : dict, optional
        Passed to :py:meth:`Parser.parse_input`.
    """

    def __init__(self, filename: str, **kwargs) -> None:
        with open(filename, "rb") as infile:
            data = infile.read()
        if is_gzipped(filename):
            data = gzip.decompress(data)
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError:
            data = data.decode("utf-16")

        data = data.replace("\r\n", "\n")
        data = deque(filter(lambda line: line and line[0] != "#", data.split("\n")))
        self._data = self.parse_input(data, **kwargs)

    def __getitem__(self, key: str):
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        if not self._data:
            return f"{self.__class__.__name__}(empty)"

        lines = [f"{self.__class__.__name__}:"]
        try:
            for key, value in sorted(self._data.items()):
                if isinstance(value, (list, tuple)):
                    lines.append(f"  {key}: length {len(value)}")
                elif isinstance(value, dict):
                    lines.append(f"  {key}: dict with {len(value)} keys")
                elif isinstance(value, str):
                    lines.append(f"  {key}: str")
                else:
                    lines.append(f"  {key}: {type(value).__name__}")
        except Exception:
            pass

        return "\n".join(lines)

    def get(self, key: str, default: Any = None):
        return self._data.get(key, default)

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    @abstractmethod
    def parse_input(self, lines: deque[str]) -> dict:
        """
        Parse the lines of a file into a dictionary.

        Parameters
        ----------
        lines : deque of str
            Lines of the file.

        Returns
        -------
        dict
            Parsed data.
        """


class PDBParser(Parser):
    """
    Parse PDB files [1]_.

    References
    ----------
    .. [1]  https://www.cgl.ucsf.edu/chimera/docs/UsersGuide/tutorials/pdbintro.html
    """

    def parse_input(self, lines: deque[str]) -> dict:
        metadata = {
            "resolution": re_compile(
                r"(.)+?(EFFECTIVE RESOLUTION\s+\(ANGSTROMS\)){1}(.)+?(\d+\.\d+)(\s)*$"
            ),
            "reconstruction_method": re_compile(
                r"(.)+?(RECONSTRUCTION METHOD)+(.)+?(\w+\s*\w+)(\s)*$"
            ),
            "electron_source": re_compile(r"(.)+?(SOURCE)+(.)+?(\w+\s*\w+)(\s)*$"),
            "illumination_mode": re_compile(
                r"(.)+?(ILLUMINATION MODE)+(.)+?(\w+\s*\w+)(\s)*$"
            ),
            "microscope_mode": re_compile(
                r"(.)+?(IMAGING MODE)+(.)+?(\w+\s*\w+)(\s)*$"
            ),
            "microscope_model": re_compile(
                r"(.)+?(MICROSCOPE MODEL)+(.+?:\s+)+?(.+)(\s)*$"
            ),
        }

        data = {
            "record_type": [],
            "atom_serial_number": [],
            "atom_name": [],
            "alternate_location_indicator": [],
            "residue_name": [],
            "chain_identifier": [],
            "residue_sequence_number": [],
            "code_for_residue_insertion": [],
            "atom_coordinate": [],
            "occupancy": [],
            "temperature_factor": [],
            "segment_identifier": [],
            "element_symbol": [],
            "charge": [],
            "details": {},
        }
        data["details"]["resolution"] = np.nan

        for line in lines:
            if line.startswith("REMARK"):
                matches = [(key, metadata[key].match(line)) for key in metadata]
                matches = [match for match in matches if match[1]]
                for key, match in matches:
                    data["details"][key] = match.group(4)
                    _ = metadata.pop(key)
            elif line.startswith("ATOM") or line.startswith("HETATM"):
                data["record_type"].append(line[0:6])
                data["atom_serial_number"].append(line[6:11])
                data["atom_name"].append(line[12:16])
                data["alternate_location_indicator"].append(line[16])
                data["residue_name"].append(line[17:20])

                data["chain_identifier"].append(line[21])
                data["residue_sequence_number"].append(line[22:26])
                data["code_for_residue_insertion"].append(line[26])
                data["atom_coordinate"].append((line[30:38], line[38:46], line[46:54]))
                data["occupancy"].append(line[54:60])
                data["temperature_factor"].append(line[60:66])
                data["segment_identifier"].append(line[72:76])
                data["element_symbol"].append(line[76:78])
                data["charge"].append(line[78:80])

        data["details"]["resolution"] = float(data["details"]["resolution"])

        return data


class MMCIFParser(Parser):
    """
    Parse MMCIF files, following the approach of atomium [1]_.

    References
    ----------
    .. [1]  Ireland, S. M., & Martin, A. C. R. (2020). atomium (Version 1.0.0)
            [Computer software]. https://doi.org/10.1093/bioinformatics/btaa072
    """

    def parse_input(self, lines: deque[str]) -> dict:
        lines = self._consolidate_strings(lines)
        blocks = self._split_in_blocks(lines)
        mmcif_dict = {}
        for block in blocks:
            if block["lines"][0] == "loop_":
                mmcif_dict[block["category"]] = self._loop_block_to_dict(block)
            else:
                mmcif_dict[block["category"]] = self._non_loop_block_to_dict(block)
        return mmcif_dict

    @staticmethod
    def _consolidate_strings(lines: deque[str]) -> deque[str]:
        """Join semicolon-delimited multi-line strings onto the preceding line."""
        new_lines = deque()
        while lines:
            line = lines.popleft()
            if line.startswith(";"):
                string = [line[1:].strip()]
                while not lines[0].startswith(";"):
                    string.append(lines.popleft())
                lines.popleft()
                text = " ".join(string)
                quote = "'" if '"' in text else '"'
                new_lines[-1] += f" {quote}{text}{quote}"
            else:
                new_lines.append(line)
        return new_lines

    @staticmethod
    def _split_in_blocks(lines: deque[str]) -> list[dict]:
        category = None
        block, blocks = [], []
        while lines:
            line = lines.popleft()
            if line.startswith("data_"):
                continue
            if line.startswith("_"):
                line_category = line.split(".")[0]
                if line_category != category:
                    if category:
                        blocks.append({"category": category[1:], "lines": block})
                    category = line_category
                    block = []
            if line.startswith("loop_"):
                if category:
                    blocks.append({"category": category[1:], "lines": block})
                category = lines[0].split(".")[0]
                block = []
            block.append(line)
        if block:
            blocks.append({"category": category[1:], "lines": block})
        return blocks

    @staticmethod
    def _non_loop_block_to_dict(block: dict) -> dict:
        d = {}
        for index in range(len(block["lines"]) - 1):
            if block["lines"][index + 1][0] != "_":
                block["lines"][index] += " " + block["lines"][index + 1]
        block["lines"] = [line for line in block["lines"] if line[0] == "_"]
        for line in block["lines"]:
            name = line.split(".")[1].split()[0]
            value = " ".join(line.split()[1:])
            d[name] = value
        return d

    def _loop_block_to_dict(self, block: dict) -> dict:
        names, lines = [], []
        body_start = 0
        for index, line in enumerate(block["lines"][1:], start=1):
            if not line.startswith("_" + block["category"]):
                body_start = index
                break
        names = [line.split(".")[1].rstrip() for line in block["lines"][1:body_start]]
        lines = [self._split_line(line) for line in block["lines"][body_start:]]
        # reunites broken lines
        for n in range(len(lines) - 1):
            while n < len(lines) - 1 and len(lines[n]) + len(lines[n + 1]) <= len(
                names
            ):
                lines[n] += lines.pop(n + 1)
        res = {name: [] for name in names}
        for line in lines:
            for name, value in zip(names, line):
                res[name].append(value)
        return res

    @staticmethod
    def _split_line(line: str) -> list[str]:
        """Split ``line`` into CIF values, without their quotes."""
        return _star_tokens(line)[0]


class GROParser(Parser):
    """
    Parse GRO files in Gromos87 format [1]_.

    References
    ----------
    .. [1] https://manual.gromacs.org/archive/5.0.4/online/gro.html
    """

    def parse_input(self, lines: deque[str], **kwargs) -> dict:
        data = {
            "title": [],
            "num_atoms": [],
            "record_type": [],
            "residue_number": [],
            "residue_name": [],
            "atom_name": [],
            "atom_number": [],
            "atom_coordinate": [],
            "segment_identifier": [],
            "velocity": [],
            "box_vectors": [],
            "time": [],
        }

        if not lines:
            return data

        time_pattern = re_compile(r"t=\s*(\d+\.?\d*)")
        file_index = -1

        # GRO files can be concatenated. Parse one per iteration.
        while lines:
            file_index += 1
            str_file_index = str(file_index)

            title = lines.popleft()
            data["title"].append(title)

            time_match = time_pattern.search(title)
            if time_match:
                data["time"].append(float(time_match.group(1)))

            try:
                num_atoms = int(lines.popleft())
                data["num_atoms"].append(num_atoms)
            except (ValueError, IndexError):
                return data

            if num_atoms <= 0:
                continue

            valid_atoms = 0
            for _ in range(num_atoms):
                if not lines:
                    break

                line = lines.popleft()

                try:
                    res_num = int(line[:5])
                    res_name = line[5:10].strip()
                    atom_name = line[10:15].strip()
                    atom_num = int(line[15:20])

                    coord = (float(line[20:28]), float(line[28:36]), float(line[36:44]))

                    vel = None
                    if len(line) >= 68:
                        vel = (
                            float(line[44:52]),
                            float(line[52:60]),
                            float(line[60:68]),
                        )
                except (ValueError, IndexError):
                    continue

                valid_atoms += 1
                data["residue_number"].append(res_num)
                data["residue_name"].append(res_name)
                data["atom_name"].append(atom_name)
                data["atom_number"].append(atom_num)
                data["atom_coordinate"].append(coord)
                data["velocity"].append(vel)

            data["segment_identifier"].extend([str_file_index] * valid_atoms)
            data["record_type"].extend(["ATOM"] * valid_atoms)

            if lines:
                box_line = lines.popleft()
                try:
                    data["box_vectors"].append([float(val) for val in box_line.split()])
                except ValueError:
                    pass

        return data


# Matches "...", '...' or an unquoted word. Quoted values may contain spaces.
_STAR_TOKEN = re_compile(r"""(?<!\S)(?:"(.*?)"|'(.*?)')(?!\S)|(\S+)""")


class StarParser(Parser):
    """
    Parse STAR files [1]_.

    References
    ----------
    .. [1]  Hall, S. R. (1991). The STAR file: a new format for electronic data
            transfer and archiving. J. Chem. Inf. Comput. Sci. 31, 326-333.
            https://doi.org/10.1021/ci00002a020
    """

    def parse_input(self, lines: deque[str], delimiter: str | None = None) -> dict:
        ret, category, block = {}, None, []
        while lines:
            raw = lines.popleft()
            line = raw.strip()
            tokens, content = _star_tokens(raw)

            # Only these exact tokens are structure, so values may start with them.
            if line.startswith("data_") and len(tokens) == 1:
                if category is not None:
                    ret[category] = _star_columns(ret[category], block)
                    block = []
                category = tokens[0]
                ret.setdefault(category, {})
                continue

            if line == "loop_":
                continue

            if not tokens:
                continue

            if category is None:
                raise ValueError(f"{line!r} comes before any data_ block.")

            if line.startswith("_"):
                # A loop column, or a key with its value outside a loop.
                ret[category][tokens[0]] = tokens[1:2]
                continue

            line_split = tokens if delimiter is None else content.split(delimiter)
            if len(line_split) != len(ret[category]):
                raise ValueError(
                    f"Row {len(block) + 1} of '{category}' has {len(line_split)} "
                    f"values but {len(ret[category])} columns: {line!r}"
                )
            block.append(line_split)

        if category is not None:
            ret[category] = _star_columns(ret[category], block)
        return ret


def _star_tokens(line: str) -> tuple[list[str], str]:
    """Values of ``line`` and the line without its trailing comment."""
    tokens = []
    for match in _STAR_TOKEN.finditer(line):
        unquoted = match.group(3)
        if unquoted is not None and unquoted.startswith("#"):
            return tokens, line[: match.start()].rstrip()
        tokens.append(next(group for group in match.groups() if group is not None))
    return tokens, line


def _star_columns(columns: dict, rows: list) -> dict:
    # Without rows, an empty loop keeps its columns and a key its value.
    if not rows:
        return columns
    return {name: list(column) for name, column in zip(columns, zip(*rows))}


class XMLParser(Parser):
    """Parse XML files."""

    def parse_input(self, lines: deque[str], **kwargs) -> dict:
        import xml.etree.ElementTree as ET

        root = ET.fromstring("\n".join(lines))
        return self._element_to_dict(root)

    def _element_to_dict(self, element: Any) -> dict:
        result = {}

        if element.attrib:
            result["@attributes"] = {
                k: self._convert_value(v) for k, v in element.attrib.items()
            }

        children = list(element)
        if not children:
            if element.text and element.text.strip():
                text = element.text.strip()
                if "\n" in text:
                    result = [
                        self._convert_value(line.strip())
                        for line in text.split("\n")
                        if line.strip()
                    ]
                else:
                    result = self._convert_value(text)
        else:
            for child in children:
                child_dict = self._element_to_dict(child)

                if child.tag not in result:
                    result[child.tag] = child_dict
                else:
                    if not isinstance(result[child.tag], list):
                        result[child.tag] = [result[child.tag]]
                    result[child.tag].append(child_dict)

        return result

    def _convert_value(self, value_str: str) -> int | float | bool | str:
        if value_str.lower() in ("true", "false"):
            return value_str.lower() == "true"

        try:
            return int(value_str)
        except ValueError:
            pass

        try:
            return float(value_str)
        except ValueError:
            pass

        return value_str
