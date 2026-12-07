"""
Read and write data in the STAR format.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from .. import version as _version
from ._files import quote
from .parser import StarParser

__all__ = ["read_star", "write_star"]


def read_star(
    filename: str | Path, delimiter: str | None = None
) -> dict[str, dict[str, list[str]]]:
    """
    Read a STAR file into column-oriented string data.

    Parameters
    ----------
    filename : str or pathlib.Path
        STAR file to read.
    delimiter : str, optional
        Column separator, whitespace by default.

    Returns
    -------
    dict
        Block names to mappings of column names to values.

    Raises
    ------
    ValueError
        If a row does not have one value per column.
    """
    try:
        parser = StarParser(str(filename), delimiter=delimiter)
    except ValueError as exc:
        raise ValueError(f"{filename}: {exc}") from exc
    return dict(parser.items())


def _is_single(value: object) -> bool:
    """Whether ``value`` is one value rather than a column, numpy scalars included."""
    return isinstance(value, str) or not hasattr(value, "__len__")


def write_star(
    filename: str | Path,
    data: Mapping[str, Mapping[str, Sequence]],
) -> None:
    """
    Write column-oriented STAR data to disk.

    Parameters
    ----------
    filename : str or pathlib.Path
        Output path. The completed file atomically replaces this path.
    data : mapping
        Block names to mappings of column names to values. Columns within a
        block must have equal length. A block of single values is written as
        key-value pairs rather than a loop. Insertion order is preserved.

    Raises
    ------
    ValueError
        If columns in a block have different lengths, or a value contains a
        line break or cannot be quoted.
    """
    path = Path(filename)
    partial = path.with_name(path.name + ".partial")
    blocks = []
    for block_name, block in data.items():
        columns = list(block)
        if all(_is_single(values) for values in block.values()):
            blocks.append((block_name, block, None))
            continue

        lengths = {len(values) for values in block.values()}
        if len(lengths) > 1:
            raise ValueError(f"Columns in '{block_name}' must have equal length.")
        blocks.append((block_name, block, columns))

    with partial.open(mode="w", encoding="utf-8") as handle:
        handle.write(f"# Created using pytme (version {_version()}).\n\n")

        for block_name, block, columns in blocks:
            if columns is None:
                handle.write(f"{block_name}\n\n")
                handle.writelines(
                    f"{key}\t{quote(str(value))}\n" for key, value in block.items()
                )
                handle.write("\n")
                continue

            handle.write(f"{block_name}\n\nloop_\n")
            handle.writelines(f"{column}\n" for column in columns)
            for row in zip(*(block[column] for column in columns)):
                handle.write("\t".join(quote(str(value)) for value in row) + "\n")
            handle.write("\n")
    partial.replace(path)
