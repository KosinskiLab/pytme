"""
File name and compression helpers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import re

__all__ = ["is_gzipped", "quote", "strip_gz"]


def strip_gz(filename: str) -> str:
    """``filename`` without a trailing ``.gz``."""
    return filename[:-3] if filename.lower().endswith(".gz") else filename


def quote(text: str) -> str:
    """
    ``text`` as one STAR or CIF value, quoted when needed.

    Raises
    ------
    ValueError
        If ``text`` holds a line break, or both quote types followed by whitespace.
    """
    if "\n" in text or "\r" in text:
        raise ValueError(f"Values cannot contain line breaks: {text!r}")

    # Unquoted, these prefixes would be read as a header, block, comment or keyword.
    special = ("_", "#", "$", "'", '"', ";", "[", "]", "data", "loop", "save", "stop")
    if text and not any(x.isspace() for x in text) and not text.startswith(special):
        return text

    # A quote ends a value only when whitespace follows it.
    for mark in ('"', "'"):
        if not re.search(rf"{mark}\s", text):
            return f"{mark}{text}{mark}"
    raise ValueError(f"Cannot quote a value with both quote types: {text!r}")


def is_gzipped(filename: str) -> bool:
    """
    Whether ``filename`` holds gzip data.

    Raises
    ------
    ValueError
        If the content and a ``.gz`` suffix disagree.
    """
    with open(filename, "rb") as handle:
        gzipped = handle.read(2) == b"\x1f\x8b"

    if gzipped != (strip_gz(filename) != filename):
        state = "is gzipped" if gzipped else "is not gzipped"
        raise ValueError(f"{filename} {state}, but its .gz suffix does not match.")
    return gzipped
