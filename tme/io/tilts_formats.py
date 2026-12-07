"""
Readers for tilt series metadata files.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import re
import warnings
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from .parser import XMLParser
from .star import read_star
from .tilts import _CTF_COLUMNS, _OPTICS, TiltGeometry, TiltSeries

__all__ = []


def read(path: str) -> "TiltSeries":
    """Read a tilt series from a metadata file, see :py:meth:`TiltSeries.from_file`."""
    lower = path.lower()
    if lower.endswith("xml"):
        return _read_warp_xml(path)
    if lower.endswith("star"):
        return _read_star(path)

    first_line = _first_line(path)
    if first_line.startswith("# AreTomo Alignment"):
        return _read_aretomo_aln(path)
    if first_line.startswith("# Columns:"):
        return _read_aretomo_ctf(path)
    if _is_imod_defocus(first_line):
        return _read_imod_defocus(path)

    try:
        return _read_text(path)
    except ValueError as angle_error:
        # Anything _read_text rejects is malformed or CTFFIND4, the final fallback.
        try:
            return _read_ctffind(path)
        except Exception:
            raise ValueError(
                f"{angle_error} It is not a CTFFIND4 file either, those name "
                "their version in a comment, nor an IMOD defocus file, those "
                "state a view range and a tilt angle range per line."
            ) from None


def _first_line(path: str) -> str:
    """First non-empty line of ``path``, stripped."""
    with open(path, encoding="utf-8") as infile:
        return next((x.strip() for x in infile if x.strip()), "")


def _lines(path: str) -> list[str]:
    """Non-empty lines of ``path``, stripped."""
    with open(path, encoding="utf-8") as infile:
        return [x.strip() for x in infile if x.strip()]


def _ctf_columns(ctf: dict | None, broadcast_to: int | None = None) -> dict:
    """
    Reader CTF output as :py:class:`TiltSeries` fields, None leaves all unset.

    Readers state either a defocus pair ``defocus_1`` and ``defocus_2`` or the
    mean ``defocus`` and half difference ``defocus_delta`` Warp uses. A scalar
    is repeated ``broadcast_to`` times.
    """
    ctf = dict(ctf or {})
    if "defocus_1" in ctf:
        first, second = ctf.pop("defocus_1"), ctf.pop("defocus_2", None)
        ctf["defocus"] = first
        if second is not None:
            ctf["defocus"] = np.add(first, second) / 2
            ctf["defocus_delta"] = np.subtract(first, second) / 2

    columns = {}
    for name in _CTF_COLUMNS:
        value = ctf.get(name)
        if broadcast_to is not None and value is not None and np.ndim(value) == 0:
            value = np.full(broadcast_to, value)
        columns[name] = value
    columns.update(
        {n: _one_value(n, ctf[n]) for n in _OPTICS if ctf.get(n) is not None}
    )
    return columns


def _one_value(name: str, value: ArrayLike) -> float:
    """Return a scalar from a single value or a column of identical values."""
    if np.ndim(value) == 0:
        return float(value)

    unique = {float(x) for x in np.atleast_1d(value)}
    if len(unique) != 1:
        raise ValueError(
            f"{name} must be one value for the series, got {sorted(unique)}"
        )
    return unique.pop()


def _ctf_series(ctf: dict) -> "TiltSeries":
    """Partial record from a CTF-only file, no angles."""
    hand = ctf.pop("defocus_handedness", None)
    axis_angle = ctf.pop("axis_angle", None)

    geometry = None
    if hand is not None or axis_angle is not None:
        geometry = TiltGeometry(defocus_handedness=hand, axis_angle=axis_angle)
    return TiltSeries(geometry=geometry, **_ctf_columns(ctf))


def _read_warp_xml(path: str) -> "TiltSeries":
    """Read angles, exposure and, where stated, CTF from a Warp/M XML file."""
    data = XMLParser(path)
    angles = data.get("Angles")
    if angles is None:
        raise ValueError(f"{path} has no 'Angles' entry.")

    attributes = data.get("@attributes", {})
    geometry = TiltGeometry(
        angles,
        axis_angle=data.get("AxisAngle"),
        level_x=attributes.get("LevelAngleX", 0.0),
        level_y=attributes.get("LevelAngleY", 0.0),
        # Warp writes it on every tilt series, so absent means an older file.
        defocus_handedness=-1.0 if attributes.get("AreAnglesInverted") else 1.0,
    )
    return TiltSeries(
        geometry=geometry,
        exposure=data["Dose"],
        use_tilt=data.get("UseTilt"),
        **_ctf_columns(_ctf_from_xml(data), broadcast_to=geometry.n_tilts),
    )


def _ctf_from_xml(source: str | XMLParser) -> dict | None:
    """
    Read Warp/M CTF parameters from a path or parsed XML document.

    Lengths are in angstroms and angles in degrees.
    Return None if CTF parameters are missing or grids contain placeholders.
    """
    warp_ctf = {
        "defocus": ("Defocus", "GridCTF", 1e4),
        "defocus_delta": ("DefocusDelta", "GridCTFDefocusDelta", 0.5e4),
        "astigmatism_angle": ("DefocusAngle", "GridCTFDefocusAngle", 1),
        "phase_shift": ("PhaseShift", "GridCTFPhase", 180.0),
        "acceleration_voltage": ("Voltage", None, 1),
        "spherical_aberration": ("Cs", None, 1e7),
        "amplitude_contrast": ("Amplitude", None, 1),
    }

    data = source if isinstance(source, XMLParser) else XMLParser(source)
    if "CTF" not in data:
        return None

    params = {
        x["@attributes"]["Name"]: x["@attributes"]["Value"]
        for x in data["CTF"]["Param"]
    }

    grids = {}
    if "GridCTF" in data:
        nodes = [node for _, node, _ in warp_ctf.values() if node is not None]
        if not all(node in data for node in nodes):
            return None

        # Before CTF estimation Warp writes each grid as a single placeholder node.
        if any(isinstance(data[node]["Node"], dict) for node in nodes):
            return None

        grids = {
            node: [x["@attributes"]["Value"] for x in data[node]["Node"]]
            for node in nodes
        }

    output = {}
    for name, (param, node, scale) in warp_ctf.items():
        value = grids.get(node, params.get(param))
        if value is None:
            return None
        value = np.array(value) if isinstance(value, list) else float(value)
        output[name] = value * scale
    return output


def _first_column(block: dict, columns: str | Sequence[str]) -> ArrayLike | None:
    """Return the first non-None column, or None."""
    if isinstance(columns, str):
        columns = (columns,)
    return next((block[c] for c in columns if block.get(c) is not None), None)


def _star_ctf(block: dict, mapping: dict) -> dict:
    """Extract and scale CTF columns using the supplied mapping."""
    output = {}
    for name, (columns, scale) in mapping.items():
        value = _first_column(block, columns)
        if value is not None:
            try:
                value = [float(x) * scale for x in value]
            except Exception:
                # A column that does not parse as a number is left as produced.
                pass
        output[name] = value
    return output


def _read_star(path: str) -> "TiltSeries":
    """Read a STOPGAP wedgelist, Warp tomostar or RELION STAR file."""
    # Source column and unit scale per CTF field. Tuples list alternative names.
    stopgap_ctf = {
        "defocus_1": (("_defocus1", "_defocus"), 1e4),
        "defocus_2": ("_defocus2", 1e4),
        "phase_shift": ("_pshift", 1),
        "acceleration_voltage": ("_voltage", 1),
        "spherical_aberration": ("_cs", 1e7),
        "amplitude_contrast": ("_amp_contrast", 1),
    }

    relion_ctf = {
        "defocus_1": ("_rlnDefocusU", 1),
        "defocus_2": ("_rlnDefocusV", 1),
        "astigmatism_angle": ("_rlnDefocusAngle", 1),
        "phase_shift": ("_rlnPhaseShift", 1),
    }

    data = read_star(path)
    tomostar = data.get("data_", {})
    axis_angle, ctf, level_x = None, None, 0.0
    if "data_stopgap_wedgelist" in data:
        block = data["data_stopgap_wedgelist"]
        tomograms = np.unique(block.get("_tomo_num", []))
        if tomograms.size > 1:
            raise ValueError(
                f"{path} describes {tomograms.size} tomograms. Pass a wedgelist "
                "holding only the tomogram being matched."
            )
        # sg_wedgelist_add_entry.m writes _exposure only for a nonzero exposure.
        angles, weights = block.get("_tilt_angle"), block.get("_exposure")
        ctf = _star_ctf(block, stopgap_ctf)

        # Wedgelist does not state a tilt axis. Therefore, we average the
        # defocus pair, as STOPGAP does in calculate_local_defocii.m.
        if ctf.get("defocus_2") is not None:
            ctf["defocus_1"] = np.add(ctf["defocus_1"], ctf.pop("defocus_2")) / 2

    elif "_wrpAngleTilt" in tomostar and "_wrpDose" in tomostar:
        angles, weights = tomostar["_wrpAngleTilt"], tomostar["_wrpDose"]
        axis_angle = tomostar.get("_wrpAxisAngle")
    else:
        keys = list(data)
        if len(keys) != 1:
            raise ValueError(f"Expected one 'data_*' field, got {len(keys)} {keys}")

        block = data[keys[0]]
        if block.get("_rlnTomoTiltSeriesStarFile") is not None:
            raise ValueError(
                f"{path} is the RELION project index, which names tilt series "
                "rather than stating one. Point --tilt-file at a file it lists "
                "in _rlnTomoTiltSeriesStarFile, resolved against the RELION "
                "project directory."
            )

        # Prefer RELION angles; otherwise use the nominal ones supplied to aligner.
        angles = _first_column(
            block, ("_rlnTomoYTilt", "_rlnTomoNominalStageTiltAngle")
        )
        # Warp's tilt matrix for t is RELION's projection for -t.
        if angles is not None:
            angles = -np.asarray(angles, dtype=np.float64)

        axis_angle = _first_column(
            block, ("_rlnTomoZRot", "_rlnTomoNominalTiltAxisAngle")
        )
        weights = block.get("_rlnMicrographPreExposure")
        ctf = _star_ctf(block, relion_ctf)

        x_tilt = block.get("_rlnTomoXTilt")
        if x_tilt is not None:
            x_tilt = np.asarray(x_tilt, dtype=float)
            if np.ptp(x_tilt) > 0.1:
                warnings.warn(
                    f"{path} states _rlnTomoXTilt from {x_tilt.min():.2f} to "
                    f"{x_tilt.max():.2f} degrees, using their mean.",
                    stacklevel=2,
                )
            level_x = float(np.mean(x_tilt))

    if angles is None:
        raise ValueError(f"Could not find column angles in {path}")

    geometry = TiltGeometry(
        angles,
        axis_angle=axis_angle,
        level_x=level_x,
    )
    return TiltSeries(
        geometry=geometry,
        exposure=weights,
        **_ctf_columns(ctf, broadcast_to=geometry.n_tilts),
    )


def _read_text(path: str) -> "TiltSeries":
    """
    Read a plain text angle file.

    One angle per line as IMOD ``.tlt``, the three columns of AreTomo3
    ``_TLT.txt``, or columns named by a ``# fields:`` header, see
    :py:func:`_read_named_text`.
    """
    _TEXT_LAYOUTS = (
        "A plain text angle file is one tilt angle per line, as IMOD writes to "
        ".tlt and .rawtlt, or the three columns AreTomo3 writes to _TLT.txt, "
        "(angle, one-based acquisition index, exposure). Any other table needs a "
        "'# fields:' header naming its columns."
    )

    fields = _text_fields(path)
    if fields is not None:
        return _read_named_text(path, fields)

    try:
        data = np.loadtxt(path, ndmin=2)
    except Exception:
        raise ValueError(f"{path} is not a table of numbers. {_TEXT_LAYOUTS}") from None

    n_columns = data.shape[1]
    angles, weights = None, None
    if n_columns == 1:
        # Other tools write this layout in their own sign, so only IMOD's names are trusted.
        if not path.lower().endswith((".tlt", ".rawtlt")):
            raise ValueError(
                f"{path} has one column but is not an IMOD .tlt or .rawtlt. "
                "Add a '# fields: angle' header to use the angles as stated."
            )
        # IMOD's layout, negated as in _read_imod_defocus.
        angles = -data[:, 0]
    elif n_columns == 3:
        index, per_image = data[:, 1], data[:, 2]
        if np.all(index == np.rint(index)) and np.unique(index).size == index.size:
            weights = _accumulate_exposure(per_image, index, path)
            angles = data[:, 0]

    if angles is None:
        raise ValueError(f"{path} has {n_columns} columns. {_TEXT_LAYOUTS}")

    return TiltSeries(
        geometry=TiltGeometry(angles),
        exposure=weights,
    )


def _accumulate_exposure(
    per_image: np.ndarray, index: np.ndarray, path: str
) -> np.ndarray:
    """
    Exposure accumulated before each tilt, zero for the first acquired.

    ``index`` orders the acquisition. File order matches it only for a
    unidirectional scheme. Indices missing below the largest are removed
    tilts, which still exposed the specimen.
    """
    order = np.argsort(index)
    accumulated = np.cumsum(per_image[order]) - per_image[order]
    accumulated = accumulated[np.argsort(order)]

    missing = np.setdiff1d(np.arange(1, index.max() + 1), index)
    if missing.size:
        warnings.warn(
            f"{path} lacks acquisition indices {missing.astype(int).tolist()}, "
            f"counted at the mean exposure {per_image.mean():.3g}.",
            stacklevel=3,
        )
        accumulated = accumulated + np.searchsorted(missing, index) * per_image.mean()
    return accumulated


# Column names of the '# fields:' header, each the TiltSeries field it fills.
_TEXT_GEOMETRY = ("defocus_handedness", "level_x", "level_y")
_TEXT_COLUMNS = (
    ("angle", "exposure", "axis_angle", "use_tilt")
    + _CTF_COLUMNS
    + _TEXT_GEOMETRY
    + _OPTICS
)


def _text_fields(path: str) -> list[str] | None:
    """Column names of a ``# fields:`` header, or None without one."""
    with open(path, encoding="utf-8") as infile:
        for line in infile:
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith("#"):
                return None
            header = stripped.lstrip("#").strip()
            if header.lower().startswith("fields:"):
                return header[len("fields:") :].split()
    return None


def _read_named_text(path: str, fields: list[str]) -> "TiltSeries":
    """Read a text table with a ``# fields:`` header."""
    unknown = [x for x in fields if x not in _TEXT_COLUMNS]
    if unknown:
        raise ValueError(
            f"{path} names {unknown} in its '# fields:' header. Known names are "
            f"{sorted(_TEXT_COLUMNS)}"
        )
    repeated = sorted({x for x in fields if fields.count(x) > 1})
    if repeated:
        raise ValueError(f"{path} names {repeated} twice in its '# fields:' header")

    if "angle" not in fields:
        raise ValueError(f"Required 'angle' column in '# fields:' missing from {path}.")

    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != len(fields):
        raise ValueError(
            f"{path} states {data.shape[1]} columns but its '# fields:' header "
            f"names {len(fields)}"
        )

    columns = {name: data[:, i] for i, name in enumerate(fields)}
    if "spherical_aberration" in columns:
        columns["spherical_aberration"] = columns["spherical_aberration"] * 1e7

    geometry = TiltGeometry(
        columns.pop("angle"),
        axis_angle=columns.pop("axis_angle", None),
        **{n: _one_value(n, columns[n]) for n in _TEXT_GEOMETRY if n in columns},
    )
    return TiltSeries(
        geometry=geometry,
        exposure=columns.get("exposure"),
        use_tilt=columns.get("use_tilt"),
        **_ctf_columns(columns),
    )


def _read_columns(
    path: str, columns: dict[str, int], width: int
) -> tuple[dict, list[str], set[int]]:
    """
    Read selected columns, comments and row widths from a text table.

    ``columns`` maps names to zero-based indices. Each row needs at least ``width``
    columns. Omit columns missing from every row; reject partially missing columns.
    """
    lines = _lines(path)

    comments = [x for x in lines if x.startswith("#")]
    rows = [x.split() for x in lines if not x.startswith("#")]
    if any(len(row) < width for row in rows):
        raise ValueError(f"{path} has a row with fewer than {width} columns")

    output = {}
    for name, index in columns.items():
        stated = [row[index] for row in rows if len(row) > index]
        if not stated:
            continue
        if len(stated) != len(rows):
            raise ValueError(
                f"{path} states '{name}' on {len(stated)} of its {len(rows)} rows"
            )
        output[name] = np.array(stated, dtype=np.float64)
    return output, comments, {len(row) for row in rows}


def _read_aretomo_aln(path: str) -> "TiltSeries":
    """Read angles and per-tilt axis angles from an AreTomo3 ``.aln`` file."""
    rows, dark, offset = [], {}, 0.0
    with open(path, encoding="utf-8") as infile:
        for line in infile:
            if not line.lstrip().startswith("#"):
                rows.append(line.split())
                continue
            key, _, value = line.lstrip("# ").partition("=")
            if key.strip() == "DarkFrame":
                index, _, angle = value.split()
                dark[int(index)] = float(angle)
            elif key.strip() == "AlphaOffset":
                offset = float(value)

    rows = [row for row in rows if len(row) == 10]
    if not rows:
        raise ValueError(f"{path} states no ten column AreTomo3 global block")
    values = np.array(rows, dtype=np.float64)

    # DarkFrame lines index the raw stack, as _TLT.txt and _CTF.txt do.
    use_tilt = np.ones(len(rows) + len(dark), dtype=bool)
    use_tilt[list(dark)] = False
    angles = np.zeros(use_tilt.size)
    angles[list(dark)] = list(dark.values())
    angles[use_tilt] = values[:, 9]

    # Dark tilts were not aligned, so they take their neighbours' axis angle.
    kept = np.flatnonzero(use_tilt)
    axis_angle = np.interp(np.arange(use_tilt.size), kept, values[:, 1])

    # AlphaOffset is included in the retained TILT angles.
    geometry = TiltGeometry(angles, axis_angle=axis_angle, angle_offset=offset)
    return TiltSeries(geometry=geometry, use_tilt=None if not dark else use_tilt)


def _is_imod_defocus(first_line: str) -> bool:
    """Detect an IMOD defocus file from its first non-empty line."""
    if not first_line or first_line.startswith("#"):
        return False

    fields = first_line.split()
    if len(fields) not in (5, 6):
        return False
    try:
        values = [float(x) for x in fields]
    except ValueError:
        return False

    # After version 2 the first line is a header, flags then four reserved zeros.
    if len(fields) == 6 and values[-1] >= 3:
        return all(value == 0 for value in values[1:5])

    # Versions 1 and 2 start with data, a view range that counts from one.
    if not all(value.is_integer() and value >= 1 for value in values[:2]):
        return False
    return len(fields) == 5 or values[-1] == 2


def _read_imod_defocus(path: str) -> "TiltSeries":
    """
    Read per-view IMOD tilt angles and CTF fits.

    Each row gives a one-based view range, a tilt angle range, and defocus in
    nanometres with positive underfocus. pytme accepts one view per fit.
    The first field of the v3 header sums these flags.

        +----+----------------------------------------------------+
        |  1 | Two defocus values and the axis angle of the first |
        +----+----------------------------------------------------+
        |  2 | Astigmatism angle in radians                       |
        +----+----------------------------------------------------+
        |  4 | A phase shift column                               |
        +----+----------------------------------------------------+
        |  8 | Phase shift in radians                             |
        +----+----------------------------------------------------+
        | 16 | Reverse the defocus gradient on import             |
        +----+----------------------------------------------------+
        | 32 | A cut-on frequency column, which pytme rejects     |
        +----+----------------------------------------------------+
    """
    lines = _lines(path)

    flags, rows = 0, [x.split() for x in lines]
    header = rows[0]
    if len(header) == 6 and float(header[-1]) >= 3:
        flags, rows = int(float(header[0])), rows[1:]
    if not rows:
        raise ValueError(f"{path} contains no IMOD defocus fits.")

    width = 5 + 2 * bool(flags & 1) + bool(flags & 4) + bool(flags & 32)
    # Versions 1 and 2 carry the version as a sixth value on their first line.
    if len(rows[0]) == width + 1 and flags == 0:
        rows[0] = rows[0][:width]

    if any(len(row) != width for row in rows):
        raise ValueError(f"Expected {width} columns per IMOD fit in {path}.")

    if flags & 32:
        raise ValueError(f"IMOD cut-on frequencies are unsupported ({path}).")

    data = np.asarray(rows, dtype=np.float64)
    if np.any(data[:, 0] != data[:, 1]):
        raise ValueError(
            f"IMOD fits spanning multiple views in {path}. "
            "Use per-view fits or the reconstruction .tlt for angles alone."
        )

    data = data[np.argsort(data[:, 0])]
    views = data[:, 0].astype(int)
    gaps = np.flatnonzero(np.diff(views) != 1)
    if gaps.size:
        index = gaps[0]
        if views[index] == views[index + 1]:
            raise ValueError(f"Duplicate IMOD fit for view {views[index]} in {path}.")
        raise ValueError(f"Missing IMOD fit for view {views[index] + 1} in {path}.")

    # Negate IMOD angles for tomograms finished with clip rotx.
    angles = -data[:, 2]

    ctf = {"defocus_1": data[:, 4] * 10}
    if flags & 1:
        second = data[:, 5] * 10
        # Ctfplotter writes zero as the second value when astigmatism is absent.
        ctf["defocus_2"] = np.where(second == 0, ctf["defocus_1"], second)
        ctf["astigmatism_angle"] = data[:, 6]
        if flags & 2:
            ctf["astigmatism_angle"] = np.degrees(ctf["astigmatism_angle"])

    if flags & 4:
        phase = data[:, width - 1]
        ctf["phase_shift"] = np.degrees(phase) if flags & 8 else phase

    # A vertical tilt axis in the aligned stack needs no astigmatism rotation.
    # Negating the angles gives the default defocus handedness of -1.
    geometry = TiltGeometry(
        angles,
        axis_angle=np.zeros_like(angles),
        defocus_handedness=1.0 if flags & 16 else -1.0,
    )
    return TiltSeries(geometry=geometry, **_ctf_columns(ctf))


def _read_aretomo_ctf(path: str) -> "TiltSeries":
    """
    Read a whitespace-delimited AreTomo3 ``*_CTF.txt`` file with columns

        #1 micrograph number
        #2 defocus1 [Å]
        #3 defocus2 [Å]
        #4 azimuth of astigmatism [deg]
        #5 additional phase shift [rad]
        #6 cross-correlation
        #7 spacing [Å]
        #8 dfHand

    Column 8 is ignored. AreTomo3 turns the tomogram over by rotating a refined
    tilt axis when it fits -1, after writing this file, and corrects with one
    fixed gradient, which is handedness -1 here.
    """
    columns = {
        "defocus_1": 1,
        "defocus_2": 2,
        "astigmatism_angle": 3,
        "phase_shift": 4,
    }
    output, _, _ = _read_columns(path, columns, width=5)

    output["defocus_handedness"] = -1.0
    output["phase_shift"] = np.degrees(output["phase_shift"])
    return _ctf_series(output)


def _read_ctffind(path: str) -> "TiltSeries":
    """Read CTF, and the CTFFIND5 tilt axis angle if any, from a CTFFIND4/5 file."""
    columns = {
        "defocus_1": 1,
        "defocus_2": 2,
        "astigmatism_angle": 3,
        "phase_shift": 4,
        # Column 8, since CTFFIND5 gained the tilt estimate. CTFFIND4 stops at 7.
        "axis_angle": 7,
    }

    # Micrograph number, cross correlation and spacing make 7 required columns.
    output, comments, widths = _read_columns(path, columns, width=7)
    if not any("ctffind" in line.lower() for line in comments):
        # AreTomo3 .aln also parses as a table of numbers.
        raise ValueError(f"{path} has no CTFFIND4 version line in its comments")

    if not widths <= {7, 10}:
        # The _avrot.txt beside it carries the same header, one spectrum per row.
        raise ValueError(
            f"{path} states {sorted(widths)} columns, CTFFIND4 states 7 and "
            "CTFFIND5 states 10"
        )

    # If ctffind was run without --determine-tilt this states all zero.
    if "axis_angle" in output and not np.any(output["axis_angle"]):
        del output["axis_angle"]

    parameter_regex = {
        "acceleration_voltage": r"acceleration voltage: ([0-9.]+) keV",
        "spherical_aberration": r"spherical aberration: ([0-9.]+) mm",
        "amplitude_contrast": r"amplitude contrast: ([0-9.]+)",
    }
    for line in comments:
        for parameter, regex_pattern in parameter_regex.items():
            match = re.search(regex_pattern, line)
            if match:
                output[parameter] = float(match.group(1))

    output["phase_shift"] = np.degrees(output["phase_shift"])
    if "spherical_aberration" in output:
        output["spherical_aberration"] *= 1e7
    return _ctf_series(output)
