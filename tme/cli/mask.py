"""
``pytme mask``, geometric masks and masks derived from the template density.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging

import numpy as np

from ..core.geometry import anchor
from . import _common

logger = logging.getLogger("tme.mask")

__all__ = ["get_parser", "main"]

_MODIFIERS = (
    ("--height", "height", ("tube",)),
    ("--inner-radius", "inner_radius", ("tube",)),
    ("--threshold", "threshold", ("sphere", "envelope")),
    ("--lowpass", "lowpass", ("sphere", "envelope")),
    ("--sign", "sign", ("sphere", "envelope")),
    ("--center", "center", ("ellipsoid", "tube")),
)


def _sign(data: np.ndarray) -> int:
    """+1 if the particle has positive density, -1 if negative (dark contrast)."""
    median = np.median(data)
    return 1 if data.max() - median >= median - data.min() else -1


def _sphere_radius(envelope: np.ndarray) -> float:
    """Radius about the box anchor that encloses every foreground voxel."""
    if not envelope.any():
        return 0.0
    return float(
        np.linalg.norm(np.argwhere(envelope) - anchor(envelope.shape), axis=1).max()
    )


def _sphere(*, envelope: np.ndarray | None = None, **kwargs) -> np.ndarray:
    """The smallest sphere about the box center that holds the envelope."""
    from ..mask import elliptical_mask, envelope_mask

    if envelope is None:
        envelope = envelope_mask(**kwargs)
    if not envelope.any():
        return envelope

    center = anchor(envelope.shape)
    radius = _sphere_radius(envelope)
    # Roundoff in the ellipsoid distance must not drop the farthest voxel.
    return elliptical_mask(envelope.shape, radius + 1e-6, center=center)


def create_mask(
    mask_type: str, soft_edge_width: float = 0, extend: float = 0, **kwargs
) -> np.ndarray:
    """
    Dispatch to one of the mask builders in :mod:`tme.mask`.

    Parameters
    ----------
    mask_type : {"ellipsoid", "tube", "sphere", "envelope"}
        Which builder to call.
    soft_edge_width : float, optional
        Width of the cosine falloff in voxels, applied after the builder.
    extend : float, optional
        Isotropic dilation in voxels, applied before the soft edge.
    **kwargs
        Passed to the builder.

    Returns
    -------
    np.ndarray
    """
    from ..mask import elliptical_mask, envelope_mask, soft_edge, tube_mask

    mapping = {
        "ellipsoid": elliptical_mask,
        "tube": tube_mask,
        "sphere": _sphere,
        "envelope": envelope_mask,
    }
    mask = mapping[mask_type](**kwargs)
    return soft_edge(mask, soft_edge_width=soft_edge_width, extend=extend)


def _per_axis(value: str):
    """A scalar, or per-axis values from a comma separated list."""
    floats = tuple(float(p) for p in value.split(","))
    return floats[0] if len(floats) == 1 else floats


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytme mask",
        description="Generate a template mask.",
        formatter_class=_common.HelpFormatter,
    )

    io_group = parser.add_argument_group("Input / Output")
    io_group.add_argument(
        "--input",
        "-i",
        type=_common.existing_file,
        required=True,
        help="Template density, which sets the mask's shape and spacing.",
    )
    io_group.add_argument(
        "-o",
        "--output",
        help="Output path. Defaults to <template_basename>_mask_<type>.mrc "
        "in the current directory.",
    )

    type_group = parser.add_argument_group(
        "Mask type", "Exactly one of these picks what is built."
    )
    mode = type_group.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--radius",
        type=_per_axis,
        help="Ellipsoid radius in Å, one value or one per axis (5,8,10).",
    )
    mode.add_argument(
        "--outer-radius",
        type=float,
        help="Tube outer radius in Å. Needs --height.",
    )
    mode.add_argument(
        "--auto",
        choices=("sphere", "envelope"),
        help="Build the mask from the template density. envelope is the outline of "
        "the particle, sphere the smallest sphere about the box center that holds it.",
    )

    tube_group = parser.add_argument_group("Tube")
    tube_group.add_argument(
        "--height",
        type=float,
        help="Height in Å along --symmetry-axis.",
    )
    tube_group.add_argument(
        "--inner-radius",
        type=float,
        help="Tube inner radius in Å. Omit for a solid tube.",
    )
    tube_group.add_argument(
        "--symmetry-axis",
        type=int,
        default=2,
        help="Axis the tube runs along.",
    )

    auto_group = parser.add_argument_group(
        "Auto",
        "The outline is the largest connected body above the threshold, holes filled.",
    )
    auto_group.add_argument(
        "--threshold",
        type=float,
        help="Density value of the outline. Picked by Otsu's method by default.",
    )
    auto_group.add_argument(
        "--lowpass",
        type=float,
        help="Lowpass in Å applied before the threshold, recommended for noisy maps.",
    )
    auto_group.add_argument(
        "--sign",
        choices=("auto", "positive", "negative"),
        help="Sign of the particle's density, negative for dark contrast. "
        "Detected by default.",
    )

    geom_group = parser.add_argument_group("Ellipsoid and tube")
    geom_group.add_argument(
        "--center",
        type=_per_axis,
        help="Mask center in voxels, one value per axis in the template's axis order "
        "(e.g. 23.5,29,29). The box center by default.",
    )

    edge_group = parser.add_argument_group("Soft edge (all types)")
    edge_group.add_argument(
        "--soft-edge-width",
        type=float,
        help="Width of the cosine falloff in Å, 0 for a hard edge. Defaults to 2 "
        "voxels with --auto and to 0 otherwise.",
    )
    edge_group.add_argument(
        "--extend",
        type=float,
        help="Dilate the mask by this many Å before the soft edge. Defaults to 3 "
        "voxels with --auto and to 0 otherwise.",
    )
    return parser


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)

    if args.radius is not None:
        args.mask_type = "ellipsoid"
    elif args.outer_radius is not None:
        args.mask_type = "tube"
    else:
        args.mask_type = args.auto

    if args.output is None:
        args.output = f"{_common.file_stem(args.input)}_mask_{args.mask_type}.mrc"

    for flag, dest, types in _MODIFIERS:
        if getattr(args, dest) is not None and args.mask_type not in types:
            parser.error(f"{flag} only applies to {' or '.join(types)} masks.")

    if args.mask_type == "tube" and args.height is None:
        parser.error("--outer-radius builds a tube, which also needs --height.")
    return args


def main():
    _common.setup_logging()
    args = parse_args()

    from ..io import Density

    mask_type = args.mask_type
    auto = args.auto is not None

    _common.print_entry(logger)

    template = Density.from_file(args.input)
    _common.print_density("Input", template, logger)
    spacing = float(np.mean(template.spacing))

    if auto:
        from ..mask import _otsu

        sign = {"positive": 1, "negative": -1}.get(args.sign)
        sign = sign or _sign(template.data)
        data = sign * template.data
        if args.lowpass is not None:
            from ..filters import apply_lowpass

            data = apply_lowpass(data, args.lowpass, template.spacing)

        threshold = _otsu(data) if args.threshold is None else sign * args.threshold
        params = {
            "data": data,
            "threshold": threshold,
        }
        if mask_type == "sphere":
            from ..mask import envelope_mask

            params = {"envelope": envelope_mask(**params)}
    else:
        center = args.center
        if center is None:
            center = anchor(template.shape)

        params = {"shape": template.shape, "center": center}
        if mask_type == "tube":
            params["symmetry_axis"] = args.symmetry_axis
            params["outer_radius"] = args.outer_radius
            params["inner_radius"] = args.inner_radius or 0.0
            params["height"] = args.height
        else:
            params["radius"] = args.radius

    display = {"Type": mask_type, "Output": args.output}
    shown = {
        key: value
        for key, value in params.items()
        if key not in ("data", "shape", "spacing", "envelope")
    }
    if auto:
        shown["threshold"] = (
            f"{sign * threshold:.5g} (Otsu)"
            if args.threshold is None
            else args.threshold
        )
        shown["lowpass"] = args.lowpass
        shown["sign"] = "positive" if sign > 0 else "negative"
        if mask_type == "sphere":
            radius = _sphere_radius(params["envelope"])
            physical = radius * np.asarray(template.spacing)
            if np.allclose(physical, physical[0]):
                physical = float(np.mean(physical))
            shown["radius"] = _common.format_quantity(physical, "Å")

    for key in ("radius", "outer_radius", "inner_radius", "height", "lowpass"):
        if shown.get(key) is not None and not (auto and key == "radius"):
            shown[key] = _common.format_quantity(shown[key], "Å")

    if shown.get("center") is not None:
        shown["center"] = _common.format_quantity(shown["center"], "voxels")
    if shown.get("symmetry_axis") is not None:
        axis = shown["symmetry_axis"]
        if -3 <= axis < 3:
            shown["symmetry_axis"] = f"{'XYZ'[axis]} ({axis})"

    display.update(
        {
            _common.sanitize_name(key): value
            for key, value in shown.items()
            if value is not None
        }
    )

    # Defaults are voxel counts, the measured lower limit of a margin was 3 voxels.
    voxel = spacing if auto else 0.0
    extend = 3 * voxel if args.extend is None else args.extend
    soft_edge_width = args.soft_edge_width
    if soft_edge_width is None:
        soft_edge_width = 2 * voxel
    display["Soft Edge Width"] = _common.format_quantity(soft_edge_width, "Å")
    display["Extend"] = _common.format_quantity(extend, "Å")
    _common.print_block(name="Mask", data=display, logger=logger)

    if mask_type == "ellipsoid":
        params["radius"] = _common.to_voxels(args.radius, template.spacing)
    elif mask_type == "tube":
        for key in ("outer_radius", "inner_radius", "height"):
            params[key] = float(_common.to_voxels(params[key], spacing))

    try:
        mask = create_mask(
            mask_type=mask_type,
            soft_edge_width=float(_common.to_voxels(soft_edge_width, spacing)),
            extend=float(_common.to_voxels(extend, spacing)),
            **params,
        )
    except ValueError as error:
        get_parser().error(str(error))

    if not np.any(mask):
        hint = " Check --threshold and --sign." if auto else ""
        get_parser().error(f"The mask is empty.{hint}")

    power = (template.data - np.median(template.data)) ** 2
    if power.any():
        share = float((mask * power).sum() / power.sum())
        logger.info(f"\nMask-weighted template energy: {share:.1%}")
        # Few templates are meant to be cut, so this usually means wrong units.
        if share < 0.5:
            logger.warning(
                "The mask drops most of the template. Lengths are in Å, not voxels."
            )

    _common.ensure_directory(args.output)
    template.replace(data=np.asarray(mask, dtype=np.float32)).to_file(args.output)
    logger.info(f"\nWrote {args.output}.")


if __name__ == "__main__":
    main()
