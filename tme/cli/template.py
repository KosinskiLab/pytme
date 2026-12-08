"""
``pytme template`` preparation for matching.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging

import numpy as np

from . import _common

logger = logging.getLogger("tme.template")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a template from an atomic model or density.",
        formatter_class=_common.HelpFormatter,
    )

    io_group = parser.add_argument_group("Input / Output")
    io_group.add_argument(
        "--input",
        "-i",
        "-m",
        "--data",
        dest="input",
        type=_common.existing_file,
        required=True,
        action=_common.RenamedAction,
        deprecated=["-m", "--data"],
        help="Atomic model (PDB, mmCIF, GRO) or MRC density; gzip supported.",
    )
    io_group.add_argument(
        "-o",
        "--output",
        type=str,
        help="Output density file. Defaults to <basename>_<spacing>Apx.mrc "
        "in the current directory.",
    )

    box_group = parser.add_argument_group("Box")
    box_group.add_argument(
        "--box-size",
        type=_common.check_bounded_dtype(int, 1),
        help="Output box edge length in voxels. Defaults to about twice the "
        "template size.",
    )
    box_group.add_argument(
        "--spacing",
        "--sampling-rate",
        type=_common.check_bounded_dtype(float, 1e-6),
        required=True,
        action=_common.RenamedAction,
        help="Output spacing in Å per voxel.",
    )
    box_group.add_argument(
        "--input-spacing",
        "--input-sampling-rate",
        type=_common.check_bounded_dtype(float, 1e-6),
        action=_common.RenamedAction,
        help="Input spacing (Å per voxel). Defaults to the density header "
        "or --spacing for atomic models.",
    )

    modulation_group = parser.add_argument_group("Modulation")
    modulation_group.add_argument(
        "--invert-contrast",
        action="store_true",
        help="Flip the sign of template values.",
    )
    modulation_group.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror the template along z to reverse handedness.",
    )
    modulation_group.add_argument(
        "--scramble-phases",
        action="store_true",
        help="Randomize template phases to estimate background scores.",
    )
    modulation_group.add_argument(
        "--lowpass",
        type=_common.check_bounded_dtype(float, 0),
        help="Lowpass resolution in Å. Defaults to Nyquist; 0 disables filtering.",
    )
    modulation_group.add_argument(
        "--no-centering",
        action="store_true",
        help="Skip template centering.",
    )

    alignment_group = parser.add_argument_group("Alignment")
    alignment_group.add_argument(
        "--align-axis",
        type=int,
        choices=(0, 1, 2),
        help="Align a template principal axis with x (0), y (1) or z (2).",
    )
    alignment_group.add_argument(
        "--align-eigenvector",
        type=_common.check_bounded_dtype(int, 0),
        default=0,
        help="Eigenvector to align (0 = largest eigenvalue).",
    )
    alignment_group.add_argument(
        "--flip-axis",
        action="store_true",
        help="Align in the negative direction of --align-axis.",
    )
    alignment_group.add_argument(
        "--contour-level",
        type=float,
        default=0.0,
        help="Density cutoff for aligning maps, centering templates, and "
        "estimating the default box size.",
    )
    return parser


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)
    if args.output is None:
        spacing = np.format_float_positional(args.spacing, trim="-")
        args.output = f"{_common.file_stem(args.input)}_{spacing}Apx.mrc"
    return args


def main():
    _common.setup_logging()
    args = parse_args()

    import jax
    import jax.numpy as jnp

    from ..core.background import scramble_phases
    from ..core.geometry import next_fast_len
    from ..filters import apply_lowpass
    from ..io import Density, Structure, is_structure_file

    _common.print_entry(logger)
    _common.ensure_directory(args.output)

    if is_structure_file(args.input):
        structure = Structure.from_file(args.input)
        spacing = args.spacing
        if args.input_spacing is not None:
            spacing = args.input_spacing

        if args.align_axis is not None:
            rmat = structure.align_to_axis(
                axis=args.align_axis,
                flip=args.flip_axis,
                eigenvector_index=args.align_eigenvector,
            )
            structure = structure.rigid_transform(rotation=rmat)
        d = structure.to_density(spacing=spacing)

    else:
        d = Density.from_file(args.input)
        if args.input_spacing is not None:
            d = d.replace(spacing=args.input_spacing)

        if args.align_axis is not None:
            rmat = d.align_to_axis(
                axis=args.align_axis,
                flip=args.flip_axis,
                threshold=args.contour_level,
                eigenvector_index=args.align_eigenvector,
            )
            d = d.rigid_transform(rotation=rmat)

    _common.print_density("Input", d, logger)

    lowpass = 2 * args.spacing if args.lowpass is None else args.lowpass
    preparation = {
        "Centering": not args.no_centering,
        "Box Size": "automatic"
        if args.box_size is None
        else _common.format_quantity(args.box_size, "voxels"),
        "Lowpass": "disabled"
        if lowpass == 0
        else _common.format_quantity(lowpass, "Å")
        + (" (Nyquist default)" if args.lowpass is None else ""),
    }
    if args.align_axis is not None:
        preparation["Alignment"] = ("-" if args.flip_axis else "") + "XYZ"[
            args.align_axis
        ]
        preparation["Eigenvector"] = args.align_eigenvector
    preparation["Contour Level"] = args.contour_level

    for key in ("invert_contrast", "mirror", "scramble_phases"):
        if getattr(args, key):
            preparation[_common.sanitize_name(key)] = getattr(args, key)
    _common.print_block(name="Preparation", data=preparation, logger=logger)

    if not args.no_centering:
        d = d.centered(cutoff=args.contour_level)

    requested = args.box_size
    if args.box_size is None:
        inside = np.argwhere(np.abs(d.data) > args.contour_level)
        diameter = 2 * np.linalg.norm(inside - inside.mean(0), axis=1).max()
        args.box_size = int(np.ceil(2 * diameter * np.max(d.spacing) / args.spacing)) + 1

    # Matching snaps the convolution shape to a fast length itself.
    box = next_fast_len(args.box_size)
    if box != args.box_size:
        if requested is None:
            args.box_size = box
        else:
            logger.info(
                f"Template matching may run faster with --box-size {box} "
                f"than with the requested size of {args.box_size}."
            )

    new_shape = np.multiply(args.box_size, np.divide(args.spacing, d.spacing))
    d = d.resize_box(tuple(int(np.ceil(x)) for x in new_shape), center=True)

    if args.lowpass != 0:
        d = d.replace(data=apply_lowpass(d.data, lowpass, d.spacing))

    d = d.resample(
        args.spacing, method="spline", order=3, shape=(args.box_size,) * d.ndim
    )

    if args.invert_contrast:
        d = d.replace(data=d.data * -1)

    if args.mirror:
        # A plain flip reflects about (n - 1) / 2, off the rotation center for even n.
        mirrored = np.roll(np.flip(d.data, axis=-1), 1 - d.shape[-1] % 2, axis=-1)
        d = d.replace(data=mirrored)

    if args.scramble_phases:
        d = d.replace(
            data=np.asarray(
                scramble_phases(jnp.asarray(d.data, jnp.float32), jax.random.key(42))
            )
        )

    _common.print_density("Template", d, logger)
    d.replace(data=np.asarray(d.data, dtype=np.float32)).to_file(args.output)
    logger.info(f"\nWrote {args.output}.")


if __name__ == "__main__":
    main()
