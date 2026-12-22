"""
``pytme match``, exhaustive template matching over a target.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
import sys
import warnings
from collections import namedtuple
from fractions import Fraction
from functools import partial
from pathlib import Path
from time import time
from typing import TYPE_CHECKING

import numpy as np

from ..core.registry import CLI_SCORE_NAMES
from . import _common

if TYPE_CHECKING:
    from ..io import Frame

logger = logging.getLogger("tme.match")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    """Build the command parser without parsing arguments or preparing a run."""
    parser = argparse.ArgumentParser(
        description="Run template matching.",
        formatter_class=_common.HelpFormatter,
    )
    io_group = parser.add_argument_group("Input / Output")
    constrain_group = parser.add_argument_group(
        "Constrained Matching",
        "Guide the search with known particle poses or mesh surfaces.",
    )
    scoring_group = parser.add_argument_group("Scoring")
    angular_group = parser.add_argument_group(
        "Angular Sampling", "Set rotation spacing and symmetry."
    )
    computation_group = parser.add_argument_group("Computation")
    filter_group = parser.add_argument_group("Filters")
    ctf_group = parser.add_argument_group("Contrast Transfer Function")
    performance_group = parser.add_argument_group("Performance")

    io_group.add_argument(
        "-m",
        "--target",
        type=_common.existing_file,
        required=True,
        help="Target MRC or TIFF/PNG (requires pytme[images]); gzip supported.",
    )
    io_group.add_argument(
        "-M",
        "--target-mask",
        type=_common.existing_file,
        help="Target mask (MCC only), same formats as --target.",
    )
    io_group.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="HDF5 output; defaults to <target>.hdf5 in the working directory.",
    )
    constrain_group.add_argument(
        "--constraints",
        "--orientations",
        action=_common.RenamedAction,
        type=_common.existing_file,
        help="STAR file of seed poses or surface mesh in Å (OBJ, PLY, STL).",
    )
    _common._add_tilt_file_argument(filter_group)

    io_group.add_argument(
        "-i",
        "--template",
        type=_common.existing_file,
        required=True,
        help="Template density (same formats as --target) or model (PDB, mmCIF, GRO).",
    )
    io_group.add_argument(
        "-I",
        "--template-mask",
        type=_common.existing_file,
        help="Template mask, same formats as --target.",
    )
    io_group.add_argument(
        "--invert-target-contrast",
        action="store_true",
        help="Flip the sign of target values before matching.",
    )
    io_group.add_argument(
        "--spacing",
        "--sampling-rate",
        type=_common.check_bounded_dtype(float, 1e-6),
        default=None,
        action=_common.RenamedAction,
        help="Override target spacing (Å per voxel).",
    )
    constrain_group.add_argument(
        "--coordinate-scale",
        type=_common.check_positive,
        default=1.0,
        help="Seed coordinate multiplier. pytme STAR files are rescaled automatically.",
    )
    constrain_group.add_argument(
        "--orientations-scaling", type=float, help=argparse.SUPPRESS
    )
    constrain_group.add_argument(
        "--constraints-cone",
        "--orientations-cone",
        action=_common.RenamedAction,
        type=_common.check_bounded_dtype(float, 0, 90),
        default=None,
        help="Angular tolerance around each seed in degrees; unrestricted by default.",
    )
    constrain_group.add_argument(
        "--search-radius",
        type=str,
        default=None,
        help="Search radius in Å, as one value or x,y,z in the seed's frame "
        "(z along its normal). For meshes, sets the distance from the surface. "
        "Required with --constraints.",
    )
    constrain_group.add_argument(
        "--orientations-uncertainty", type=str, default=None, help=argparse.SUPPRESS
    )
    constrain_group.add_argument(
        "--mesh-mode",
        "--orientations-mode",
        action=_common.RenamedAction,
        type=str,
        choices=["outward", "inward", "natural", "outside_only", "inside_only"],
        metavar="MODE",
        default="outward",
        help="Use 'outward' or 'inward' mesh normals. 'natural' points away from "
        "the surface on both sides. 'outside_only' and 'inside_only' also restrict "
        "the search to that side. Mesh inputs only.",
    )
    constrain_group.add_argument(
        "--trust-vertex-normals",
        action="store_true",
        help="Use mesh vertex normals to determine inside and outside.",
    )
    constrain_group.add_argument(
        "--normal-offset",
        type=float,
        default=None,
        help="Shift seeds along their normals in Å; negative values reverse direction.",
    )
    constrain_group.add_argument(
        "--orientations-offset", type=float, default=None, help=argparse.SUPPRESS
    )

    scoring_group.add_argument(
        "-s",
        "--score",
        type=_common.check_score,
        default="FLCSphericalMask",
        choices=list(CLI_SCORE_NAMES),
        help="Score to compute.",
    )
    scoring_group.add_argument(
        "--background-correction",
        choices=["phase-scrambling"],
        help="Subtract scores from a phase-randomized template to reduce background "
        "variation between regions of different density (as in STOPGAP).",
    )

    angular_exclusive = angular_group.add_mutually_exclusive_group(required=True)
    angular_exclusive.add_argument(
        "-a",
        "--angular-sampling",
        type=_common.check_positive,
        help="Maximum angle to the nearest tested orientation, in degrees.",
    )
    angular_exclusive.add_argument(
        "--particle-diameter",
        type=_common.check_positive,
        help="Particle diameter in Å. Determines angular sampling from diameter "
        "and resolution, as in RELION.",
    )
    angular_group.add_argument(
        "--symmetry",
        type=_common.check_symmetry,
        default="C1",
        help="Template point group: C<n> or D<n> about z, or T, O, I.",
    )

    _common.add_device_arguments(computation_group)
    computation_group.add_argument(
        "--search-mask",
        "--scheduling-mask",
        dest="search_mask",
        type=_common.existing_file,
        action=_common.RenamedAction,
        help="Schedule matching in boxes around the mask. All voxels in scheduled "
        "boxes may be scored.",
    )
    computation_group.add_argument(
        "--search-mode",
        choices=("local", "full"),
        default=None,
        help="local scores boxes selected by --search-mask or --constraints. "
        "full scores the whole target to estimate score statistics. Defaults to "
        "full when --constraints is set without --search-mask, and to local otherwise.",
    )

    _common._add_filter_arguments(filter_group)
    _common._add_ctf_arguments(ctf_group)

    performance_group.add_argument(
        "--pad-edges",
        action="store_true",
        help="Mirror target edges to prevent wraparound. "
        "Always on for split targets, --search-mask and --constraints.",
    )
    performance_group.add_argument(
        "--rotation-batch",
        type=_common.check_bounded_dtype(int, 1),
        # Past 16 the gain is flat while compile time keeps growing.
        default=16,
        help="Maximum rotations per batch, reduced to fit memory.",
    )
    performance_group.add_argument(
        "--fourier-crop",
        action="store_true",
        help="Downsample target and template to the --lowpass limit.",
    )
    performance_group.add_argument(
        "--interpolation-order",
        type=int,
        choices=[0, 1, 3],
        default=3,
        help="Spline order for rotations. Higher orders are more accurate and expensive.",
    )

    return parser


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
):
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)
    args.version = _common.version()

    if args.search_mode is None:
        use_full_search = args.constraints is not None and args.search_mask is None
        args.search_mode = "full" if use_full_search else "local"

    if args.output is None:
        args.output = f"{_common.file_stem(args.target)}.hdf5"
    if not args.output.lower().endswith((".h5", ".hdf5")):
        parser.error(f"--output must end in .h5 or .hdf5, got {args.output}.")

    inputs = (
        args.target,
        args.template,
        args.target_mask,
        args.template_mask,
        args.search_mask,
        args.constraints,
    )
    output = Path(args.output).resolve()
    if any(x is not None and Path(x).resolve() == output for x in inputs):
        parser.error(f"--output {args.output} would overwrite an input.")
    _common.ensure_directory(args.output)

    if args.orientations_scaling is not None:
        parser.error(
            "--orientations-scaling was RENAMED in version 1.0 to --coordinate-scale, "
            "which multiplies the seed coordinates."
        )
    _common.voxel_alias(parser, args, "--orientations-uncertainty", "--search-radius")
    _common.voxel_alias(parser, args, "--orientations-offset", "--normal-offset")
    lengths = (args.search_radius, args.orientations_uncertainty)
    if args.constraints is not None and lengths == (None, None):
        parser.error("--constraints needs --search-radius.")
    if args.fourier_crop and args.lowpass is None:
        parser.error("--fourier-crop needs --lowpass.")

    for flag in ("--search-radius", "--orientations-uncertainty"):
        dest = flag.lstrip("-").replace("-", "_")
        if getattr(args, dest) is None:
            continue
        try:
            radius = tuple(float(x) for x in getattr(args, dest).split(","))
        except ValueError:
            radius = ()
        valid = len(radius) in (1, 3) and np.all(np.isfinite(radius))
        if not valid or min(radius) <= 0:
            parser.error(f"{flag} takes one positive value or one per axis.")
        setattr(args, dest, radius * 3 if len(radius) == 1 else radius)

    return args


def parse_rotation_logic(
    args: argparse.Namespace, ndim: int, spacing: tuple[float, ...]
) -> np.ndarray:
    from ..rotations import reduce_rotations_by_symmetry, sample_rotations

    if args.particle_diameter is not None:
        resolution = 360 * np.maximum(
            np.max(2 * np.asarray(spacing)),
            args.lowpass if args.lowpass is not None else 0,
        )
        args.angular_sampling = resolution / (3.14159265358979 * args.particle_diameter)

    if args.angular_sampling >= 180:
        args.angular_sampling_realised = 180.0
        return np.eye(ndim, dtype=np.float32).reshape(1, ndim, ndim)

    rotations, args.angular_sampling_realised = sample_rotations(
        args.angular_sampling, ndim
    )
    if ndim == 3 and args.symmetry != "C1":
        rotations = reduce_rotations_by_symmetry(rotations, symmetry=args.symmetry)
    return np.asarray(rotations, np.float32)


def _crop_ratio(args: argparse.Namespace, spacing: float) -> Fraction:
    """Ratio ``--fourier-crop`` coarsens the grid by."""
    from ..filters import BandPassReconstructed

    if not args.fourier_crop:
        return Fraction(1)

    # The coarse Nyquist may drop to where the lowpass is zero.
    bandpass = BandPassReconstructed(lowpass=args.lowpass, spacing=spacing)
    cutoff = spacing / bandpass.lowpass + bandpass.edge_width / 2
    ratio = _common.crop_ratio(0.5 / cutoff)
    if ratio == 1:
        warnings.warn(
            "--fourier-crop is ignored, --lowpass leaves too little of the grid empty."
        )
    return ratio


def _constraint_seeds(
    args: argparse.Namespace,
    frame: "Frame",
    crop: float = 1.0,
):
    """
    Seed positions and rotations for constrained matching.

    Seeds, radius and offset are on the given target and divided by ``crop``.
    The frame describes the target before Fourier cropping.

    Returns
    -------
    tuple
        ``(positions, rotations, radius, unique_positions)``. Positions are voxel
        indices inside the target. For a mesh ``radius`` is None and
        ``unique_positions`` is True. For a STAR file, ``radius`` is the search
        radius in voxels and ``unique_positions`` is False.

    Raises
    ------
    SystemExit
        With status 1 if there are no seeds or none lies inside the target.
    """
    from ..io import PoseTable
    from ..rotations import align_vectors
    from ..utils import normal_field

    reference = (0, 0, 1)
    offset = args.orientations_offset
    radius = tuple(float(x) / crop for x in args.orientations_uncertainty)
    unique_positions = False

    scaling = args.coordinate_scale
    if Path(args.constraints).suffix.lower() not in (".obj", ".ply", ".stl"):
        pose_table = PoseTable.from_file(args.constraints)
        if not len(pose_table):
            logger.error(f"{args.constraints} contains no poses.")
            sys.exit(1)

        poses = _common.pose_table_on(
            pose_table, frame, args.constraints, logger, scaling
        ).poses

        translations, rotations = poses.translation, poses.rotation
        if offset is not None:
            # rotations.T @ reference, as in the mesh branch below.
            normals = np.einsum("nji,j->ni", rotations, np.array(reference))
            translations = np.add(translations, normals * offset)
        translations = np.divide(translations, crop)

    else:
        spacing = frame.spacing
        if len(set(spacing)) > 1:
            logger.error(
                "Meshes are only supported on targets with the same spacing "
                f"along every axis, got {_common._format_spacing(spacing)}."
            )
            sys.exit(1)

        # Mesh vertices are in Å.
        translations, normals = normal_field.compute_normal_field(
            mesh=args.constraints,
            spacing=float(np.max(spacing)) * crop / scaling,
            height=int(np.ceil(radius[-1])),
            mode=args.mesh_mode,
            trust_vertex_normals=args.trust_vertex_normals,
            normal_offset=None if offset is None else offset / crop,
        )
        radius, unique_positions = None, True

        rotations = align_vectors(reference, normals)

    translations = np.rint(translations)
    bound = np.divide(frame.shape, crop)
    valid = np.all((translations >= 0) & (translations < bound), axis=1)
    positions = translations[valid].astype(np.int32)
    rotations = rotations[valid].astype(np.float32)
    if positions.shape[0] == 0:
        logger.error(
            f"No seed of {args.constraints} lies inside the target. Check "
            "--coordinate-scale."
        )
        sys.exit(1)
    return positions, rotations, radius, unique_positions


def _search_mask(
    args: argparse.Namespace,
    positions: np.ndarray,
    rotations: np.ndarray,
    radius: tuple[float, ...] | None,
    target_shape: tuple[int, ...],
):
    """Binary mask of where a match may occur, and its spacing or None."""
    from ..core.geometry import anchor
    from ..core.reducer.aggregation import _offset_stamps, _stamp_extend
    from ..runtime.reader import box_origin
    from ..utils.tile import clip_box

    if args.search_mask is not None:
        mask = _common.read_mapped(args.search_mask)
        return np.asarray(mask.data) > 0, mask.spacing

    ndim = positions.shape[-1]
    stamps = _offset_stamps(radius, ndim, rotations, _stamp_extend(radius))
    stamps = np.broadcast_to(stamps, (len(positions),) + stamps.shape[-ndim:])
    stamp_shape = stamps.shape[1:]

    mask = np.zeros(target_shape, dtype=bool)
    origins = box_origin(positions, anchor(stamp_shape))
    for i in range(len(positions)):
        target_region, stamp_region, _ = clip_box(origins[i], stamp_shape, target_shape)
        mask[target_region] |= stamps[i][stamp_region]
    return mask, None


def main():
    begin = time()
    _common.setup_logging()
    args = parse_args()

    devices, cache_dir = _common.start_devices(args, logger)

    import jax
    import jax.numpy as jnp

    # args is written into the output, so store the device spec as a string.
    args.devices = str(args.devices)

    from ..core.background import scramble_phases
    from ..core.reducer import constrained, max_over_rotations
    from ..core.registry import SCORES
    from ..core.types import Poses
    from ..io import Frame
    from ..io.serialize import HDF5Sink
    from ..runtime.match import run
    from ..runtime.plan import plan_target

    target, template = _common.load_target_template(
        args.target, args.template, args.spacing
    )

    if np.allclose(target.spacing, 1):
        warnings.warn(
            "The target's spacing is 1.0, possibly missing from its header. "
            "Set it with --spacing."
        )

    template_mask = _common.load_mask(template, args.template_mask)
    target_mask = _common.load_mask(target, args.target_mask, mapped=True)
    source_shape, source_spacing = target.data.shape, target.spacing
    source_frame = Frame(source_shape, source_spacing, target.origin)

    ratio = _crop_ratio(args, source_spacing[0])
    factor = float(ratio)
    template, template_mask = _common.fourier_crop_template(
        template, template_mask, ratio
    )
    target, target_mask = _common.fourier_crop(target, target_mask, ratio)

    template_state, target_state = _common.mask_states(
        args.score, template_mask is not None, target_mask is not None
    )
    _common.print_density("Target", target, logger, mask=target_state)
    _common.print_density("Template", template, logger, mask=template_state)

    rotations = parse_rotation_logic(args, template.data.ndim, target.spacing)

    # Devices are assumed to be alike.
    budget, available = _common.memory_budget(devices, args.memory_scaling)

    reducer, positions, seed_rotations = max_over_rotations, None, None
    radius, unique_positions = None, False
    if args.constraints is not None:
        # The source spacing, as _constraint_seeds divides by the crop itself.
        spacing = float(np.mean(source_spacing))
        if args.search_radius is not None:
            radius = _common.to_voxels(args.search_radius, spacing)
            args.orientations_uncertainty = tuple(float(x) for x in radius)
        if args.normal_offset is not None:
            args.orientations_offset = float(
                _common.to_voxels(args.normal_offset, spacing)
            )

        positions, seed_rotations, radius, unique_positions = _constraint_seeds(
            args, source_frame, factor
        )
        seeds = Poses(
            rotation=seed_rotations,
            translation=positions,
        )
        reducer = partial(
            constrained,
            seeds=seeds,
            radius=radius,
            cone_angle=args.constraints_cone,
            reference=(0, 0, 1),
            unique_positions=unique_positions,
        )

    tilt_series = _common.load_tilt_series(args.tilt_file)
    template_filter, target_filter = _common.setup_filter(
        args, tilt_series, template.data.shape, template.spacing, target.data
    )
    schedule_kwargs = {}
    restricted = args.search_mask is not None or positions is not None
    if restricted:
        args.pad_edges = True

    if restricted and args.search_mode == "local":
        mask, mask_spacing = _search_mask(
            args, positions, seed_rotations, radius, target.data.shape
        )
        if not mask.any():
            logger.error("--search-mask selects no voxel of the target.")
            sys.exit(1)

        schedule_kwargs = {"mask": mask}

        if mask.shape == source_shape:
            # A mask of the given target, whatever its header says.
            mask_spacing = source_spacing

        if mask_spacing is not None and mask.shape != target.data.shape:
            schedule_kwargs["mask_scale"] = tuple(
                float(x) for x in np.divide(mask_spacing, target.spacing)
            )

    try:
        plan = plan_target(
            target.data.shape,
            template.data.shape,
            budget=budget,
            ms=SCORES[args.score],
            reducer=reducer,
            max_workers=len(devices),
            rotation_batch=args.rotation_batch,
            background=args.background_correction is not None,
            interp_order=args.interpolation_order,
            pad_target=args.pad_edges,
            **schedule_kwargs,
        )
    except ValueError as error:
        logger.error(f"{error}\nRetry with a higher --memory-scaling.")
        sys.exit(1)
    devices = _common.fit_devices(devices, plan.max_workers, logger)

    background = None
    if args.background_correction == "phase-scrambling":
        background = scramble_phases(
            jnp.asarray(template.data, jnp.float32), jax.random.key(42)
        )

    options = {
        "Angular Step": f"{args.angular_sampling:.2f}° "
        f"({args.angular_sampling_realised:.2f}° used, {rotations.shape[0]} rotations)",
        "Symmetry": args.symmetry,
        "Pad Target Edges": plan.pad_target,
        "Interpolation Order": args.interpolation_order,
        "Score": args.score,
    }
    if args.invert_target_contrast:
        options["Invert Target Contrast"] = True
    if factor > 1:
        options["Fourier Crop"] = f"{factor:.3f}"
    if args.background_correction is not None:
        options["Background Correction"] = args.background_correction
    if args.search_mask is not None or args.constraints is not None:
        options["Search Mode"] = args.search_mode

    _common.print_block(
        name="Template Matching",
        data=options,
        logger=logger,
    )
    _common.print_block(
        name="Computation",
        data=_common.computation_block(
            devices,
            budget,
            available,
            cache_dir,
            **{
                "Target Chunks": len(plan.chunks),
                "Rotation Batch": plan.rotation_batch,
            },
        ),
        logger=logger,
    )

    _common.print_filters(args, tilt_series, logger)

    reducer_block = {"Reducer": getattr(reducer, "func", reducer).__name__}
    if positions is not None:
        if radius is not None:
            search_extent = np.multiply(radius, target.spacing)
        elif args.search_radius is not None:
            search_extent = args.search_radius[-1]
        else:
            search_extent = args.orientations_uncertainty[-1] * spacing

        reducer_block["Seeds"] = positions.shape[0]
        reducer_block["Search Extent"] = _common.format_quantity(search_extent, "Å")
        if args.orientations_offset:
            offset = (
                args.normal_offset
                if args.normal_offset is not None
                else args.orientations_offset * spacing
            )
            reducer_block["Normal Offset"] = _common.format_quantity(offset, "Å")
        reducer_block["Cone Angle"] = (
            _common.format_quantity(args.constraints_cone, "°")
            if args.constraints_cone is not None
            else "unrestricted"
        )
        reducer_block["Unique Positions"] = unique_positions
    _common.print_block(
        name="Reducer",
        data=reducer_block,
        logger=logger,
    )
    logger.info("\n" + "-" * 80)

    start = time()
    logger.info("Running Template Matching. This might take a while ...")
    compression = "lzf" if positions is not None else None
    with HDF5Sink(args.output, compression=compression) as sink:
        result = run(
            target.data,
            np.asarray(template.data, np.float32),
            None if template_mask is None else np.asarray(template_mask, np.float32),
            rotations,
            plan,
            devices=devices,
            ms=SCORES[args.score],
            reducer=reducer,
            interp_order=args.interpolation_order,
            template_filter=template_filter,
            target_filter=target_filter,
            target_mask=target_mask,
            background=background,
            invert_target=args.invert_target_contrast,
            out=sink.allocate,
        )

        if not isinstance(result, tuple) or not hasattr(result, "_fields"):
            raise TypeError("A match reducer must return a named tuple.")

        metadata = _common.MatchMetadata(
            target_origin=np.asarray(target.origin),
            spacing=np.asarray(target.spacing),
            target_path=args.target,
            template_path=args.template,
            template_mask_path=args.template_mask,
            source_shape=source_shape,
            source_spacing=source_spacing,
            crop_ratio=(ratio.numerator, ratio.denominator),
            arguments=args,
        )
        output_type = namedtuple("Result", (*result._fields, "metadata"))
        sink.commit(output_type(*result, metadata))

    runtime = time() - start
    logger.info("\n" + "-" * 80)
    total = time() - begin
    logger.info(f"\nMatching took {runtime:.1f} s, {total:.1f} s in total.")


if __name__ == "__main__":
    main()
