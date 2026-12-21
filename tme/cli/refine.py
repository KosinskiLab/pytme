"""
``pytme refine`` poses by gradient ascent on the score.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import logging
import sys
import warnings
from time import time
from typing import Any

import numpy as np

from ..core.registry import CLI_SCORE_NAMES
from . import _common

logger = logging.getLogger("tme.refine")

__all__ = ["get_parser", "main"]


def get_parser() -> argparse.ArgumentParser:
    """Build the command parser without parsing arguments or preparing a run."""
    parser = argparse.ArgumentParser(
        description="Refine poses locally by gradient ascent on the score.",
        formatter_class=_common.HelpFormatter,
    )
    io_group = parser.add_argument_group("Input / Output")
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
        "--poses",
        "--orientations",
        action=_common.RenamedAction,
        type=_common.existing_file,
        help="STAR file with poses to refine. Omit to refine an unrotated "
        "pose at the template's position.",
    )
    io_group.add_argument(
        "--coordinate-scale",
        type=_common.check_positive,
        default=1.0,
        help="Scale input voxel coordinates (2 for picks at twice the target voxel "
        "size). pytme STAR files are rescaled automatically.",
    )
    io_group.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output STAR file, <input>_refined.star by default.",
    )
    io_group.add_argument(
        "--invert-target-contrast",
        action="store_true",
        help="Flip the sign of target values before matching.",
    )
    io_group.add_argument(
        "--spacing",
        type=_common.check_bounded_dtype(float, 1e-6),
        default=None,
        help="Override target spacing (Å per voxel).",
    )

    refine_group = parser.add_argument_group("Refinement")
    refine_group.add_argument(
        "--search-radius",
        type=_common.check_bounded_dtype(float, 0),
        required=True,
        help="Maximum shift per axis in Å. Poses reaching this limit remain "
        "unrefined. Larger radii increase memory use and runtime.",
    )
    refine_group.add_argument(
        "--steps",
        type=_common.check_bounded_dtype(int, 1),
        default=150,
        help="Gradient steps per particle.",
    )
    refine_group.add_argument(
        "--lr",
        type=_common.check_bounded_dtype(float, 1e-6),
        default=2.0,
        help="Initial optimizer step size in Å, scaled by the template extent.",
    )
    refine_group.add_argument(
        "--tolerance",
        type=_common.check_bounded_dtype(float, 0),
        default=0.1,
        help="Stop when a refinement step moves less than this many Å. Keep well "
        "below --lr.",
    )
    refine_group.add_argument(
        "-s",
        "--score",
        type=_common.check_score,
        default="FLCSphericalMask",
        choices=list(CLI_SCORE_NAMES),
        help="Score to compute.",
    )
    refine_group.add_argument(
        "--interpolation-order",
        type=int,
        choices=[1, 3],
        default=1,
        help="Spline order for rotations. Higher orders are more accurate and expensive.",
    )
    computation_group = parser.add_argument_group("Computation")
    _common.add_device_arguments(computation_group)
    computation_group.add_argument(
        "--pose-batch",
        type=_common.check_bounded_dtype(int, 1),
        default=None,
        help="Maximum particles per batch. Estimated from available memory by default.",
    )

    _common.add_filter_arguments(parser)
    return parser


def parse_args(
    argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    parser = get_parser() if parser is None else parser
    args = parser.parse_args(argv)

    if args.output is None:
        stem = args.poses if args.poses is not None else args.template
        args.output = f"{_common.file_stem(stem)}_refined.star"
    if not args.output.lower().endswith(".star"):
        args.output = f"{args.output}.star"

    _common.ensure_directory(args.output)
    return args


def _docking_pose(target: Any, template: Any) -> np.ndarray:
    """Template box corner in target voxels, the start without ``--poses``."""
    return np.divide(np.subtract(template.origin, target.origin), target.spacing)


def _geodesic_degrees(rotations: np.ndarray) -> np.ndarray:
    """Angle of each rotation about its own axis, in degrees."""
    trace = np.trace(rotations, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def _summarize(shifts: np.ndarray, angles: np.ndarray, n_total: int) -> dict:
    """Summary block over the particles with finite ``shifts``."""
    refined = int(np.sum(np.isfinite(shifts)))
    block = {"Input Particles": n_total, "Refined": refined}
    if refined:
        block["Median Displacement"] = (
            f"{np.nanmedian(shifts):.3f} voxel, {np.nanmedian(angles):.3f} deg"
        )
        block["Max Displacement"] = (
            f"{np.nanmax(shifts):.3f} voxel, {np.nanmax(angles):.3f} deg"
        )
    return block


def main():
    begin = time()
    _common.setup_logging()
    args = parse_args()

    devices, cache_dir = _common.start_devices(args, logger)

    from ..core.evaluate import evaluator
    from ..core.geometry import anchor
    from ..core.registry import SCORES
    from ..io import Frame, PoseTable
    from ..runtime.plan import plan_poses
    from ..runtime.refine import run as refine_run

    target_density, template_density = _common.load_target_template(
        args.target, args.template, args.spacing
    )

    # The kernel refines in any dimension, but a star file states 3D.
    if target_density.ndim != 3:
        logger.error(f"pytme refine is 3D, and --target is {target_density.ndim}D.")
        sys.exit(1)

    template = template_density.data

    if template_density.ndim != 3:
        logger.error(f"pytme refine is 3D, and --template is {template.ndim}D.")
        sys.exit(1)

    template_mask = _common.load_mask(template_density, args.template_mask)
    target_mask = _common.load_mask(target_density, args.target_mask, mapped=True)

    template_state, target_state = _common.mask_states(
        args.score, template_mask is not None, target_mask is not None
    )
    _common.print_density("Target", target_density, logger, mask=target_state)
    _common.print_density("Template", template_density, logger, mask=template_state)
    if any(t > n for t, n in zip(template_density.shape, target_density.shape)):
        logger.warning(
            "The template box is larger than the target, so scores partly read padding."
        )

    # _docking_pose returns the box corner, the pose table holds its center.
    corner_offset = np.asarray(anchor(template_density.shape))
    if args.poses is not None:
        placement = args.poses
        pose_table = PoseTable.from_file(args.poses)
    else:
        placement = "docked from the template and target origins"
        corner = _docking_pose(target_density, template_density)
        centers = np.add(corner, corner_offset).reshape(1, -1)
        pose_table = PoseTable.from_arrays(centers, np.zeros((1, 3)))

    frame = Frame(target_density.shape, target_density.spacing, target_density.origin)
    scale = 1.0 if args.poses is None else args.coordinate_scale
    voxel_table = _common.pose_table_on(pose_table, frame, placement, logger, scale)
    poses = voxel_table.poses
    centers, rotations = poses.translation, poses.rotation

    interp_order = args.interpolation_order

    # The kernel counts in voxels.
    spacing = float(np.mean(np.asarray(target_density.spacing)))
    radius_voxels = max(1, int(round(float(args.search_radius) / spacing)))
    lr_voxels = float(args.lr) / spacing
    tol_voxels = float(args.tolerance) / spacing

    _, patch_shape = evaluator(SCORES[args.score]).patch_shape(
        template_density.shape, radius_voxels
    )

    tilt_series = _common.load_tilt_series(args.tilt_file)
    template_filter, target_filter = _common.setup_filter(
        args,
        tilt_series,
        template_density.shape,
        template_density.spacing,
        target_density.data,
    )

    # A per-tilt CTF is the only filter that depends on particle position.
    particle_args = None
    if _common.has_per_tilt_ctf(args, tilt_series):
        center = np.asarray(anchor(target_density.shape), np.float64)
        particle_args = {"centered_position": np.asarray(centers, np.float64) - center}

    n_total = len(pose_table)
    budget, available = _common.memory_budget(devices, args.memory_scaling)

    plan = plan_poses(
        n_total,
        template_density.shape,
        budget,
        ms=SCORES[args.score],
        search_radius=radius_voxels,
        interp_order=interp_order,
        particle_filter=particle_args is not None,
        max_workers=len(devices),
        pose_batch=args.pose_batch,
    )
    devices = _common.fit_devices(devices, plan.max_workers, logger)
    largest = plan.largest

    mask_array = None
    if template_mask is not None:
        mask_array = np.asarray(template_mask, dtype=np.float32)

    options = {
        "Starting Poses": placement,
        "Particles": n_total,
        "Score": args.score,
        "Search Radius": f"{args.search_radius:g} Å ({radius_voxels} voxels)",
        "Steps": args.steps,
        "Step Size": f"{args.lr} Å, {lr_voxels:.4g} voxel",
        "Tolerance": f"{args.tolerance} Å, {tol_voxels:.4g} voxel",
        "Invert Target Contrast": args.invert_target_contrast,
        "Interpolation Order": interp_order,
    }
    _common.print_block(name="Refinement", data=options, logger=logger)
    _common.print_block(
        name="Computation",
        data=_common.computation_block(
            devices,
            budget,
            available,
            cache_dir,
            **{
                "Batch Size": f"{largest} particles"
                + ("" if args.pose_batch else " [derived, override with --pose-batch]"),
                "Patch Shape": _common.format_quantity(patch_shape, "voxels"),
            },
        ),
        logger=logger,
    )

    _common.print_filters(args, tilt_series, logger)

    logger.info("\n" + "-" * 80)
    logger.info(f"Refining {len(pose_table)} particles. This might take a while ...")
    start = time()

    result = refine_run(
        target_density.data,
        np.asarray(template, np.float32),
        mask_array,
        poses,
        plan,
        ms=SCORES[args.score],
        search_radius=radius_voxels,
        devices=devices,
        interp_order=interp_order,
        steps=int(args.steps),
        lr=lr_voxels,
        tol=tol_voxels,
        template_filter=template_filter,
        target_filter=target_filter,
        target_mask=target_mask,
        invert_target=args.invert_target_contrast,
        particle_args=particle_args,
    )
    new_positions = np.asarray(result.poses.translation, dtype=np.float64)
    new_rotations = np.asarray(result.poses.rotation, dtype=np.float64)
    shifts = np.where(
        result.success, np.linalg.norm(new_positions - centers, axis=1), np.nan
    )
    angles = np.where(
        result.success,
        _geodesic_degrees(np.einsum("nij,nkj->nik", new_rotations, rotations)),
        np.nan,
    )

    output = voxel_table.replace(
        poses=result.poses,
        columns={
            # Refined coordinates already holds shifts.
            **{
                k: v
                for k, v in pose_table.columns.items()
                if not k.startswith("_rlnOrigin")
            },
            "_pytmeScore": np.asarray(result.score, dtype=np.float32),
        },
        frame=frame,
    )
    if pose_table.space == "centered_angstroms":
        output = output.to_centered_angstroms()
    output.to_file(args.output)
    rate = n_total / max(time() - start, 1e-9)
    logger.info(f"  {n_total} particles, {rate:.1f} particles/s")

    n_padded = int(np.sum(result.padded))
    if n_padded:
        warnings.warn(
            f"{n_padded} particles are close enough to the target edge that their "
            "scores partly read padding."
        )

    unrefined = int(np.sum(~np.isfinite(shifts)))
    if unrefined:
        warnings.warn(
            f"{unrefined} particles moved beyond the search radius, lie outside the "
            "target or gave a non-finite score. They keep their input pose with a "
            "NaN score."
        )

    _common.print_block(
        name="Summary",
        data=_summarize(shifts, angles, n_total),
        logger=logger,
    )
    logger.info(f"\nWrote {n_total} particles to {args.output}.")
    logger.info("\n" + "-" * 80)
    runtime, total = time() - start, time() - begin
    logger.info(f"\nRefinement took {runtime:.1f} s, {total:.1f} s in total.")


if __name__ == "__main__":
    main()
