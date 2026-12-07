"""
Generate spatial score outputs on a fixed toy.

Run as ``generate.main(out_dir)`` under ``JAX_PLATFORMS=cpu PYTME_NO_COMPILE=1``.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tme._testing.fixtures import blob_template, named_score, random_rotations
from tme.core.evaluate import spatial
from tme.core.evaluate.frame import anchor_offset
from tme.core.geometry import Geometry
from tme.core.match import match_single
from tme.core.reducer import max_over_rotations
from tme.core.types import Poses, Specimen
from tme.runtime.reader import box_origin, read_boxes
from tme.runtime.refine import _refine_chunk

NAMES = ("CC", "FLCSphericalMask", "FLC", "MCC")
TARGET_SHAPE = (24, 20, 18)
BOX = 8
POSITIONS = np.array([[10.0, 9.0, 8.0], [12.3, 10.0, 9.4], [13.0, 11.6, 10.0]])


def _ball(shape, center, radius, falloff):
    grid = np.indices(shape).astype(np.float64)
    dist = np.sqrt(sum((g - c) ** 2 for g, c in zip(grid, center)))
    return np.clip((radius - dist) / falloff, 0.0, 1.0).astype(np.float32)


def toy() -> dict:
    rng = np.random.default_rng(2026)

    field = blob_template(24, n_blobs=120, sigma=2.0, seed=5)[
        : TARGET_SHAPE[0], : TARGET_SHAPE[1], : TARGET_SHAPE[2]
    ]
    target = field + rng.normal(scale=0.1 * field.std(), size=field.shape)

    template = blob_template(BOX, seed=3)
    center = np.full(3, BOX // 2, dtype=np.float64)
    center[0] += 1.0
    mask = _ball(template.shape, center, 3.5, 2.0)

    target_center = [(n - 1) / 2 for n in TARGET_SHAPE]
    target_mask = _ball(TARGET_SHAPE, target_center, 0.375 * 24, 1e-6)

    geom = Geometry.build(target.shape, template.shape)
    margins, patch_shape = spatial.patch_shape(template.shape, 2)

    def uniform(shape):
        return rng.uniform(0.1, 0.9, size=shape).astype(np.float32)

    return dict(
        target=target.astype(np.float32),
        template=template,
        mask=mask,
        target_mask=target_mask,
        rotations=random_rotations(3, 3, seed=1),
        template_filter=uniform((BOX, BOX, BOX // 2 + 1)),
        target_filter=uniform(geom.rfft_shape),
        patch_filter=uniform(patch_shape[:-1] + (patch_shape[-1] // 2 + 1,)),
        geom=geom,
        margins=margins,
        patch_shape=patch_shape,
    )


def _refine_inputs(t: dict) -> dict:
    geom, margins = t["geom"], t["margins"]
    offset = anchor_offset(geom)
    origins = box_origin(POSITIONS, offset) - np.asarray(margins)
    patches, _ = read_boxes(t["target"], origins, t["patch_shape"])
    masks, _ = read_boxes(t["target_mask"], origins, t["patch_shape"])
    local = POSITIONS - origins + np.array([[0.4, -0.3, 0.2]])
    return dict(
        patches=jnp.asarray(patches),
        mask_patches=jnp.asarray(masks),
        poses=Poses(
            rotation=jnp.asarray(t["rotations"]),
            translation=jnp.asarray(local, jnp.float32),
        ),
        spec=Specimen(
            data=jnp.asarray(t["template"]),
            mask=jnp.asarray(t["mask"]),
            filter=jnp.asarray(t["template_filter"]),
        ),
        offset=offset,
    )


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t = toy()
    geom = t["geom"]
    r = _refine_inputs(t)
    arrays = {}

    match_args = (
        jnp.asarray(t["target"]),
        jnp.asarray(t["template"]),
        jnp.asarray(t["mask"]),
        jnp.asarray(t["rotations"]),
        jnp.asarray(t["template_filter"]),
    )
    match_kwargs = dict(
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=1,
        rotation_batch=1,
        target_mask=jnp.asarray(t["target_mask"]),
        target_filter=jnp.asarray(t["target_filter"]),
    )
    refine_args = (r["patches"], r["spec"], r["poses"])
    refine_kwargs = dict(
        mask_patches=r["mask_patches"], target_filter=jnp.asarray(t["patch_filter"])
    )

    for name in NAMES:
        ms = named_score(name)

        state = match_single(*match_args, ms=ms, **match_kwargs)
        arrays[f"match_{name}_score"] = np.asarray(state.score)
        arrays[f"match_{name}_index"] = np.asarray(state.index)

        per_rotation = [
            np.asarray(
                match_single(
                    *match_args[:3],
                    rotation[None],
                    match_args[4],
                    ms=ms,
                    **match_kwargs,
                ).score
            )
            for rotation in match_args[3]
        ]
        arrays[f"match_{name}_rotation_scores"] = np.stack(per_rotation)

        poses, score, keep = _refine_chunk(
            *refine_args,
            ms,
            r["offset"],
            1,
            2,
            steps=5,
            lr=0.05,
            tol=0.0,
            **refine_kwargs,
        )
        arrays[f"refine_{name}_translation"] = np.asarray(poses.translation)
        arrays[f"refine_{name}_rotation"] = np.asarray(poses.rotation)
        arrays[f"refine_{name}_score"] = np.asarray(score)
        arrays[f"refine_{name}_keep"] = np.asarray(keep)

    np.savez(out / "outputs.npz", **arrays)
