"""
Tests for the ``Poses`` pytree.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import pytest

from tme.core.types import Poses


@pytest.mark.parametrize(
    "translated", [True, False], ids=["translated", "rotation-only"]
)
def test_poses_pytree_slice_map_and_vmap(translated):
    translation = jnp.zeros((4, 3)) if translated else None
    ps = Poses(rotation=jnp.tile(jnp.eye(3), (4, 1, 1)), translation=translation)

    assert len(jax.tree.leaves(ps)) == (2 if translated else 1)
    doubled = jax.tree.map(lambda x: x * 2, ps)
    assert jnp.allclose(doubled.rotation, 2 * jnp.eye(3))
    assert jax.tree.map(lambda x: x[:2], ps).rotation.shape == (2, 3, 3)
    assert jax.vmap(lambda p: jnp.trace(p.rotation))(ps).shape == (4,)


def test_batched_poses_allow_optional_translations():
    poses = Poses(rotation=jnp.tile(jnp.eye(3), (2, 1, 1)))
    assert poses.validate(allow_empty=False) is None
    with pytest.raises(ValueError):
        poses.validate(require_translation=True)


def test_single_pose_length_and_validation():
    pose = Poses(rotation=jnp.eye(3), translation=jnp.zeros(3))
    assert len(pose) == 1
    pose.validate(batched=False, require_translation=True)
    with pytest.raises(ValueError):
        pose.validate(batched=True)


@pytest.mark.parametrize("count", [0, 1, 4])
@pytest.mark.parametrize("translated", [False, True])
def test_batched_poses_length(count, translated):
    poses = Poses(
        rotation=jnp.zeros((count, 3, 3)),
        translation=jnp.zeros((count, 3)) if translated else None,
    )
    assert len(poses) == count


def test_batched_poses_reject_mismatched_counts():
    poses = Poses(
        rotation=jnp.tile(jnp.eye(3), (2, 1, 1)), translation=jnp.zeros((1, 3))
    )
    with pytest.raises(ValueError):
        poses.validate()


@pytest.mark.parametrize("shape", [(1, 3, 2), (1, 2, 3)])
def test_batched_poses_reject_nonsquare_rotations(shape: tuple[int, ...]):
    with pytest.raises(ValueError):
        Poses(rotation=jnp.zeros(shape)).validate()


@pytest.mark.parametrize("ndim", [1, 2, 4])
def test_batched_poses_reject_translation_rank_mismatch(ndim: int):
    poses = Poses(rotation=jnp.eye(3)[None], translation=jnp.zeros((1, ndim)))
    with pytest.raises(ValueError):
        poses.validate()
