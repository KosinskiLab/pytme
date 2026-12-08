"""
Tests for the normal vector field a mesh imposes on a voxel grid.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import builtins
import sys

import numpy as np
import pytest
from conftest import CENTER, SEMI, analytic_normal, implicit

o3d = pytest.importorskip("open3d", reason="open3d is an optional extra")
pytest.importorskip("skimage", reason="scikit-image is an optional extra")

from tme.utils.normal_field import (  # noqa: E402
    _compute_distance_volume,
    _erode_mesh_boundary,
    _filter_boundary_artifacts,
    _get_query_indices_band,
    compute_normal_field,
)


def field(mesh, **kwargs):
    kwargs.setdefault("spacing", 1.0)
    kwargs.setdefault("height", 2)
    kwargs.setdefault("normal_cutoff", None)
    return compute_normal_field(mesh, **kwargs)


def outward_agreement(indices, normals):
    return np.einsum("ij,ij->i", normals, analytic_normal(indices, CENTER, SEMI))


def test_outward_normals_match_analytic_ellipsoid(ellipsoid_mesh):
    indices, normals = field(ellipsoid_mesh, mode="outward")

    assert len(indices) > 1000
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)

    dots = outward_agreement(indices, normals)
    assert dots.min() > 0.5
    assert dots.mean() > 0.95


def test_inward_normals_negate_outward(ellipsoid_mesh):
    out_idx, out_normals = field(ellipsoid_mesh, mode="outward")
    in_idx, in_normals = field(ellipsoid_mesh, mode="inward")

    assert np.array_equal(out_idx, in_idx)
    assert np.allclose(in_normals, -out_normals)


def test_natural_normals_point_away_on_both_sides(ellipsoid_mesh):
    indices, normals = field(ellipsoid_mesh, mode="natural")

    dots = outward_agreement(indices, normals)
    inside = implicit(indices, CENTER, SEMI) < 1.0

    assert inside.any() and (~inside).any()
    assert dots[~inside].mean() > 0.9
    assert dots[inside].mean() < -0.9


def test_inside_and_outside_partition_band(ellipsoid_mesh):
    all_idx, _ = field(ellipsoid_mesh, mode="outward")
    out_idx, _ = field(ellipsoid_mesh, mode="outside_only")
    in_idx, _ = field(ellipsoid_mesh, mode="inside_only")

    as_set = {tuple(x) for x in all_idx}
    outside, inside = {tuple(x) for x in out_idx}, {tuple(x) for x in in_idx}

    assert outside and inside
    assert outside <= as_set and inside <= as_set
    assert not (outside & inside)
    assert outside | inside == as_set

    assert implicit(out_idx, CENTER, SEMI).mean() > 1.0
    assert implicit(in_idx, CENTER, SEMI).mean() < 1.0


def test_inside_only_normals_point_inward(ellipsoid_mesh):
    indices, normals = field(ellipsoid_mesh, mode="inside_only")
    assert outward_agreement(indices, normals).mean() < -0.9


def test_larger_height_widens_band(ellipsoid_mesh):
    narrow, _ = field(ellipsoid_mesh, height=1)
    wide, _ = field(ellipsoid_mesh, height=4)

    assert len(wide) > len(narrow)
    assert {tuple(x) for x in narrow} <= {tuple(x) for x in wide}


def test_band_stays_within_surface_height(ellipsoid_mesh):
    height = 3
    indices, _ = field(ellipsoid_mesh, height=height)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(ellipsoid_mesh))
    centers = indices.astype(np.float32)
    distances = scene.compute_distance(o3d.core.Tensor(centers)).numpy()

    assert distances.max() <= height + 1e-3


@pytest.mark.parametrize("max_length", [7, 13, 20])
def test_query_band_tile_size_invariant(ellipsoid_mesh, max_length):
    shape = (46, 40, 32)
    offset = np.zeros(3, dtype=int)

    whole = _get_query_indices_band(
        ellipsoid_mesh, shape, offset, spacing=1.0, height=4, max_length=512
    )
    tiled = _get_query_indices_band(
        ellipsoid_mesh, shape, offset, spacing=1.0, height=4, max_length=max_length
    )

    assert len(whole) > 0
    assert {tuple(x) for x in whole} == {tuple(x) for x in tiled}


def test_ragged_volume_uses_single_tile_shape(ellipsoid_mesh, monkeypatch):
    import tme.utils.normal_field as module

    shapes = []
    transform = module._distance_transform

    def recording(volume):
        shapes.append(tuple(volume.shape))
        return transform(volume)

    monkeypatch.setattr(module, "_distance_transform", recording)

    _get_query_indices_band(
        ellipsoid_mesh,
        (31, 27, 23),
        np.zeros(3, dtype=int),
        spacing=1.0,
        height=4,
        max_length=20,
    )

    assert len(shapes) > 1
    assert len(set(shapes)) == 1


def test_explicit_offset_returns_caller_frame_indices(ellipsoid_mesh):
    base_idx, _ = field(ellipsoid_mesh, mode="outward")

    for shift in ([-3, 5, 2], [4, -6, 1]):
        indices, normals = field(
            ellipsoid_mesh, mode="outward", offset=tuple(shift), shape=(60, 60, 60)
        )
        assert {tuple(x) for x in base_idx} <= {tuple(x) for x in indices}
        assert outward_agreement(indices, normals).mean() > 0.9


def test_distance_volume_sign_and_surface_zero(ellipsoid_mesh):
    shape = (46, 40, 32)
    sdf = _compute_distance_volume(
        ellipsoid_mesh,
        shape,
        np.zeros(3, dtype=int),
        spacing=1.0,
        height=3,
        trust_vertex_normals=True,
    )
    assert sdf[tuple(np.round(CENTER).astype(int))] < 0

    indices = np.argwhere(np.abs(sdf) <= 0.5)
    assert len(indices) > 0
    assert np.abs(implicit(indices, CENTER, SEMI) - 1.0).mean() < 0.2


def test_distance_volume_marks_unvisited_voxels_as_far(ellipsoid_mesh):
    sdf = _compute_distance_volume(
        ellipsoid_mesh,
        (46, 40, 32),
        np.zeros(3, dtype=int),
        spacing=1.0,
        height=2,
        trust_vertex_normals=True,
    )
    assert np.abs(sdf[0, 0, 0]) > 2


def test_boundary_filter_preserves_closed_mesh(ellipsoid_mesh):
    indices = np.argwhere(np.ones((4, 4, 4), dtype=bool))
    keep = _filter_boundary_artifacts(ellipsoid_mesh, indices, 1.0, normal_cutoff=0)
    assert keep.all()


def test_filter_rejects_voxels_beyond_an_open_rim(open_mesh):
    beyond = np.argwhere(np.ones((46, 40, 32), dtype=bool))
    keep = _filter_boundary_artifacts(open_mesh, beyond, 1.0, normal_cutoff=1.0)
    assert not keep.all()


def test_erode_mesh_boundary_recedes_the_rim(open_mesh):
    original_rim = np.asarray(open_mesh.vertices)[
        np.unique(
            np.asarray(open_mesh.get_non_manifold_edges(allow_boundary_edges=False))
        )
    ]
    assert len(original_rim) > 0

    before = len(open_mesh.triangles)
    eroded = _erode_mesh_boundary(o3d.geometry.TriangleMesh(open_mesh), 3.0)
    assert len(eroded.triangles) < before

    rim_ids = np.unique(
        np.asarray(eroded.get_non_manifold_edges(allow_boundary_edges=False))
    )
    new_rim = np.asarray(eroded.vertices)[rim_ids]
    distances = np.linalg.norm(
        new_rim[:, None, :] - original_rim[None, :, :], axis=2
    ).min(axis=1)
    assert distances.min() >= 3.0


def test_boundary_erosion_preserves_closed_mesh(ellipsoid_mesh):
    before = len(ellipsoid_mesh.triangles)
    eroded = _erode_mesh_boundary(o3d.geometry.TriangleMesh(ellipsoid_mesh), 5.0)
    assert len(eroded.triangles) == before


def test_larger_erosion_removes_more(open_mesh):
    small = _erode_mesh_boundary(o3d.geometry.TriangleMesh(open_mesh), 1.5)
    large = _erode_mesh_boundary(o3d.geometry.TriangleMesh(open_mesh), 5.0)
    assert len(large.triangles) < len(small.triangles)


def test_spacing_scales_the_grid(ellipsoid_mesh):
    fine, _ = compute_normal_field(
        ellipsoid_mesh, spacing=1.0, height=2, normal_cutoff=None
    )
    coarse, _ = compute_normal_field(
        ellipsoid_mesh, spacing=2.0, height=2, normal_cutoff=None
    )
    assert coarse.max(axis=0).max() < fine.max(axis=0).max()


def test_normal_cutoff_filtering_only_removes(open_mesh):
    unfiltered, _ = compute_normal_field(
        open_mesh, spacing=1.0, height=2, normal_cutoff=None
    )
    filtered, _ = compute_normal_field(
        open_mesh, spacing=1.0, height=2, normal_cutoff=0
    )
    assert {tuple(x) for x in filtered} < {tuple(x) for x in unfiltered}


def test_compute_normal_field_requires_open3d(monkeypatch, ellipsoid_mesh):
    real_import = builtins.__import__

    def fake(module, *args, **kwargs):
        if module == "open3d" or module.startswith("open3d."):
            raise ImportError("No module named 'open3d'")
        return real_import(module, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "open3d", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake)

    with pytest.raises(ImportError):
        compute_normal_field(ellipsoid_mesh, spacing=1.0, height=2)
