"""
Tests for mesh construction from segmentations.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import builtins
import sys

import numpy as np
import pytest
from conftest import analytic_normal, ellipsoid_array, implicit

o3d = pytest.importorskip("open3d", reason="open3d is an optional extra")
pytest.importorskip("skimage", reason="scikit-image is an optional extra")

from tme.io import Density  # noqa: E402
from tme.utils.mesh import (  # noqa: E402
    _orient_faces,
    _require_open3d,
    _require_skimage,
    marching_cubes,
)


def test_marching_cubes_vertices_lie_on_the_isosurface(ellipsoid):
    density = Density(ellipsoid, spacing=1.0, origin=0.0)
    mesh = marching_cubes(density, smoothing_iterations=0, simplify=0)
    values = implicit(np.asarray(mesh.vertices))
    assert np.abs(values - 1.0).max() < 0.25


def test_marching_cubes_normals_point_outward(ellipsoid):
    density = Density(ellipsoid, spacing=1.0, origin=0.0)
    mesh = marching_cubes(density, smoothing_iterations=0, simplify=0)
    vertices = np.asarray(mesh.vertices)
    dots = np.einsum(
        "ij,ij->i", np.asarray(mesh.vertex_normals), analytic_normal(vertices)
    )
    assert dots.min() > 0.0
    assert dots.mean() > 0.9


def test_marching_cubes_anisotropic_sampling():
    spacing = np.array([1.0, 2.0, 3.0])
    origin = np.array([5.0, -7.0, 11.0])

    array = ellipsoid_array()
    density = Density(array, spacing=tuple(spacing), origin=tuple(origin))
    mesh = marching_cubes(density, smoothing_iterations=0, simplify=0)

    indices = np.asarray(mesh.vertices) / spacing
    assert np.abs(implicit(indices) - 1.0).max() < 0.25


def test_orient_faces_leaves_agreeing_winding_alone():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    normals = np.tile([0.0, 0.0, 1.0], (3, 1))

    assert np.array_equal(_orient_faces(vertices, faces, normals), faces)


def test_orient_faces_rewinds_disagreeing_winding():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    normals = np.tile([0.0, 0.0, -1.0], (3, 1))

    assert np.array_equal(_orient_faces(vertices, faces, normals), [[0, 2, 1]])


def test_mesh_simplification_reduces_triangles(ellipsoid):
    density = Density(ellipsoid, spacing=1.0, origin=0.0)
    full = marching_cubes(density, smoothing_iterations=0, simplify=0)
    thinned = marching_cubes(density, smoothing_iterations=0, simplify=8.0)
    assert len(thinned.triangles) < len(full.triangles)
    assert len(thinned.triangles) == pytest.approx(len(full.triangles) / 8, rel=0.2)


def test_marching_cubes_preserves_boundary_segmentation():
    array = np.zeros((12, 12, 12), dtype=np.float32)
    array[:, 3:9, 3:9] = 1.0

    density = Density(array, spacing=1.0, origin=0.0)
    mesh = marching_cubes(density, smoothing_iterations=0, simplify=0)
    assert mesh.is_watertight()


def _hide(monkeypatch, name):
    real_import = builtins.__import__

    def fake(module, *args, **kwargs):
        if module == name or module.startswith(f"{name}."):
            raise ImportError(f"No module named {name!r}")
        return real_import(module, *args, **kwargs)

    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake)


def test_require_open3d_raises_without_open3d(monkeypatch):
    _hide(monkeypatch, "open3d")
    with pytest.raises(ImportError):
        _require_open3d()


def test_require_skimage_raises_without_skimage(monkeypatch):
    _hide(monkeypatch, "skimage")
    with pytest.raises(ImportError):
        _require_skimage()
