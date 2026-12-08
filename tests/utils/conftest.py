"""
Ellipsoid fixtures for the mesh and normal field tests.

Off-center and triaxial, since a sphere cannot tell a normal from a transposed one.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

CENTER = np.array([22.0, 19.0, 15.0])
SEMI = np.array([14.0, 9.0, 6.0])
SHAPE = (46, 40, 32)


def implicit(points, center=CENTER, semi=SEMI):
    return np.sum(((np.asarray(points) - center) / semi) ** 2, axis=-1)


def analytic_normal(points, center=CENTER, semi=SEMI):
    gradient = 2.0 * (np.asarray(points) - center) / semi**2
    return gradient / np.linalg.norm(gradient, axis=-1, keepdims=True)


def ellipsoid_array(shape=SHAPE, center=CENTER, semi=SEMI, edge=0.5):
    """Soft edge, so marching-cubes vertices do not sit on voxel centers."""
    indices = np.indices(shape).astype(np.float64)
    radius = np.sqrt(sum(((indices[i] - center[i]) / semi[i]) ** 2 for i in range(3)))
    return np.clip(0.5 + (1.0 - radius) / edge, 0.0, 1.0).astype(np.float32)


@pytest.fixture
def ellipsoid():
    return ellipsoid_array()


@pytest.fixture
def ellipsoid_mesh():
    from tme.io import Density
    from tme.utils.mesh import marching_cubes

    return marching_cubes(
        Density(ellipsoid_array(), spacing=1.0, origin=0.0),
        threshold=0.5,
        smoothing_iterations=0,
        simplify=0,
    )


@pytest.fixture
def open_mesh(ellipsoid_mesh):
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(ellipsoid_mesh)
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    keep = vertices[triangles].mean(axis=1)[:, 0] < CENTER[0] + 6.0
    mesh.triangles = o3d.utility.Vector3iVector(triangles[keep])
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh
