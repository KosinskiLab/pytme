"""
Triangular surface meshes from segmentations.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np

from ..io.density import Density

__all__ = ["marching_cubes"]


def _require_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "open3d is required for mesh support. "
            "Install it with: pip install 'pytme[mesh]'"
        ) from exc
    return o3d


def _require_skimage():
    try:
        from skimage import measure
    except ImportError as exc:
        raise ImportError(
            "scikit-image is required for marching cubes. "
            "Install it with: pip install 'pytme[mesh]'"
        ) from exc
    return measure


def _orient_faces(
    vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray
) -> np.ndarray:
    """Rewind ``faces`` so the right-hand normal agrees with ``normals``."""
    triangles = vertices[faces]
    winding = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    agreement = np.einsum("ij,ij->i", winding, normals[faces].mean(axis=1))
    if np.count_nonzero(agreement > 0) * 2 >= len(agreement):
        return faces
    return faces[:, [0, 2, 1]]


def marching_cubes(
    density: Density,
    threshold: float = 0.5,
    smoothing_iterations: int = 10,
    simplify: float = 8.0,
):
    """
    Marching-cubes isosurface of a dense segmentation.

    Parameters
    ----------
    density : Density
        Segmentation whose spacing places the mesh in real space.
    threshold : float, optional
        Isosurface level. Defaults to 0.5.
    smoothing_iterations : int, optional
        Taubin smoothing iterations. Defaults to 10.
    simplify : float, optional
        Decimate to ``n_triangles / simplify`` triangles by quadric edge collapse.
        1 or less disables it. Defaults to 8.

    Returns
    -------
    open3d.geometry.TriangleMesh
        Surface mesh in Å from the first voxel of ``density``, ignoring its origin.

    Raises
    ------
    ImportError
        If open3d or scikit-image are not installed.
    """
    o3d = _require_open3d()
    measure = _require_skimage()

    array = density.data
    spacing = np.asarray(density.spacing)

    # Pad so a segmentation touching the box edge still closes, and undo the
    # resulting one voxel index shift when placing vertices in real space.
    padded = np.pad(array, 1, mode="constant", constant_values=0)
    vertices, faces, normals, _ = measure.marching_cubes(
        padded, level=threshold, spacing=tuple(spacing)
    )
    vertices = vertices - spacing
    faces = _orient_faces(vertices, faces, normals)

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.ascontiguousarray(vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.ascontiguousarray(faces, dtype=np.int32)),
    )

    if simplify > 1:
        target = max(4, round(len(faces) / simplify))
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target)

    if smoothing_iterations > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=smoothing_iterations)

    mesh.compute_vertex_normals()
    return mesh
