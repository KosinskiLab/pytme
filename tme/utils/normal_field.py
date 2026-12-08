"""
Normal vector field imposed by a triangular mesh.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree

from ..core.edt import distance_transform
from .mesh import _require_open3d
from .tile import tile

__all__ = ["compute_normal_field"]

# Higher auto tune levels are not worth the compile time here.
_distance_transform = jax.jit(
    distance_transform, compiler_options={"xla_gpu_autotune_level": 0}
)


def _get_query_indices_band(
    mesh: Any,
    shape: tuple[int, ...] | np.ndarray,
    offset: np.ndarray,
    spacing: float,
    height: int,
    max_length: int = 512,
) -> np.ndarray:
    """Voxel indices within ``height`` voxels of the mesh surface."""
    o3d = _require_open3d()

    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh(mesh, spacing)
    origin = np.round(np.asarray(grid.origin) / spacing).astype(int)

    voxels = grid.get_voxels()
    if len(voxels) == 0:
        return np.empty((0, 3), dtype=np.int32)

    surf_idx = np.array([v.grid_index for v in voxels])
    np.add(surf_idx, origin, out=surf_idx)
    np.subtract(surf_idx, offset, out=surf_idx)

    query_indices = []
    shape = np.asarray(shape, dtype=int)

    size = tuple(-(-int(n) // -(-int(n) // max_length)) for n in shape)
    for slices in tile(tuple(int(x) for x in shape), size, aligned=True):
        starts = np.array([s.start for s in slices])
        stops = np.array([s.stop for s in slices])
        pad_starts = np.maximum(0, starts - height)
        pad_stops = np.minimum(shape, stops + height)

        valid = np.all(
            (surf_idx >= pad_starts) & (surf_idx < pad_stops),
            axis=1,
        )
        if not valid.any():
            continue

        vol = np.zeros(tuple(pad_stops - pad_starts), dtype=bool)
        vol[tuple((surf_idx[valid] - pad_starts).T)] = True
        dist = _distance_transform(jnp.asarray(vol))

        inner = tuple(
            slice(a, b) for a, b in zip(starts - pad_starts, stops - pad_starts)
        )
        mask = np.asarray(dist[inner] <= height)
        if mask.any():
            indices = np.stack(np.where(mask), axis=1) + starts
            query_indices.append(indices.astype(np.int32))

    if not query_indices:
        return np.empty((0, 3), dtype=np.int32)
    return np.concatenate(query_indices, axis=0, dtype=np.int32)


def _build_scene(mesh: Any):
    o3d = _require_open3d()

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def _barycentric_normals(
    mesh: Any, triangle_ids: np.ndarray, uvs: np.ndarray
) -> np.ndarray:
    """Vertex normals of the hit triangles, interpolated at the hit point."""
    triangles = np.asarray(mesh.triangles)
    vertex_normals = np.asarray(mesh.vertex_normals)
    vn = vertex_normals[triangles[triangle_ids]]

    w = 1.0 - uvs[:, 0] - uvs[:, 1]
    return (
        w[:, None] * vn[:, 0] + uvs[:, 0, None] * vn[:, 1] + uvs[:, 1, None] * vn[:, 2]
    )


def _compute_distance_volume(
    mesh: Any,
    shape: tuple[int, ...] | np.ndarray,
    offset: np.ndarray,
    spacing: float,
    height: int,
    trust_vertex_normals: bool = False,
    scene: Any = None,
) -> np.ndarray:
    """Signed distance to ``mesh`` on the voxel grid, in real-space units."""
    o3d = _require_open3d()

    query_indices = _get_query_indices_band(
        mesh, shape, offset, spacing=spacing, height=height + 4
    )

    shape = tuple(int(x) for x in shape)
    if len(query_indices) == 0:
        return np.full(shape, 1e8, dtype=np.float32)

    # Voxel i is centred at i * spacing, as in Density and marching cubes.
    voxel_centers = (query_indices + offset) * spacing

    if scene is None:
        scene = _build_scene(mesh)
    query_tensor = o3d.core.Tensor(voxel_centers.astype(np.float32))

    if not trust_vertex_normals:
        distances = scene.compute_signed_distance(query_tensor).numpy()
    else:
        # Open meshes have no inside, so the winding number sign is meaningless.
        # Membrane segmentations are open, so the sign comes from vertex normals.
        result = scene.compute_closest_points(query_tensor)
        closest_points = result["points"].numpy()
        ref_normals = _barycentric_normals(
            mesh, result["primitive_ids"].numpy(), result["primitive_uvs"].numpy()
        )

        direction = voxel_centers - closest_points
        distances = np.linalg.norm(direction, axis=1).astype(np.float32)
        distances *= np.where(np.einsum("ij,ij->i", direction, ref_normals) < 0, -1, 1)

    edt = np.full(shape, 5 * np.abs(distances).max(), dtype=np.float32)
    edt[tuple(query_indices.T)] = distances
    return edt


def _replace_medial_axis_normals(
    mesh: Any,
    voxel_indices: np.ndarray,
    normals: np.ndarray,
    norms: np.ndarray,
    sdf_values: np.ndarray,
    spacing: float,
    scene: Any,
) -> np.ndarray:
    """Replace SDF gradient normals that are near the medial axis."""
    o3d = _require_open3d()

    unreliable = norms.ravel() < 0.3 * spacing
    if not np.any(unreliable):
        return normals

    centers = voxel_indices[unreliable] * spacing
    result = scene.compute_closest_points(o3d.core.Tensor(centers.astype(np.float32)))
    direction = _barycentric_normals(
        mesh, result["primitive_ids"].numpy(), result["primitive_uvs"].numpy()
    )
    direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-10

    displacement = centers - result["points"].numpy()
    alignment = np.einsum("ij,ij->i", displacement, direction)
    direction *= np.where(alignment * sdf_values[unreliable] < 0, -1, 1)[:, None]

    normals[unreliable] = direction
    return normals


def _filter_boundary_artifacts(
    mesh: Any,
    valid_indices: np.ndarray,
    spacing: float,
    normal_cutoff: float,
    _bary_eps: float = 1e-2,
    level: float = 0.0,
    scene: Any = None,
) -> np.ndarray:
    """Keep mask over ``valid_indices``, rejecting open-boundary artifacts."""
    o3d = _require_open3d()

    edges = np.asarray(mesh.get_non_manifold_edges(allow_boundary_edges=False))
    if len(edges) == 0:
        return np.ones(len(valid_indices), dtype=bool)

    triangles = np.asarray(mesh.triangles)

    boundary_verts = np.zeros(len(mesh.vertices), dtype=bool)
    boundary_verts[np.unique(edges)] = True

    sorted_boundary = np.sort(edges, axis=1)
    max_vid = max(triangles.max(), sorted_boundary.max()) + 1
    boundary_keys = (
        sorted_boundary[:, 0].astype(np.int64) * max_vid + sorted_boundary[:, 1]
    )
    edge_pairs = np.sort(triangles[:, [[0, 1], [0, 2], [1, 2]]], axis=2)
    edge_keys = edge_pairs[..., 0].astype(np.int64) * max_vid + edge_pairs[..., 1]
    edge_mask = np.isin(edge_keys, boundary_keys)

    if scene is None:
        scene = _build_scene(mesh)

    voxel_centers = valid_indices * spacing
    result = scene.compute_closest_points(
        o3d.core.Tensor(voxel_centers.astype(np.float32))
    )
    closest_points = result["points"].numpy()
    tri_idx = result["primitive_ids"].numpy()
    uvs = result["primitive_uvs"].numpy()

    u, v = uvs[:, 0], uvs[:, 1]
    w = 1.0 - u - v

    # A hit lies on edge (0,1) when the coordinate of the opposite vertex 2
    # vanishes, hence the roll relative to the vertex ordering below.
    bary_opposite = np.stack([v, u, w], axis=1)
    on_edge = np.any((bary_opposite < _bary_eps) & edge_mask[tri_idx], axis=1)

    bary = np.stack([w, u, v], axis=1)
    dominant = np.argmax(bary, axis=1)
    on_vertex = (
        bary[np.arange(len(dominant)), dominant] > 1.0 - _bary_eps
    ) & boundary_verts[triangles[tri_idx, dominant]]

    on_boundary = on_edge | on_vertex
    dist = np.linalg.norm(voxel_centers - closest_points, axis=1)
    return ~(on_boundary & (np.abs(dist - level) > normal_cutoff * spacing))


def _erode_mesh_boundary(mesh: Any, min_distance: float):
    """Erode open boundaries by ``min_distance`` real-space units."""
    o3d = _require_open3d()

    edges = np.asarray(mesh.get_non_manifold_edges(allow_boundary_edges=False))
    if len(edges) == 0:
        return mesh

    tree = KDTree(np.asarray(mesh.vertices)[np.unique(edges)])

    while True:
        edges = np.asarray(mesh.get_non_manifold_edges(allow_boundary_edges=False))
        if len(edges) == 0:
            break

        boundary_ids = np.unique(edges)
        dists, _ = tree.query(np.asarray(mesh.vertices)[boundary_ids])
        erode_ids = boundary_ids[dists < min_distance]
        if not len(erode_ids):
            break

        triangles = np.asarray(mesh.triangles)
        keep = ~np.isin(triangles, erode_ids).any(axis=1)
        if not keep.any():
            break

        mesh.triangles = o3d.utility.Vector3iVector(
            np.ascontiguousarray(triangles[keep], dtype=np.int32)
        )
        mesh.remove_unreferenced_vertices()

    return mesh


def compute_normal_field(
    mesh: Any,
    spacing: float,
    height: int,
    shape: tuple[int, int, int] | None = None,
    offset: tuple[int, int, int] | None = None,
    normal_offset: float | None = None,
    mode: Literal[
        "outward", "inward", "natural", "outside_only", "inside_only"
    ] = "outward",
    trust_vertex_normals: bool = True,
    normal_cutoff: float | None = 0,
    boundary_cutoff: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normal vector field from a triangle mesh, via SDF gradients.

    Parameters
    ----------
    mesh : open3d.geometry.TriangleMesh or str
        Mesh in real-space coordinates, or a path to a mesh file.
    spacing : float
        Voxel size in real-space units.
    height : int
        Maximum distance from the mesh surface, in voxels.
    shape : tuple of int, optional
        Region of interest shape in voxels, derived from the mesh bounds if None.
    offset : tuple of int, optional
        Region of interest offset in voxels, derived from the mesh bounds if None.
    normal_offset : float, optional
        Center the band this many voxels along the normal from the surface.
    mode : {'outward', 'inward', 'natural', 'outside_only', 'inside_only'}, optional
        Which voxels to include and how to orient their normals. 'natural' points
        normals away from the surface on both sides, the others use one global
        direction. Defaults to 'outward'.
    trust_vertex_normals : bool, optional
        Take the SDF sign from the vertex normals instead of the winding number,
        as open meshes require. Defaults to True.
    normal_cutoff : float, optional
        Reject voxels whose closest point is a boundary edge or vertex and that lie
        further than this many voxels from the surface. None disables the filter.
        Defaults to 0.
    boundary_cutoff : float, optional
        Erode open mesh boundaries by this many voxels first. None disables it.

    Returns
    -------
    voxel_indices : np.ndarray
        Global voxel indices where normals are defined, with shape ``(n, 3)``.
    normals : np.ndarray
        Unit normals with shape ``(n, 3)``.

    Raises
    ------
    ImportError
        If open3d is not installed.
    """
    o3d = _require_open3d()

    if isinstance(mesh, str):
        mesh = o3d.io.read_triangle_mesh(mesh)

    mesh = o3d.geometry.TriangleMesh(mesh)
    if not trust_vertex_normals or not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    _offset = 0.0 if normal_offset is None else normal_offset
    shift = _offset * spacing
    band_pad = int(np.ceil(abs(_offset)))

    if offset is None:
        mesh_min = np.asarray(mesh.get_axis_aligned_bounding_box().min_bound)
        offset = np.floor(mesh_min / spacing).astype(int) - height - band_pad

    # o3d's mesh.translate appears to be broken on some systems
    offset = np.asarray(offset)
    mesh.vertices = o3d.utility.Vector3dVector(
        np.ascontiguousarray(
            np.asarray(mesh.vertices) - np.multiply(offset, spacing), dtype=np.float64
        )
    )

    if shape is None:
        mesh_max = np.asarray(mesh.get_axis_aligned_bounding_box().max_bound)
        shape = np.ceil(mesh_max / spacing).astype(int) + height + band_pad + 8

    if boundary_cutoff is not None:
        mesh = _erode_mesh_boundary(mesh, boundary_cutoff * spacing)

    scene = _build_scene(mesh)
    shape = np.asarray(shape)
    sdf_volume = _compute_distance_volume(
        mesh,
        shape,
        np.zeros(3, dtype=int),
        spacing,
        height=height + band_pad,
        trust_vertex_normals=trust_vertex_normals,
        scene=scene,
    )

    valid = np.abs(sdf_volume - shift) <= height * spacing
    # Voxels on the surface count as outside, so the two halves cover the band.
    if mode == "outside_only":
        valid &= sdf_volume >= shift
    elif mode == "inside_only":
        valid &= sdf_volume < shift

    if normal_cutoff is not None:
        valid_indices = np.argwhere(valid)
        keep = _filter_boundary_artifacts(
            mesh,
            valid_indices,
            spacing,
            normal_cutoff,
            level=abs(shift),
            scene=scene,
        )
        valid[tuple(valid_indices[~keep].T)] = False

    # The SDF grows away from the surface, so its gradient points outward
    normals = np.stack(
        [
            gaussian_filter(
                sdf_volume, sigma=1, order=[int(i == ax) for i in range(3)]
            )[valid]
            for ax in range(3)
        ],
        axis=1,
    )
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= norms + 1e-10

    voxel_indices = np.argwhere(valid)
    sdf_valid = sdf_volume[valid]
    normals = _replace_medial_axis_normals(
        mesh, voxel_indices, normals, norms, sdf_valid, spacing, scene=scene
    )
    if mode == "natural":
        normals[sdf_valid < shift] *= -1
    elif mode in ("inward", "inside_only"):
        normals *= -1

    return (voxel_indices + offset).astype(np.int32), normals
