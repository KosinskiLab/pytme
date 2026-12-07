"""
Near-optimal coverings of SO(3) using Karney's approach.

Reference: Karney, Quaternions in molecular modeling,
J. Mol. Graph. Mod. 25(5), 595-604 (2007).

Rotation set parameters are adapted from Karney's orientation catalogue
(https://github.com/cffk/orientation) distributed under the MIT License:

    Copyright (c) 2006-2015, Charles Karney, SRI International

    Permission is hereby granted, free of charge, to any person
    obtaining a copy of this software and associated documentation
    files (the "Software"), to deal in the Software without
    restriction, including without limitation the rights to use, copy,
    modify, merge, publish, distribute, sublicense, and/or sell copies
    of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be
    included in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
    EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
    HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
    WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

RotationSetKind = Literal["c48", "c600v", "c600vc"]

__all__ = ["sample_quaternions"]


@dataclass(frozen=True)
class RotationSetSpec:
    """Compact recipe for a rotation set with a measured covering radius."""

    name: str
    kind: RotationSetKind
    rotations: int
    covering_radius: float
    delta: float = 0.0
    sigma: float = 0.0


# ``c48s`` denotes locally screened replacements of Karney's sets.
_ROTATION_SET_SPECS = (
    RotationSetSpec("c48u1", "c48", 24, 62.79942962, 0.70000),
    RotationSetSpec("c600v", "c600v", 60, 44.47751219),
    RotationSetSpec("c48n9", "c48", 216, 36.47402631, 0.26091, 7.00),
    RotationSetSpec("c600vc", "c600vc", 360, 27.78455688),
    RotationSetSpec("c48u27", "c48", 648, 20.82970755, 0.33582),
    RotationSetSpec("c48s83", "c48", 1992, 16.04562621, 0.20747, 4.00),
    RotationSetSpec("c48u157", "c48", 3768, 14.49474377, 0.20710),
    RotationSetSpec("c48s181", "c48", 4344, 12.10928499, 0.18819, 1.75),
    RotationSetSpec("c48n309", "c48", 7416, 9.71585825, 0.15167, 1.86),
    RotationSetSpec("c48u519", "c48", 12456, 9.05200443, 0.13807),
    RotationSetSpec("c48n527", "c48", 12648, 8.16982366, 0.12599, 1.86),
    RotationSetSpec("c48s815", "c48", 19560, 7.37857341, 0.11497, 1.00),
    RotationSetSpec("c48s1153", "c48", 27672, 6.56957178, 0.10282, 0.50),
    RotationSetSpec("c48u1201", "c48", 28824, 6.47849776, 0.09999),
    RotationSetSpec("c48s1641", "c48", 39384, 5.70359430, 0.08835, 1.25),
    RotationSetSpec("c48u2219", "c48", 53256, 5.27285403, 0.08249),
    RotationSetSpec("c48s2243", "c48", 53832, 5.16729990, 0.07689, 1.50),
    RotationSetSpec("c48s2947", "c48", 70728, 4.66969038, 0.07300, 0.75),
    RotationSetSpec("c48s3733", "c48", 89592, 4.34236167, 0.06787, 0.75),
    RotationSetSpec("c48u4701", "c48", 112824, 4.21974136, 0.06372),
    RotationSetSpec("c48s4749", "c48", 113976, 3.92347901, 0.06130, 1.00),
    RotationSetSpec("c48u5879", "c48", 141096, 3.73507589, 0.05837),
    RotationSetSpec("c48u7111", "c48", 170664, 3.52879791, 0.05514),
    RotationSetSpec("c48s8649", "c48", 207576, 3.21711918, 0.05025, 1.00),
    RotationSetSpec("c48s10305", "c48", 247320, 3.09145273, 0.04828, 0.50),
    RotationSetSpec("c48u12251", "c48", 294024, 2.90342482, 0.045354),
)


def _quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-first quaternions."""
    w1, x1, y1, z1 = np.moveaxis(np.asarray(a), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def _cubic_rotation_group() -> np.ndarray:
    """Return scalar-first quaternions for the 24 cubic rotations."""
    points = []
    for axis in range(4):
        for sign in (-1.0, 1.0):
            point = np.zeros(4)
            point[axis] = sign
            points.append(point)

    for bits in range(16):
        points.append(
            np.array([0.5 if bits & (1 << axis) else -0.5 for axis in range(4)])
        )

    root_half = 1.0 / np.sqrt(2.0)
    for first in range(4):
        for second in range(first + 1, 4):
            for first_sign in (-1.0, 1.0):
                for second_sign in (-1.0, 1.0):
                    point = np.zeros(4)
                    point[first] = first_sign * root_half
                    point[second] = second_sign * root_half
                    points.append(point)

    rotations = {}
    for point in points:
        first_nonzero = np.flatnonzero(point)[0]
        if point[first_nonzero] < 0:
            point = -point
        rotations.setdefault(tuple(np.round(point, 15)), point)
    return np.stack(tuple(rotations.values()))


def _construct_c48(delta: float, sigma: float = 0.0) -> np.ndarray:
    """Construct a 48-cell BCC grid as scalar-first quaternions."""
    limit = np.sqrt(2.0) - 1.0
    if sigma:
        max_index = int(np.ceil(2 * np.arcsinh(sigma * limit) / (sigma * delta)))
    else:
        max_index = int(np.ceil(2 * limit / delta))

    values = np.arange(-max_index, max_index + 1, dtype=np.int64)
    k, ell, m = np.meshgrid(values, values, values, indexing="ij")
    bcc = ((k - ell) % 2 == 0) & ((ell - m) % 2 == 0)
    indices = np.stack((k[bcc], ell[bcc], m[bcc]), axis=1)
    xyz = indices * delta / 2.0
    if sigma:
        xyz = np.sinh(sigma * xyz) / sigma

    # Strict inequalities assign shared boundary points to only one cell.
    inside = (np.max(np.abs(xyz), axis=1) < limit) & (np.sum(np.abs(xyz), axis=1) < 1.0)
    points = np.column_stack((np.ones(np.count_nonzero(inside)), xyz[inside]))
    base = points / np.linalg.norm(points, axis=1, keepdims=True)
    group = _cubic_rotation_group()
    return _quaternion_multiply(group[:, None], base[None]).reshape(-1, 4)


def _canonicalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    """Identify antipodes and remove duplicate scalar-first quaternions."""
    first_nonzero = np.argmax(np.abs(quaternions) > 1e-12, axis=1)
    signs = np.where(
        quaternions[np.arange(len(quaternions)), first_nonzero] < 0, -1.0, 1.0
    )
    quaternions = quaternions * signs[:, None]
    _, indices = np.unique(np.round(quaternions, 12), axis=0, return_index=True)
    return quaternions[np.sort(indices)]


def _construct_600_cell(include_centres: bool) -> np.ndarray:
    """Construct the vertex or vertex-plus-cell-centre 600-cell set."""
    vertices = Rotation.create_group("I").as_quat()[:, (3, 0, 1, 2)]
    if not include_centres:
        return _canonicalize_quaternions(vertices)

    antipodal_vertices = np.concatenate((vertices, -vertices))
    centres = ConvexHull(antipodal_vertices).equations[:, :4]
    return _canonicalize_quaternions(np.concatenate((vertices, centres)))


def _identity_first(quaternions: np.ndarray) -> np.ndarray:
    """Swap the identity to index 0 with a positive scalar part."""
    identity = np.flatnonzero(
        np.all(np.isclose(np.abs(quaternions), (1, 0, 0, 0)), axis=1)
    )
    if identity.size == 0:
        raise RuntimeError("constructed rotation set does not contain the identity")

    quaternions[[0, identity[0]]] = quaternions[[identity[0], 0]]
    if quaternions[0, 0] < 0:
        quaternions[0] *= -1
    return quaternions


def _get_rotation_set_spec(angular_sampling: float) -> RotationSetSpec | None:
    """Return the smallest certified specification meeting the request."""
    eligible = (
        spec for spec in _ROTATION_SET_SPECS if spec.covering_radius <= angular_sampling
    )
    return min(
        eligible,
        key=lambda candidate: (candidate.rotations, candidate.covering_radius),
        default=None,
    )


def sample_quaternions(angular_sampling: float) -> tuple[np.ndarray, float]:
    """
    Quaternions ``(w, x, y, z)`` covering SO(3) to ``angular_sampling`` degrees.

    Parameters
    ----------
    angular_sampling : float
        Maximum covering radius in degrees.

    Returns
    -------
    tuple of np.ndarray and float
        Quaternions with shape ``(n, 4)`` and the covering radius in degrees, which
        is ``angular_sampling`` for an uncertified grid and 180 for the identity
        alone.

    Raises
    ------
    ValueError
        If ``angular_sampling`` is not positive and finite.
    """
    if not np.isfinite(angular_sampling) or angular_sampling <= 0:
        raise ValueError("angular_sampling must be positive and finite")

    if angular_sampling >= 180:
        return np.array([[1.0, 0.0, 0.0, 0.0]]), 180.0

    spec = _get_rotation_set_spec(angular_sampling)
    if spec is None:
        # BCC covering radius = sqrt(5) * delta / 4. Quaternion geodesic
        # distances are half the corresponding physical rotation angles.
        delta = 2 * np.radians(angular_sampling) / np.sqrt(5.0)
        return _identity_first(_construct_c48(delta)), float(angular_sampling)
    if spec.kind == "c48":
        quaternions = _construct_c48(spec.delta, spec.sigma)
    elif spec.kind in ("c600v", "c600vc"):
        quaternions = _construct_600_cell(include_centres=spec.kind == "c600vc")
    else:
        assert_never(spec.kind)

    if len(quaternions) != spec.rotations:
        raise RuntimeError(
            f"{spec.name} generated {len(quaternions)} rotations; "
            f"expected {spec.rotations}"
        )
    return _identity_first(quaternions), float(spec.covering_radius)
