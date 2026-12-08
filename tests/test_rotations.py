"""
Tests for rotation conversion, sampling and symmetry.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from tme.rotations import (
    align_to_axis,
    align_vectors,
    euler_from_matrix,
    euler_to_matrix,
    get_symmetry_matrices,
    reduce_rotations_by_symmetry,
    sample_rotations,
)
from tme.utils.karney import _ROTATION_SET_SPECS, sample_quaternions

SEQS = ("ZYZ", "zyz", "XYZ", "xyz", "ZXZ", "yzx")


def test_euler_to_matrix_zyz_identity_at_zero():
    assert np.allclose(euler_to_matrix(np.zeros(3)), np.eye(3), atol=1e-6)


def test_euler_to_matrix_is_orthogonal():
    R = euler_to_matrix(np.asarray([40.0, 110.0, -70.0]))
    # float64 roundoff, a float32 matrix misses by about 1e-7.
    assert np.allclose(R @ R.T, np.eye(3), rtol=0, atol=1e-12)
    assert np.allclose(np.linalg.det(R), 1.0, rtol=0, atol=1e-12)


def test_sampling_returns_valid_rotations():
    R = sample_rotations(40.0, 3)[0]
    assert R.ndim == 3 and R.shape[1:] == (3, 3)
    assert np.allclose(np.einsum("nij,nkj->nik", R, R), np.eye(3), atol=1e-4)
    # Orthogonality alone admits reflections.
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-4)


def test_sampling_uses_scalar_first_quaternions():
    # The constructor emits (w, x, y, z) but scipy wants (x, y, z, w).
    quat = sample_quaternions(30.0)[0]
    index = np.flatnonzero((np.abs(quat[:, 0]) > 0.1) & (np.abs(quat[:, 0]) < 0.9))[0]
    w, x, y, z = quat[index]
    expected = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    assert np.allclose(sample_rotations(30.0, 3)[0][index], expected, atol=1e-6)
    # A conjugated convention would send x to -y here instead.
    assert not np.allclose(expected, expected.T, atol=1e-3)


def test_sampling_2d_covers_full_circle_uniformly():
    R = sample_rotations(90.0, 2)[0]
    assert R.shape == (4, 2, 2)
    angles = np.sort(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    assert np.allclose(np.diff(angles), np.pi / 2, atol=1e-5)


def test_sampling_2d_uses_closest_step():
    for angle in (10.1, 10.3, 10.6, 10.2, 10.5, 10.8):
        n = sample_rotations(angle, 2)[0].shape[0]
        assert n == round(360.0 / angle), angle

        for other in (n - 1, n + 1):
            assert abs(360.0 / n - angle) <= abs(360.0 / other - angle), angle


def _rotations(sampling=30.0):
    return np.asarray(sample_rotations(sampling, 3)[0], dtype=np.float64)


def test_sampling_starts_at_the_identity():
    assert np.allclose(_rotations()[0], np.eye(3), atol=1e-6)


def test_euler_to_matrix_reads_degrees():
    # The same numbers taken as radians give a different, still valid, rotation.
    R = np.asarray(euler_to_matrix(np.asarray([90.0, 0.0, 0.0])))
    expected = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(R, expected, atol=1e-6)


def test_euler_from_matrix_returns_degrees():
    R = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(euler_from_matrix(R), [90.0, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("seq", SEQS)
def test_euler_roundtrip(seq):
    angles = np.asarray([45.0, 30.0, 60.0])
    recovered = euler_from_matrix(euler_to_matrix(angles, seq=seq), seq=seq)
    assert np.allclose(angles, recovered, atol=1e-4)


@pytest.mark.parametrize("seq", SEQS)
def test_euler_roundtrip_over_the_full_range(seq):
    rng = np.random.default_rng(0)
    angles = rng.uniform(-180.0, 180.0, size=(64, 3))
    R = np.asarray(euler_to_matrix(angles, seq=seq), dtype=np.float64)
    reconstructed = np.asarray(
        euler_to_matrix(euler_from_matrix(R, seq=seq), seq=seq), dtype=np.float64
    )
    # Euler angles are not unique at the poles, so the matrix is the invariant.
    assert np.allclose(R, reconstructed, atol=1e-5)


@pytest.mark.parametrize("seq", SEQS)
def test_euler_to_matrix_batches(seq):
    angles = np.asarray([[45.0, 30.0, 60.0], [-10.0, 120.0, 5.0]])
    batched = np.asarray(euler_to_matrix(angles, seq=seq))
    singles = np.stack([np.asarray(euler_to_matrix(a, seq=seq)) for a in angles])
    assert np.allclose(batched, singles, atol=1e-6)


def test_euler_to_matrix_zyz_is_intrinsic():
    intrinsic = np.asarray(euler_to_matrix(np.asarray([30.0, 40.0, 50.0]), seq="ZYZ"))
    extrinsic = np.asarray(euler_to_matrix(np.asarray([30.0, 40.0, 50.0]), seq="zyz"))
    assert not np.allclose(intrinsic, extrinsic, atol=1e-3)
    assert np.allclose(
        intrinsic,
        np.asarray(euler_to_matrix(np.asarray([50.0, 40.0, 30.0]), seq="zyz")),
        atol=1e-6,
    )


def test_euler_rejects_malformed_sequences():
    for seq in ("ZY", "ZyZ", "ZQZ", "ZZY"):
        with pytest.raises(ValueError):
            euler_to_matrix(np.zeros(3), seq=seq)


def test_align_vectors_maps_base_onto_target():
    rot = align_vectors((1, 0, 0), (0, 0, 1))
    assert np.allclose(rot.T @ np.array([1.0, 0, 0]), [0, 0, 1], atol=1e-6)


def test_align_equal_vectors_is_identity():
    assert np.allclose(align_vectors((0, 0, 1), (0, 0, 1)), np.eye(3), atol=1e-6)


def test_align_vectors_handles_antiparallel_vectors():
    rot = align_vectors((0, 0, 1), (0, 0, -1))
    assert np.allclose(rot.T @ np.array([0.0, 0, 1]), [0, 0, -1], atol=1e-6)
    assert np.allclose(np.linalg.det(rot), 1.0, atol=1e-5)


def test_align_vectors_batches():
    rng = np.random.default_rng(3)
    bases, targets = rng.normal(size=(16, 3)), rng.normal(size=(16, 3))
    rot = align_vectors(bases, targets)
    mapped = np.einsum(
        "nji,nj->ni", rot, bases / np.linalg.norm(bases, axis=1)[:, None]
    )
    assert np.allclose(
        mapped, targets / np.linalg.norm(targets, axis=1)[:, None], atol=1e-5
    )


@pytest.mark.parametrize("count", [0, 1, 3])
@pytest.mark.parametrize("batched_base", [False, True])
def test_align_vectors_preserves_batch_shape(count, batched_base):
    base, target = np.array([1, 0, 0]), np.array([0, 0, 1])
    a, b = (
        (np.tile(base, (count, 1)), target)
        if batched_base
        else (
            base,
            np.tile(target, (count, 1)),
        )
    )
    rotations = align_vectors(a, b)
    assert rotations.shape == (count, 3, 3)
    assert rotations.dtype == np.float64
    np.testing.assert_allclose(
        base @ rotations, np.tile(target, (count, 1)), atol=1e-12
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_align_vectors_resolves_small_deviations_from_parallel(sign):
    target = np.array([1e-6, 0.0, sign])
    target /= np.linalg.norm(target)
    rotation = align_vectors([0, 0, 1], target)
    np.testing.assert_allclose(rotation[2], target, atol=1e-12)


@pytest.mark.parametrize("vector", [[0, 0, 0], [0, 0, np.nan], [0, 0, np.inf]])
def test_align_vectors_rejects_invalid_directions(vector):
    with pytest.raises(ValueError, match="finite and nonzero"):
        align_vectors(vector)


def test_align_vectors_preserves_length():
    vec = np.array([1.0, 2.0, 3.0])
    rotated = align_vectors((1, 2, 3), (0, 0, 1)) @ vec
    assert np.allclose(np.linalg.norm(vec), np.linalg.norm(rotated), atol=1e-5)


def test_align_to_axis_places_principal_axis_on_z():
    coords = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    transformed = coords @ align_to_axis(coords, axis=2)
    principal = transformed[-1] - transformed[0]
    assert abs(principal[2]) > abs(principal[0])


def test_align_to_axis_accepts_weights():
    coords = np.random.default_rng(1).normal(size=(10, 3))
    rot = align_to_axis(coords, weights=np.ones(10))
    assert rot.shape == (3, 3)
    assert np.allclose(np.linalg.det(rot), 1.0, atol=1e-5)


def test_align_to_axis_flip_differs():
    coords = np.array([[0.0, 0, 0], [1, 0, 0]])
    assert not np.allclose(
        align_to_axis(coords, axis=2, flip=False),
        align_to_axis(coords, axis=2, flip=True),
    )


def test_align_to_axis_selects_secondary_eigenvector():
    coords = np.random.default_rng(2).normal(size=(20, 3)) @ np.diag([5.0, 2.0, 1.0])
    second = align_to_axis(coords, eigenvector_index=1)
    assert not np.allclose(second, align_to_axis(coords, eigenvector_index=0))


@pytest.mark.parametrize("argument", ["axis", "eigenvector_index"])
@pytest.mark.parametrize("index", [-1, 3])
def test_align_to_axis_rejects_invalid_index(argument, index):
    with pytest.raises(ValueError, match=argument):
        align_to_axis(
            np.random.default_rng(4).normal(size=(10, 3)), **{argument: index}
        )


def test_symmetry_matrices_have_group_order():
    assert len(get_symmetry_matrices("C2")) == 2
    assert len(get_symmetry_matrices("C4")) == 4
    assert len(get_symmetry_matrices("D2")) == 4
    assert len(get_symmetry_matrices("T")) == 12
    assert len(get_symmetry_matrices("O")) == 24
    assert len(get_symmetry_matrices("I")) == 60
    assert np.allclose(get_symmetry_matrices("C2")[0], np.eye(3), atol=1e-6)


def test_symmetry_matrices_accept_a_custom_axis():
    mats = get_symmetry_matrices("C3", axis=(1, 2, 2))
    assert len(mats) == 3
    assert np.allclose(np.linalg.det(mats), 1.0, atol=1e-5)
    axis = np.asarray([1.0, 2.0, 2.0]) / 3
    assert np.allclose(mats @ axis, axis, atol=1e-5)


def test_dihedral_symmetry_accepts_custom_axis():
    mats = get_symmetry_matrices("D3", axis=(1, 1, 0))
    axis = np.asarray([1.0, 1.0, 0.0]) / np.sqrt(2)

    assert len(mats) == 6
    assert np.allclose(np.abs(mats @ axis @ axis), 1.0, atol=1e-5)


def _relion_group(generators):
    # RELION's rot_axis rotations, transposed, closed under products.
    elements = [np.eye(3)]
    for fold, axis in generators:
        axis = np.asarray(axis, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        for j in range(1, fold):
            rotation = Rotation.from_rotvec(axis * np.radians(j * 360 / fold))
            elements.append(rotation.as_matrix().T)

    def known(matrix):
        return any(np.abs(matrix - other).max() < 1e-4 for other in elements)

    grew = True
    while grew:
        grew = False
        for a in list(elements):
            for b in list(elements):
                if not known(a @ b):
                    elements.append(a @ b)
                    grew = True

    return np.stack(elements)


RELION = {
    "C1": [],
    "C2": [(2, (0, 0, 1))],
    "C5": [(5, (0, 0, 1))],
    "C7": [(7, (0, 0, 1))],
    "D1": [(2, (1, 0, 0))],
    "D2": [(2, (0, 0, 1)), (2, (1, 0, 0))],
    "D3": [(3, (0, 0, 1)), (2, (1, 0, 0))],
    "D7": [(7, (0, 0, 1)), (2, (1, 0, 0))],
    "T": [(3, (0, 0, 1)), (2, (0, 0.816496, 0.577350))],
    "O": [(3, (0.5773502, 0.5773502, 0.5773502)), (4, (0, 0, 1))],
    "I1": [
        (2, (1, 0, 0)),
        (5, (0.8506508, 0, -0.5257311)),
        (3, (0.9341724, 0.3568221, 0)),
    ],
    "I2": [
        (2, (0, 0, 1)),
        (5, (0.525731114, 0, 0.850650807)),
        (3, (0, 0.356822076, 0.934172364)),
    ],
    "I3": [
        (5, (0, 0, 1)),
        (2, (-0.5257311, 0, 0.8506508)),
        (3, (-0.4911235, 0.3568221, 0.7946545)),
    ],
    "I4": [
        (2, (0.5257311, 0, 0.8506508)),
        (5, (0.8944272, 0, 0.4472136)),
        (3, (0.4911235, 0.3568221, 0.7946545)),
    ],
}


@pytest.mark.parametrize("name", sorted(RELION))
def test_symmetry_groups_are_relions_settings(name):
    ours, theirs = get_symmetry_matrices(name), _relion_group(RELION[name])
    assert len(ours) == len(theirs)
    distance = np.abs(ours[:, None] - theirs[None]).max(axis=(2, 3))
    assert distance.min(axis=1).max() < 1e-5


@pytest.mark.parametrize("name", sorted(RELION))
def test_symmetry_matrices_are_rotations_to_float64_roundoff(name):
    mats = get_symmetry_matrices(name)
    eye = np.broadcast_to(np.eye(3), mats.shape)
    assert np.allclose(mats @ mats.swapaxes(-1, -2), eye, rtol=0, atol=1e-12)


def test_i_is_i2():
    assert np.allclose(get_symmetry_matrices("I"), get_symmetry_matrices("I2"))


def test_symmetry_names_are_case_insensitive():
    assert np.allclose(get_symmetry_matrices("i3"), get_symmetry_matrices("I3"))


@pytest.mark.parametrize("name", ["C1", "D7", "T", "O", "I3"])
def test_the_identity_comes_first(name):
    assert np.allclose(get_symmetry_matrices(name)[0], np.eye(3), atol=1e-6)


def test_symmetry_rejects_unknown_groups():
    with pytest.raises(ValueError):
        get_symmetry_matrices("X5")


def test_symmetry_groups_are_closed():
    for sym in ("C2", "C4", "D2", "D3", "D4"):
        mats = get_symmetry_matrices(sym)
        for a in mats:
            for b in mats:
                nearest = min(float(np.linalg.norm(a @ b - m)) for m in mats)
                assert nearest < 1e-4, f"{sym} is not closed under composition"


def test_reduction_is_a_noop_for_c1():
    full = _rotations()
    assert reduce_rotations_by_symmetry(full, "C1").shape[0] == full.shape[0]


# A closure-dependent implementation collapses nothing at coarse sampling.
@pytest.mark.parametrize("sampling", [15.0, 30.0])
@pytest.mark.parametrize(
    "symmetry,low,high", [("C4", 3.0, 5.0), ("D2", 3.0, 5.5), ("C2", 1.5, 2.5)]
)
def test_reduction_scales_with_group_order(symmetry, low, high, sampling):
    full = _rotations(sampling)
    ratio = full.shape[0] / reduce_rotations_by_symmetry(full, symmetry).shape[0]
    assert low < ratio < high


def _worst_coverage(full, reduced, sym_ops):
    def ang(a, b):
        return np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1)))

    worst = 0.0
    for r in full:
        nearest = min(min(ang(r, k @ s) for s in sym_ops) for k in reduced)
        worst = max(worst, nearest)
    return worst


def test_reduction_covers_within_two_samplings():
    sampling = 30.0
    full = _rotations(sampling)
    reduced = reduce_rotations_by_symmetry(full, "D2")
    worst = _worst_coverage(full, reduced, get_symmetry_matrices("D2"))
    assert worst <= 2.0 * sampling


def _cone_coverage(reduced, reference, cone_angle, n_dirs=4000):
    # Reproduces the constrained analyzer's cone test.
    facing = reduced.transpose(0, 2, 1) @ np.asarray(reference, dtype=float)

    i = np.arange(n_dirs)
    z = 1 - 2 * (i + 0.5) / n_dirs
    r = np.sqrt(1 - z * z)
    theta = np.pi * (1 + 5**0.5) * i
    seeds = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)

    return (seeds @ facing.T >= np.cos(np.radians(cone_angle))).sum(axis=1)


def test_cyclic_reduction_leaves_no_empty_cone():
    # Reducing on the wrong side once emptied a patch of seed directions.
    full = _rotations(15.0)
    for sym in ("C2", "C3", "C4"):
        reduced = reduce_rotations_by_symmetry(full, sym)
        coverage = _cone_coverage(reduced, (0, 0, 1), 20.0)
        assert coverage.min() > 0, f"{sym} leaves seed directions with no rotation"


@pytest.mark.parametrize("sampling", [10.0, 15.0])
# Groups the sampling grids are symmetric under, so orbits split them exactly.
@pytest.mark.parametrize("symmetry", ["C2", "C4", "D2", "O"])
def test_reduction_keeps_one_per_orbit(symmetry, sampling):
    full = _rotations(sampling).astype(np.float64)
    sym_ops = get_symmetry_matrices(symmetry).astype(np.float64)
    reduced = reduce_rotations_by_symmetry(full, symmetry)
    assert reduced.shape[0] * sym_ops.shape[0] == full.shape[0]

    images = Rotation.from_matrix(np.concatenate([op @ reduced for op in sym_ops]))
    closeness = np.abs(Rotation.from_matrix(full).as_quat() @ images.as_quat().T)
    assert closeness.max(axis=1).min() > 1 - 1e-9


def test_reduction_collapses_left_orbits():
    sym_ops = get_symmetry_matrices("C4")
    angles = np.random.default_rng(5).uniform(-180.0, 180.0, size=(20, 3))
    for a in angles:
        R = np.asarray(euler_to_matrix(a), dtype=np.float64)
        assert reduce_rotations_by_symmetry(sym_ops @ R, "C4").shape[0] == 1


def test_procedural_sets_match_legacy_quaternions():
    golden = np.load("tests/data/rotations_golden.npz")
    for sampling, name in ((20.83, "c48u27"), (28.0, "c600vc")):
        expected, got = golden[name], sample_quaternions(sampling)[0]
        assert got.shape == expected.shape, name

        tree = cKDTree(np.concatenate((expected, -expected)))
        max_error = tree.query(got, k=1)[0].max()
        assert max_error < 2e-8, (name, max_error)


def test_procedural_sets_expand_to_their_declared_size():
    for spec in _ROTATION_SET_SPECS:
        quat = sample_quaternions(spec.covering_radius)[0]
        assert quat.shape == (spec.rotations, 4), spec.name
        assert np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-8), spec.name


@pytest.mark.parametrize(
    ("sampling", "expected"),
    ((35.0, 360), (20.0, 1992), (15.0, 3768), (10.0, 7416), (5.0, 70728)),
)
def test_sampling_uses_smallest_covering_set(sampling: float, expected: int):
    assert len(sample_quaternions(sampling)[0]) == expected


def test_sampling_constructs_c48_below_the_certified_range():
    quat = sample_quaternions(2.5)[0]
    assert len(quat) > _ROTATION_SET_SPECS[-1].rotations
    assert np.allclose(quat[0], (1, 0, 0, 0))


@pytest.mark.parametrize("sampling", (0.0, -1.0, np.nan, np.inf, -np.inf))
def test_sampling_rejects_nonpositive_and_nonfinite_values(sampling: float):
    with pytest.raises(ValueError):
        sample_quaternions(sampling)
    with pytest.raises(ValueError):
        sample_rotations(sampling, 3)


def test_sampling_180_degrees_is_identity():
    assert np.array_equal(sample_quaternions(180.0)[0], ((1.0, 0.0, 0.0, 0.0),))
    assert np.allclose(sample_rotations(180.0, 3)[0], np.eye(3)[None])


def test_sampling_switches_at_covering_radius():
    coarse = _ROTATION_SET_SPECS[4]
    fine = _ROTATION_SET_SPECS[5]
    above = np.nextafter(coarse.covering_radius, np.inf)
    below = np.nextafter(coarse.covering_radius, -np.inf)

    assert len(sample_quaternions(above)[0]) == coarse.rotations
    assert len(sample_quaternions(coarse.covering_radius)[0]) == coarse.rotations
    assert len(sample_quaternions(below)[0]) == fine.rotations


def test_rotation_set_specs_form_a_strict_pareto_frontier():
    for index in range(len(_ROTATION_SET_SPECS) - 1):
        coarse, fine = _ROTATION_SET_SPECS[index : index + 2]
        assert coarse.rotations < fine.rotations
        assert coarse.covering_radius > fine.covering_radius


@pytest.mark.parametrize("ndim", [2, 3])
def test_sample_rotations_reports_realized_spacing(ndim):
    from tme.rotations import sample_rotations

    matrices, realised = sample_rotations(14.0, ndim)
    assert 0 < realised <= 14.0 + 1e-9
    if ndim == 2:
        assert realised == 360.0 / matrices.shape[0]
    coarse, spacing = sample_rotations(200.0, ndim)
    # 3D falls back to the identity alone, 2D keeps two steps round the circle.
    assert (coarse.shape[0], spacing) == ((1, 180.0) if ndim == 3 else (2, 180.0))


def test_aligning_non_3d_coordinates_is_refused():
    from tme.rotations import align_to_axis

    with pytest.raises(ValueError):
        align_to_axis(np.random.default_rng(0).normal(size=(10, 2)), axis=0)


def _generated(generators):
    steps = [
        Rotation.from_rotvec(np.multiply(axis, 2 * np.pi / n / np.linalg.norm(axis)))
        for n, axis in generators
    ]
    group = [np.eye(3)]
    frontier = [np.eye(3)]
    while frontier:
        found = []
        for matrix in frontier:
            for step in steps:
                product = step.as_matrix() @ matrix
                if not any(np.allclose(product, x, atol=1e-6) for x in group):
                    group.append(product)
                    found.append(product)
        frontier = found
    return np.array(group)


# Generators from RELION's symmetries.cpp, its I being I2.
@pytest.mark.parametrize(
    "name, generators",
    [
        ("T", [(3, (0, 0, 1)), (2, (0, 0.816496, 0.577350))]),
        ("O", [(4, (0, 0, 1)), (4, (1, 0, 0))]),
        (
            "I",
            [
                (2, (0, 0, 1)),
                (5, (0.525731114, 0, 0.850650807)),
                (3, (0, 0.356822076, 0.934172364)),
            ],
        ),
    ],
)
def test_symmetry_groups_are_oriented_as_in_relion(name, generators):
    ours, relion = get_symmetry_matrices(name), _generated(generators)
    assert len(ours) == len(relion)
    for matrix in ours:
        assert any(np.allclose(matrix, x, atol=1e-5) for x in relion)
