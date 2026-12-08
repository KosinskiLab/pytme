"""
Tests for ``pytme mask``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging
import sys

import numpy as np
import pytest

from tme.cli.mask import create_mask, main
from tme.io import Density


def test_create_mask_applies_soft_edge():
    args = {
        "mask_type": "ellipsoid",
        "shape": (20, 20),
        "radius": (6, 6),
        "center": (10, 10),
    }

    hard = create_mask(**args)
    soft = create_mask(**args, soft_edge_width=2)

    assert set(np.unique(hard)) == {0.0, 1.0}
    assert soft[10, 10] == 1.0
    assert ((soft > 0) & (soft < 1)).any(), "the falloff has to reach the output"
    assert not np.array_equal(hard, soft)


def _blobs(*blobs, shape=(32, 32, 32)):
    grid = np.indices(shape, dtype=np.float32)
    data = np.zeros(shape, dtype=np.float32)
    for center, sigma in blobs:
        offset = grid - np.asarray(center, dtype=np.float32).reshape(3, 1, 1, 1)
        data += np.exp(-np.sum(offset**2, axis=0) / (2 * sigma**2))
    return data


def _template(tmp_path, noise=0.15, seed=0, scale=1.0, spacing=1.0):
    data = scale * _blobs(((16, 16, 16), 5.0))
    if noise:
        data = data + np.random.default_rng(seed).normal(0, noise, data.shape)

    path = tmp_path / f"template_{scale}_{spacing}.mrc"
    density = Density(np.asarray(data, dtype=np.float32), spacing=spacing)
    density.to_file(str(path))
    return str(path)


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["pytme mask", *argv])
    main()


def _mask(monkeypatch, tmp_path, template, *argv):
    out = tmp_path / "out.mrc"
    _run(monkeypatch, "-i", template, *argv, "-o", str(out))
    return Density.from_file(str(out)).data


def _fail(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["pytme mask", *argv])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 2


def _components(mask):
    from scipy.ndimage import label

    return label(mask > 0.5)[1]


@pytest.mark.parametrize("flag", ["--shape", "--thickness", "--separation"])
def test_removed_flag_rejected(monkeypatch, tmp_path, flag):
    _fail(
        monkeypatch,
        "-i",
        _template(tmp_path),
        "--radius",
        "6",
        flag,
        "2",
        "-o",
        str(tmp_path / "out.mrc"),
    )


def test_radius_builds_ellipsoid(monkeypatch, tmp_path):
    out = tmp_path / "out.mrc"
    _run(monkeypatch, "-i", _template(tmp_path), "--radius", "6", "-o", str(out))

    mask = Density.from_file(str(out)).data
    assert mask.shape == (32, 32, 32)
    assert mask[16, 16, 16] == 1.0
    assert mask[0, 0, 0] == 0.0


def test_tube_mask_builds_from_radius_and_height(monkeypatch, tmp_path):
    out = tmp_path / "out.mrc"
    _run(
        monkeypatch,
        "-i",
        _template(tmp_path),
        "--outer-radius",
        "8",
        "--height",
        "12",
        "--symmetry-axis",
        "0",
        "-o",
        str(out),
    )
    mask = Density.from_file(str(out)).data
    assert mask[16, 16, 16] == 1.0
    assert mask[2, 16, 16] == 0.0


def test_auto_envelope_covers_particle(monkeypatch, tmp_path):
    mask = _mask(
        monkeypatch, tmp_path, _template(tmp_path, noise=0.0), "--auto", "envelope"
    )
    assert mask[16, 16, 16] == 1.0
    assert mask[0, 0, 0] == 0.0


def test_lowpass_changes_auto_envelope(monkeypatch, tmp_path):
    template = _template(tmp_path)
    argv = ("--auto", "envelope", "--threshold", "0.4")

    raw = _mask(monkeypatch, tmp_path, template, *argv)
    filtered = _mask(monkeypatch, tmp_path, template, *argv, "--lowpass", "6")

    assert not np.array_equal(raw, filtered)


@pytest.mark.parametrize(
    "argv, extend, soft_edge_width",
    [
        pytest.param((), 3, 2, id="defaults"),
        pytest.param(("--extend", "4", "--soft-edge-width", "0"), 2, 0, id="given"),
    ],
)
def test_auto_margin_is_voxels_by_default_and_angstrom_when_given(
    monkeypatch, tmp_path, argv, extend, soft_edge_width
):
    template = _template(tmp_path, noise=0.0, spacing=2.0)
    mask = _mask(monkeypatch, tmp_path, template, "--auto", "envelope", *argv)
    expected = create_mask(
        "envelope",
        data=Density.from_file(template).data,
        extend=extend,
        soft_edge_width=soft_edge_width,
    )
    np.testing.assert_allclose(mask, expected, atol=1e-2)


def test_auto_sign_handles_negative_density(monkeypatch, tmp_path):
    bright = _template(tmp_path, noise=0.0)
    dark = _template(tmp_path, noise=0.0, scale=-1.0)
    argv = ("--auto", "envelope")

    expected = _mask(monkeypatch, tmp_path, bright, *argv)
    detected = _mask(monkeypatch, tmp_path, dark, *argv)
    forced = _mask(monkeypatch, tmp_path, dark, *argv, "--sign", "positive")

    np.testing.assert_array_equal(detected, expected)
    assert not np.array_equal(forced, expected)


def test_auto_threshold_uses_signed_density(monkeypatch, tmp_path):
    hard = ("--auto", "envelope", "--extend", "0", "--soft-edge-width", "0")
    bright = _mask(
        monkeypatch, tmp_path, _template(tmp_path, noise=0.0), *hard, "--threshold=0.5"
    )
    dark = _mask(
        monkeypatch,
        tmp_path,
        _template(tmp_path, noise=0.0, scale=-1.0),
        *hard,
        "--threshold=-0.5",
    )

    np.testing.assert_array_equal(bright, _blobs(((16, 16, 16), 5.0)) >= 0.5)
    np.testing.assert_array_equal(dark, bright)


def test_auto_sphere_encloses_largest_component(monkeypatch, tmp_path):
    template = tmp_path / "two_blobs.mrc"
    Density(_blobs(((17, 15, 16), 5.0), ((4, 4, 4), 2.5))).to_file(str(template))
    hard = ("--threshold", "0.5", "--extend", "0", "--soft-edge-width", "0")

    envelope = _mask(monkeypatch, tmp_path, str(template), "--auto", "envelope", *hard)
    sphere = _mask(monkeypatch, tmp_path, str(template), "--auto", "sphere", *hard)

    assert _components(envelope) == 1
    assert envelope[4, 4, 4] == 0.0
    assert np.all(sphere >= envelope)
    assert sphere[4, 4, 4] == 0.0
    inner = sphere[1:, 1:, 1:]
    np.testing.assert_array_equal(inner, inner[::-1, ::-1, ::-1])
    radius = np.linalg.norm(np.argwhere(sphere) - 16, axis=1).max()
    assert radius == np.linalg.norm(np.argwhere(envelope) - 16, axis=1).max()


@pytest.mark.parametrize(
    "argv, warnings",
    [
        pytest.param(("--radius", "1.5"), 1, id="tiny"),
        pytest.param(("--auto", "sphere"), 0, id="auto"),
    ],
)
def test_mask_warns_when_it_excludes_most_density(
    monkeypatch, tmp_path, caplog, argv, warnings
):
    with caplog.at_level(logging.WARNING, logger="tme.mask"):
        _mask(monkeypatch, tmp_path, _template(tmp_path, noise=0.0), *argv)
    assert sum(r.levelno == logging.WARNING for r in caplog.records) == warnings


@pytest.mark.parametrize(
    "flag", [("--lowpass", "40"), ("--threshold", "1"), ("--sign", "negative")]
)
def test_geometric_mask_rejects_auto_flags(monkeypatch, tmp_path, flag):
    _fail(
        monkeypatch,
        "-i",
        _template(tmp_path),
        "--radius",
        "6",
        *flag,
        "-o",
        str(tmp_path / "o.mrc"),
    )


@pytest.mark.parametrize("flag", ["--inner-radius", "--height"])
def test_ellipsoid_rejects_tube_flags(monkeypatch, tmp_path, flag):
    _fail(
        monkeypatch,
        "-i",
        _template(tmp_path),
        "--radius",
        "6",
        flag,
        "4",
        "-o",
        str(tmp_path / "out.mrc"),
    )


def test_auto_mask_rejects_center(monkeypatch, tmp_path):
    _fail(
        monkeypatch,
        "-i",
        _template(tmp_path),
        "--auto",
        "envelope",
        "--center",
        "16,16,16",
        "-o",
        str(tmp_path / "out.mrc"),
    )


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--radius", "6", "--auto", "sphere"], id="two-mask-types"),
        pytest.param([], id="no-mask-type"),
        pytest.param(["--radius", "6", "8", "10"], id="sweep"),
        pytest.param(["--auto", "envelope", "--lowpass", "20:60:20"], id="range"),
    ],
)
def test_one_mask_per_run_is_enforced(monkeypatch, tmp_path, argv):
    _fail(
        monkeypatch,
        "-i",
        _template(tmp_path),
        *argv,
        "-o",
        str(tmp_path / "out.mrc"),
    )


def test_tube_requires_height(monkeypatch, tmp_path):
    _fail(
        monkeypatch,
        "-i",
        _template(tmp_path),
        "--outer-radius",
        "8",
        "-o",
        str(tmp_path / "out.mrc"),
    )


def test_empty_mask_rejected(tmp_path, monkeypatch):
    output = tmp_path / "mask.mrc"
    _fail(
        monkeypatch,
        "-i",
        _template(tmp_path),
        "--auto",
        "envelope",
        "--threshold",
        "100",
        "-o",
        str(output),
    )
    assert not output.exists()


def _built(monkeypatch, tmp_path, spacing, *argv):
    template, out = tmp_path / "sampled.mrc", tmp_path / "out.mrc"
    data = np.zeros((32, 32, 32), dtype=np.float32)
    Density(data, spacing=spacing).to_file(str(template))
    _run(monkeypatch, "-i", str(template), *argv, "-o", str(out))
    return Density.from_file(str(out)).data


def test_lengths_are_in_angstrom(monkeypatch, tmp_path):
    mask = _built(
        monkeypatch,
        tmp_path,
        (2.0,) * 3,
        *("--radius", "10", "--soft-edge-width", "4", "--extend", "2"),
    )
    expected = create_mask(
        "ellipsoid",
        shape=(32,) * 3,
        center=(16, 16, 16),
        radius=5,
        soft_edge_width=2,
        extend=1,
    )
    np.testing.assert_allclose(mask, expected, atol=1e-2)


def test_tube_lengths_are_in_angstrom(monkeypatch, tmp_path):
    mask = _built(
        monkeypatch,
        tmp_path,
        (2.0,) * 3,
        *("--outer-radius", "10", "--inner-radius", "4", "--height", "20"),
        *("--symmetry-axis", "0"),
    )
    expected = create_mask(
        "tube",
        shape=(32,) * 3,
        center=(16, 16, 16),
        symmetry_axis=0,
        outer_radius=5,
        inner_radius=2,
        height=10,
    )
    np.testing.assert_allclose(mask, expected, atol=1e-2)


def test_ellipsoid_radius_converts_per_axis(monkeypatch, tmp_path):
    mask = _built(monkeypatch, tmp_path, (2.0, 2.0, 3.0), "--radius", "8,8,12")
    expected = create_mask("ellipsoid", shape=(32,) * 3, center=(16, 16, 16), radius=4)
    np.testing.assert_allclose(mask, expected, atol=1e-2)


def test_center_stays_in_voxels(monkeypatch, tmp_path):
    mask = _built(
        monkeypatch, tmp_path, (2.0,) * 3, "--radius", "4", "--center", "10,10,10"
    )
    assert mask[10, 10, 10] == 1.0
    assert mask[16, 16, 16] == 0.0


def test_mask_is_a_top_level_command(tmp_path, pytme):
    argv = ("-i", _template(tmp_path), "--radius", "6", "-o", "out.mrc")

    assert pytme("mask", *argv, cwd=tmp_path).returncode == 0
    assert (tmp_path / "out.mrc").exists()


def test_utils_mask_moved(tmp_path, pytme):
    argv = ("-i", _template(tmp_path), "--radius", "6", "-o", "out.mrc")

    assert pytme("utils", "mask", *argv, cwd=tmp_path).returncode == 1
    assert not (tmp_path / "out.mrc").exists()
