"""
Tests for ``pytme template``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import mrcfile
import numpy as np
import pytest

STRUCTURE = str(Path(__file__).parents[1] / "data" / "Structures" / "5khe.cif")


@pytest.fixture
def blob(tmp_path):
    rng = np.random.default_rng(0)
    grid = np.indices((32, 32, 32)) - 16
    data = np.exp(-(grid**2).sum(axis=0) / 18.0)
    data = data + 0.05 * rng.standard_normal(data.shape)
    path = tmp_path / "in.mrc"
    with mrcfile.new(str(path), overwrite=True) as handle:
        handle.set_data(data.astype(np.float32))
        handle.voxel_size = 2.0
    return path


def _run(pytme, blob, tmp_path, *extra):
    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "out.mrc"
    result = pytme(
        "template",
        "-m",
        str(blob),
        "-o",
        str(out),
        "--spacing",
        "2.0",
        "--box-size",
        "32",
        *extra,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with mrcfile.open(str(out)) as handle:
        return np.asarray(handle.data, dtype=np.float64)


def test_lowpass_attenuates_high_frequencies(blob, tmp_path, pytme):
    unfiltered = _run(pytme, blob, tmp_path / "a", "--lowpass", "0")
    filtered = _run(pytme, blob, tmp_path / "b", "--lowpass", "12")

    def band_power(volume, low, high):
        spectrum = np.abs(np.fft.fftn(volume)) ** 2
        q = np.linalg.norm(
            np.stack(
                np.meshgrid(*[np.fft.fftfreq(n) for n in volume.shape], indexing="ij")
            ),
            axis=0,
        )
        return spectrum[(q >= low) & (q < high)].sum()

    # 12 Angstrom at 2 Angstrom per voxel is a cutoff at 1/6 cycles per voxel.
    assert band_power(filtered, 0.25, 0.5) < 0.05 * band_power(unfiltered, 0.25, 0.5)
    assert band_power(filtered, 0.0, 0.1) == pytest.approx(
        band_power(unfiltered, 0.0, 0.1), rel=0.05
    )
    assert filtered.mean() == pytest.approx(unfiltered.mean(), rel=1e-4)
    assert abs(filtered.mean()) > 1e-3


def test_output_uses_requested_spacing(tmp_path, pytme):
    rng = np.random.default_rng(2)
    source = tmp_path / "in.mrc"
    with mrcfile.new(str(source), overwrite=True) as handle:
        handle.set_data(rng.standard_normal((32, 32, 32)).astype(np.float32))
        handle.voxel_size = 1.0

    out = tmp_path / "out.mrc"
    result = pytme(
        "template",
        "-m",
        str(source),
        "-o",
        str(out),
        "--spacing",
        "2.0",
        "--box-size",
        "16",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with mrcfile.open(str(out)) as handle:
        voxel_size = np.array(handle.voxel_size.tolist())
    assert np.allclose(voxel_size, 2.0)


@pytest.mark.parametrize(
    "voxel, box",
    [
        pytest.param(1.7, 64, id="1.7A"),
        pytest.param(2.0, 64, id="2.0A"),
        pytest.param(2.62, 64, id="2.62A"),
        pytest.param(13.7, 64, id="13.7A"),
        pytest.param(2.0, 119, id="not-a-fast-length"),
    ],
)
def test_output_uses_requested_box(tmp_path, voxel, box, pytme):
    rng = np.random.default_rng(1)
    source = tmp_path / "noisy.mrc"
    with mrcfile.new(str(source), overwrite=True) as handle:
        handle.set_data(rng.standard_normal((37, 41, 59)).astype(np.float32))
        handle.voxel_size = voxel

    out = tmp_path / "out.mrc"
    result = pytme(
        "template",
        "-m",
        str(source),
        "-o",
        str(out),
        "--spacing",
        str(voxel),
        "--box-size",
        str(box),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with mrcfile.open(str(out)) as handle:
        assert handle.data.shape == (box, box, box)


def test_default_box_size_is_fast_length(blob, tmp_path, pytme):
    from tme.core.geometry import next_fast_len

    out = tmp_path / "auto.mrc"
    result = pytme(
        "template",
        "-m",
        str(blob),
        "-o",
        str(out),
        "--spacing",
        "2.0",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with mrcfile.open(str(out)) as handle:
        box = handle.data.shape[0]
    assert box == next_fast_len(box)


def test_default_box_follows_contour_not_input_box(tmp_path, pytme):
    rng = np.random.default_rng(0)
    grid = np.indices((96, 96, 96)) - 48
    data = np.exp(-(grid**2).sum(axis=0) / 18.0) + 0.02 * rng.standard_normal(grid.shape[1:])
    path = tmp_path / "padded.mrc"
    with mrcfile.new(str(path), overwrite=True) as handle:
        handle.set_data(data.astype(np.float32))
        handle.voxel_size = 2.0

    out = tmp_path / "auto.mrc"
    result = pytme(
        "template",
        "-m",
        str(path),
        "-o",
        str(out),
        "--spacing",
        "2.0",
        "--contour-level",
        "0.2",
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with mrcfile.open(str(out)) as handle:
        assert handle.data.shape[0] < 48

@pytest.mark.parametrize("axis", (0, 1, 2))
def test_align_axis_on_a_structure(tmp_path, monkeypatch, axis):
    from tme.io import Density

    out = tmp_path / "aligned.mrc"
    monkeypatch.setattr(
        "sys.argv",
        [
            "template",
            "--input",
            STRUCTURE,
            "--spacing",
            "4.0",
            "--align-axis",
            str(axis),
            "-o",
            str(out),
        ],
    )
    from tme.cli.template import main

    main()

    d = Density.from_file(str(out))
    assert np.allclose(d.spacing, 4.0)
    assert d.data.max() > 0
    ret = d.data

    # 5khe.cif has one principal axis clearly longer than the other two.
    occupied = [
        np.where(ret.max(axis=tuple(i for i in range(3) if i != a)) > 0.1 * ret.max())[
            0
        ]
        for a in range(3)
    ]
    extent = [c[-1] - c[0] for c in occupied]
    assert extent[axis] == max(extent)


def test_align_axis_on_a_density(tmp_path, monkeypatch):
    from tme.io import Density

    data = np.zeros((32, 32, 32), dtype=np.float32)
    data[8:24, 14:18, 14:18] = 1.0
    src = tmp_path / "in.mrc"
    Density(data, spacing=(2.0,) * 3).to_file(str(src))

    out = tmp_path / "aligned.mrc"
    monkeypatch.setattr(
        "sys.argv",
        [
            "template",
            "--input",
            str(src),
            "--spacing",
            "2.0",
            "--align-axis",
            "2",
            "-o",
            str(out),
        ],
    )
    from tme.cli.template import main

    main()

    ret = Density.from_file(str(out)).data
    occupied = [
        np.where(ret.max(axis=tuple(i for i in range(3) if i != a)) > 0.1)[0]
        for a in range(3)
    ]
    extent = [c[-1] - c[0] for c in occupied]
    assert extent[2] > extent[0]


def test_output_directory_created(blob, tmp_path, pytme):
    out = tmp_path / "made" / "up" / "template.mrc"
    result = pytme(
        "template",
        "-m",
        str(blob),
        "-o",
        str(out),
        "--spacing",
        "2.0",
        "--box-size",
        "32",
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert out.is_file()


def test_resampling_preserves_explicit_box_size(blob, tmp_path, pytme):
    out = tmp_path / "out.mrc"
    result = pytme(
        "template",
        *("-m", str(blob), "-o", str(out)),
        *("--spacing", "1.5", "--box-size", "46"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with mrcfile.open(str(out)) as handle:
        assert handle.data.shape == (46, 46, 46)


@pytest.mark.parametrize("box", ["32", "33"])
def test_template_mass_centered_on_anchor(tmp_path, box, pytme):
    grid = np.indices((30, 30, 30)) - np.reshape((11.3, 17.6, 14.2), (3, 1, 1, 1))
    source = tmp_path / "in.mrc"
    with mrcfile.new(str(source), overwrite=True) as handle:
        handle.set_data(np.exp(-(grid**2).sum(axis=0) / 8.0).astype(np.float32))
        handle.voxel_size = 2.0

    out = tmp_path / "out.mrc"
    result = pytme(
        "template",
        *("-m", str(source), "-o", str(out)),
        *("--spacing", "2.0", "--box-size", box, "--lowpass", "0"),
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with mrcfile.open(str(out)) as handle:
        data = np.clip(np.asarray(handle.data, dtype=np.float64), 0, None)
    centre = [(g * data).sum() / data.sum() for g in np.indices(data.shape)]
    np.testing.assert_allclose(centre, [int(box) // 2] * 3, atol=0.05)


def test_mirror_reflects_the_template_along_z(blob, tmp_path, pytme):
    plain = _run(pytme, blob, tmp_path / "plain")
    mirrored = _run(pytme, blob, tmp_path / "mirrored", "--mirror")

    # MRC stores z as the first axis.
    np.testing.assert_allclose(mirrored, np.roll(plain[::-1], 1, axis=0), atol=1e-6)
