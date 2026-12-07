"""
Tests for loading a template as a density or an atomic model.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import numpy as np
import pytest

from tme.cli import _common as cli
from tme.io import Density, Structure

STRUCTURE = str(Path(__file__).parents[1] / "data" / "Structures" / "5khe.pdb")


def test_template_spacing_changes_box():
    coarse, _ = cli.load_template(STRUCTURE, (4.0,) * 3)
    fine, _ = cli.load_template(STRUCTURE, (2.0,) * 3)
    assert all(f > c for f, c in zip(fine.shape, coarse.shape))


def test_template_reads_structure_once(monkeypatch):
    calls = []
    original = Structure.from_file.__func__

    def counting(cls, filename, **kwargs):
        calls.append(filename)
        return original(cls, filename, **kwargs)

    monkeypatch.setattr(Structure, "from_file", classmethod(counting))
    cli.load_template(STRUCTURE, (4.0,) * 3)
    assert len(calls) == 1


def test_missing_mask_path_returns_none():
    d = Density(np.ones((8, 8, 8)))
    assert cli.load_mask(d, None) is None


def test_mask_rejects_shape_mismatch(tmp_path):
    path = tmp_path / "m.mrc"
    Density(np.ones((4, 4, 4), dtype=np.float32)).to_file(str(path))
    with pytest.raises(ValueError):
        cli.load_mask(Density(np.ones((8, 8, 8))), str(path))


@pytest.mark.parametrize("bad", ["missing", "directory"])
def test_unreadable_path_skips_structure_fallback(tmp_path, bad):
    path = str(tmp_path / "nope.mrc") if bad == "missing" else str(tmp_path)

    with pytest.raises(OSError) as raised:
        cli.load_template(path, (2.0,) * 3)
    assert raised.value.errno is not None


@pytest.mark.parametrize(
    "score, template_mask, target_mask, expected",
    [
        ("FLC", False, False, (None, None)),
        ("FLC", True, False, ("provided", None)),
        ("MCC", True, True, ("provided", "provided")),
        ("FLC", True, True, ("provided", "provided, ignored by score")),
    ],
)
def test_mask_states_report_score_usage(score, template_mask, target_mask, expected):
    assert cli.mask_states(score, template_mask, target_mask) == expected


@pytest.mark.parametrize(
    ("shape", "limit"), [((17, 13, 12), 1.4), ((17, 13, 12), 2), ((30, 13, 12), 1.2)]
)
def test_fourier_crop_keeps_template_anchor(shape, limit):
    grid = np.indices(shape) - np.array([n // 2 for n in shape]).reshape(3, 1, 1, 1)
    data = np.exp(-np.square(grid).sum(axis=0) / 8).astype(np.float32)
    template = Density(data, spacing=2.0)
    ratio = cli.crop_ratio(limit)
    factor = float(ratio)

    cropped, mask = cli.fourier_crop_template(template, data, ratio)

    anchor = tuple(n // 2 for n in cropped.shape)
    assert np.allclose(cropped.center_of_mass(), anchor, atol=0.1)
    assert np.allclose(Density(mask).center_of_mass(), anchor, atol=0.1)
    assert mask.shape == cropped.shape
    assert 1 < factor <= limit
    assert np.allclose(cropped.spacing, 2.0 * factor)
    assert float(cli.crop_ratio(factor)) == factor


@pytest.mark.parametrize("shape", [(40, 33, 21), (37, 37, 37)])
def test_fourier_crop_keeps_target_origin_and_one_rate(shape):
    position = np.array([20, 14, 9])
    grid = np.indices(shape) - position.reshape(3, 1, 1, 1)
    data = np.exp(-np.square(grid).sum(axis=0) / 18).astype(np.float32)
    target = Density(data, origin=(3.0, 5.0, 7.0), spacing=2.0)
    ratio = cli.crop_ratio(1.7)
    factor = float(ratio)

    cropped, mask = cli.fourier_crop(target, data, ratio)

    assert cropped.origin == target.origin
    assert np.allclose(cropped.spacing, 2.0 * factor)
    assert cropped.shape == tuple(-(-n * 3 // 5) for n in shape)
    assert mask.shape == cropped.shape
    assert np.allclose(cropped.center_of_mass(), position / factor, atol=0.1)
    assert np.allclose(Density(mask).center_of_mass(), position / factor, atol=0.1)
