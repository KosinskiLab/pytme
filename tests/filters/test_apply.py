"""
Tests for stacking filter chains per particle.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme.filters.apply import evaluate_filter, stacked_filter
from tme.filters.compose import ComposableFilter, Compose
from tme.filters.ctf import CTF
from tme.filters.reconstruction import ReconstructFromTilt
from tme.io.tilts import TiltGeometry

SHAPE = (16, 16, 16)


def _ctf_chain():
    geometry = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    return Compose(
        [
            CTF(
                defocus=tuple(np.full(5, 30000.0)),
                spacing=5.0,
                geometry=geometry,
                correction_mode="phase-flip",
            ),
            ReconstructFromTilt(geometry=geometry),
        ]
    )


def test_chain_vmap_traces():
    geometry = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    chain = Compose(
        [
            CTF(
                defocus=tuple(np.full(5, 30000.0)),
                defocus_delta=tuple(np.full(5, 500.0)),
                astigmatism_angle=0.3,
                spacing=5.0,
                geometry=geometry,
                correction_mode="raw",
            ),
            ReconstructFromTilt(geometry=geometry),
        ]
    )
    positions = np.array([[3.0, -2.0, -6.0], [0.0, 1.0, 5.0]])

    batched = jax.jit(
        jax.vmap(lambda p: evaluate_filter(chain, SHAPE, centered_position=p))
    )(jnp.asarray(positions))

    for index, position in enumerate(positions):
        one = evaluate_filter(chain, SHAPE, centered_position=position)
        assert np.allclose(np.asarray(batched[index]), np.asarray(one), atol=1e-5)


def test_chain_rows_use_particle_arguments():
    chain = _ctf_chain()
    positions = np.array([[0.0, 0.0, -6.0], [0.0, 0.0, 0.0], [0.0, 0.0, 6.0]])

    stack = stacked_filter(chain, SHAPE)({"centered_position": positions})

    assert stack.shape == (3, 16, 16, 9)
    for index, position in enumerate(positions):
        one = evaluate_filter(chain, SHAPE, centered_position=position)
        assert np.allclose(np.asarray(stack[index]), np.asarray(one), atol=1e-6)


def test_particle_height_changes_filter():
    chain = _ctf_chain()
    positions = np.array([[0.0, 0.0, -6.0], [0.0, 0.0, 6.0]])

    stack = np.asarray(stacked_filter(chain, SHAPE)({"centered_position": positions}))

    assert not np.allclose(stack[0], stack[1])


def test_identical_arguments_match_shared_filter():
    chain = _ctf_chain()
    positions = np.zeros((4, 3))

    stack = np.asarray(stacked_filter(chain, SHAPE)({"centered_position": positions}))
    shared = np.asarray(evaluate_filter(chain, SHAPE, centered_position=positions[0]))

    assert all(np.array_equal(row, stack[0]) for row in stack)
    assert np.allclose(stack[0], shared, atol=1e-6)


@dataclass
class _Scaled(ComposableFilter):
    free_fields: ClassVar[tuple[str, ...]] = ("gain",)

    gain: float = 1.0

    def _evaluate(self, shape, params, **kwargs) -> dict:
        gain = params.get("gain", self.gain)
        return {"data": np.full(shape, float(gain), np.float32), "shape": shape}


def test_nontraceable_filter_evaluated_per_particle(caplog):
    chain = Compose([_Scaled()])
    gain = np.array([2.0, 5.0])

    with caplog.at_level("WARNING", logger="tme.filters.apply"):
        stack = np.asarray(
            stacked_filter(chain, SHAPE)({"params": {0: {"gain": gain}}})
        )

    assert sum(r.levelname == "WARNING" for r in caplog.records) == 1
    assert not np.allclose(stack[0], stack[1])
    for index in range(2):
        one = evaluate_filter(chain, SHAPE, params={0: {"gain": gain[index]}})
        assert np.allclose(stack[index], np.asarray(one))


def test_undeclared_filter_param_rejected():
    with pytest.raises(ValueError):
        Compose([_Scaled()])(shape=SHAPE, params={0: {"offset": 1.0}})


def test_empty_chain_is_identity():
    assert evaluate_filter(Compose([]), (8, 8, 8)) is None


def test_bare_filter_rejected():
    from tme.filters import BandPassReconstructed

    with pytest.raises(TypeError):
        evaluate_filter(BandPassReconstructed(lowpass=10.0), (8, 8, 8))


def test_stages_no_particle_changes_are_evaluated_while_tracing(monkeypatch):
    import tme.filters.reconstruction as reconstruction
    from tme.filters.wedge import WedgeReconstructed

    geometry = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    chain = Compose(
        [
            *_ctf_chain().transforms,
            WedgeReconstructed(geometry=geometry, weight_type="angle"),
        ]
    )

    staged = []
    insert = reconstruction._insert

    def spy(*args):
        out = insert(*args)
        staged.append(isinstance(out, jax.core.Tracer))
        return out

    monkeypatch.setattr(reconstruction, "_insert", spy)
    positions = np.array([[0.0, 0.0, -6.0], [0.0, 0.0, 6.0]])
    stack = stacked_filter(chain, SHAPE)({"centered_position": positions})

    assert sorted(staged) == [False, True]
    for index, position in enumerate(positions):
        one = evaluate_filter(chain, SHAPE, centered_position=position)
        assert np.allclose(np.asarray(stack[index]), np.asarray(one), atol=1e-6)
