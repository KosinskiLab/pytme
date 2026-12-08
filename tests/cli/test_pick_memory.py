"""
Tests for the memory behaviour of ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import numpy as np
import pytest

from tme.cli import pick


@pytest.mark.skipif(
    jax.default_backend() != "cpu", reason="shares host memory on CPU only"
)
def test_peak_caller_receives_score_volume_without_copy():
    shape = (6, 7, 8)
    size = int(np.prod(shape))
    # XLA's CPU backend can alias a contiguous, 64-byte-aligned array.
    storage = np.empty(size + 16, dtype=np.float32)
    start = (-storage.ctypes.data % 64) // storage.itemsize
    scores = storage[start : start + size].reshape(shape)
    np.random.default_rng(0).random(shape, dtype=np.float32, out=scores)
    volume = pick._device_volume(scores)
    assert volume.shape == (1, *scores.shape)
    assert volume.unsafe_buffer_pointer() == scores.ctypes.data
