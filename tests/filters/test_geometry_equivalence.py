"""
Tests for the tilt geometry the filters require.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.io.tilts import TiltGeometry


def test_filters_require_geometry():
    from tme import filters

    cases = (
        (filters.Wedge, {}),
        (filters.WedgeReconstructed, {}),
        (filters.CTF, dict(defocus=30000.0)),
        (filters.BandPass, dict(lowpass=20.0)),
        (filters.ReconstructFromTilt, {}),
    )
    for cls, init in cases:
        with pytest.raises(ValueError):
            cls(**init)(shape=(24, 32, 16), data=np.zeros((5, 24, 32)))


def test_sweep_axis_is_the_third_axis():
    for tilt, beam, sweep in (("y", "z", 0), ("z", "y", 0), ("x", "z", 1)):
        geom = TiltGeometry([0.0], tilt_axis=tilt, beam=beam)
        assert geom.sweep_axis == sweep
