"""
Tests for score discovery without jax and lazy singleton resolution.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import subprocess
import sys
import textwrap

import pytest

from tme.core.registry import SCORES


def test_score_discovery_skips_jax():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys
                from tme.core.registry import SCORES

                assert "FLC" in SCORES
                assert "unknown" not in SCORES
                assert SCORES.get("unknown") is None

                from tme.cli import match, refine
                match.get_parser()
                refine.get_parser()
                assert "jax" not in sys.modules
                assert "tme.core.scores" not in sys.modules

                SCORES["FLC"]
                assert "jax" in sys.modules
                """
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", SCORES)
def test_score_registry_singletons(name: str):
    assert SCORES[name] is SCORES[name]


def test_unknown_score_raises_key_error():
    with pytest.raises(KeyError):
        SCORES["unknown"]
