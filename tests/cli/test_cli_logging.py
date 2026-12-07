"""
Tests for ``setup_logging``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging
import subprocess
import sys

from tme.cli import _common as cli


def test_repeated_logging_setup_deduplicates_warnings():
    script = "\n".join(
        [
            "import logging, warnings",
            "from tme.cli._common import setup_logging",
            "setup_logging()",
            "setup_logging()",
            "logging.getLogger('tme.test').warning('logger warning')",
            "warnings.warn('Python warning', UserWarning)",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert result.stderr.count("logger warning") == 1
    assert result.stderr.count("Python warning") == 1


def test_setup_logging_preserves_warning_capture(caplog):
    cli.setup_logging()

    with caplog.at_level(logging.WARNING, logger="tme"):
        logging.getLogger("tme.test").warning("reaches caplog")
    assert "reaches caplog" in caplog.text
