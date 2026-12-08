"""
Sphinx directive rendering CLI help from the checkout.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import subprocess
import sys
from pathlib import Path

from docutils import nodes
from sphinx.util.docutils import SphinxDirective


class CliHelp(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True

    def run(self):
        root = Path(self.env.srcdir).parent
        for source in (root / "tme").rglob("*.py"):
            self.env.note_dependency(str(source))
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tme.cli.main",
                *self.arguments[0].split(),
                "--help",
            ],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        )
        block = nodes.literal_block(result.stdout, result.stdout)
        block["language"] = "text"
        return [block]


def setup(app):
    app.add_directive("cli-help", CliHelp)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
