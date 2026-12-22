"""
Runs the commands of one ``pytme batch`` job in a single process.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging
import shlex
import sys

logger = logging.getLogger("tme.batch")


def main():
    from .main import main as pytme

    failed = False
    with open(sys.argv[1]) as lines:
        for line in lines:
            try:
                pytme(shlex.split(line))
            except SystemExit as error:
                failed |= bool(error.code)
            except Exception:
                logger.exception(f"pytme {line.strip()} failed.")
                failed = True

    sys.exit(int(failed))


if __name__ == "__main__":
    main()
