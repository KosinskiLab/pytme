Contributing
============

Reporting an issue
------------------

We welcome feedback, bug reports, and feature requests on
`GitHub Issues <https://github.com/KosinskiLab/pytme/issues>`_. You can also
ask questions or get help using pytme there.

For bug reports, include the output of ``pytme --version``, the command you
ran, the traceback and a small reproducer where possible.

Working on the code
-------------------

See :doc:`guide/build-with-pytme` for the package layout and API examples,
and :doc:`guide/conventions` for coordinate and metadata conventions.

From a repository checkout, install the development tools and run checks.

.. code-block:: bash

   python -m pip install -e ".[test]" ruff
   python -m pytest
   ruff check .
   ruff format --check .

For GPU support, see :doc:`guide/installation`.

Tests follow the package layout under ``tests/``; pass a file or directory
to pytest to run a subset. Include regression tests for fixes and reference
comparisons with explicit tolerances for numerical changes.

Use ``python -m pytest -m "not slow"`` for a shorter CI run. Plain
``python -m pytest`` includes the slow checks, and ``python -m pytest -m slow``
runs those checks on their own.

Code contributions are welcome through
`GitHub pull requests <https://github.com/KosinskiLab/pytme/pulls>`_.
Describe your changes and the checks you ran, and update affected docs.
