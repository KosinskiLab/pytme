Installation
============

We recommend a fresh virtual environment with Python 3.11 or newer.

.. code-block:: bash

   python -m venv pytme
   source pytme/bin/activate   # pytme\Scripts\activate on Windows

Then install the variant matching your hardware.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Hardware
     - Command
   * - NVIDIA GPU on Linux
     - ``pip install 'pytme[cuda13]'``
   * - CPU only
     - ``pip install pytme``

For NVIDIA GPUs older than Turing, such as the V100 or P100, or NVIDIA
drivers older than 580, use ``pip install 'pytme[cuda12]'``. Other
JAX backends, such as AMD GPUs or TPUs, should work but are untested; see
the `JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_.

Test the installation with a quick smoke check.

.. code-block:: bash

   pytme --version

Optional dependencies
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Extra
     - Purpose
   * - ``pip install 'pytme[mesh]'``
     - Mesh preparation and constrained matching using meshes
   * - ``pip install 'pytme[images]'``
     - Reading and writing image formats such as TIFF and PNG
   * - ``pip install 'pytme[docs]'``
     - Building this documentation


Advanced
--------

Extensions
~~~~~~~~~~

pytme uses custom extensions to improve performance. They are compiled
on demand the first time they are needed and cached, so there
is nothing to do in a typical installation. Compilation requires a C++
compiler (overridden with ``CXX``) in ``PATH``, and for GPU the CUDA
wheels (the ``cuda12`` and ``cuda13`` extras install these) or a CUDA
toolkit under ``CUDA_HOME``. Some GPU extensions also need
``nvidia-mathdx``, which both extras install. To install without it, use
``pip install pytme 'jax[cuda13]'``. If an extension cannot be built,
pytme logs a warning and falls back to ``jnp.fft``, which is slower.

For shared installations, modules, and containers, ``pytme-build`` builds
extensions ahead of time. ``pytme-build --check`` checks whether they
are built and loadable.

.. _environment-variables:

Environment variables
~~~~~~~~~~~~~~~~~~~~~

Specific to pytme:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Variable
     - Effect
   * - ``PYTME_CACHE_DIR``
     - Cache for compiled extensions and JAX executables, ``~/.cache/pytme``
       by default. Can be shared between trusted jobs.
   * - ``PYTME_NO_COMPILE``
     - Set to any value to never build extensions on demand and to leave
       JAX's persistent cache off. JAX then compiles every run from scratch.
       Extensions built with ``pytme-build`` are not used either.

pytme builds extensions with ``CXX`` against ``CUDA_HOME`` when the CUDA
Python wheels are absent. Intermediate files go to ``TMPDIR``. If a node's
temporary directory is too small for very large inputs, point it at a larger
disk. Three JAX variables have pytme defaults:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Variable
     - Effect
   * - ``JAX_NUM_CPU_DEVICES``
     - Number of CPU devices JAX emulates to run computations concurrently
       on the shared CPU thread pool. pytme defaults to one per eight
       cores; set this variable to choose a different number.
   * - ``XLA_PYTHON_CLIENT_MEM_FRACTION``
     - Fraction of each GPU that JAX reserves as its memory pool. pytme
       sets it to 0.9 unless it is already set (JAX's own default is
       0.75). Lower it to leave room for other processes on the same card.
   * - ``JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES``
     - Enables extra XLA caches. Disabled by default because the GPU
       autotuning cache can cause problems on network filesystems.
       With (node) local cache, set it to
       ``xla_gpu_per_fusion_autotune_cache_dir`` to shorten GPU
       compilation. Unless you are chasing the last few percent of
       performance, this one is happiest left alone.
