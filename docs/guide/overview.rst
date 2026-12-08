Workflow overview
=================

A typical workflow generates a template with ``pytme template`` and its
mask with ``pytme mask``, searches
for it with ``pytme match``, extracts peaks with ``pytme pick``, and
optionally refines the resulting poses locally with ``pytme refine``.
Together with ``pytme batch`` and the utility functions of
``pytme utils`` outlined later, these form the basis of the command
line interface.

.. list-table:: Commands available in pytme
   :header-rows: 1
   :widths: 25 75

   * - Command
     - Purpose
   * - ``pytme template``
     - Create templates from densities or atomic models.
   * - ``pytme mask``
     - Create geometric or threshold-based template masks.
   * - ``pytme match``
     - Search translations and rotations.
   * - ``pytme pick``
     - Extract particle poses from search results.
   * - ``pytme refine``
     - Optimize starting poses locally.
   * - ``pytme batch``
     - Batch and cluster execution of match, pick or refine jobs.
   * - ``pytme utils``
     - Prepare inputs and export/process results.

Every command has ``--help``; :doc:`../cli` contains the live option
reference.


Devices and memory
------------------

``pytme match`` and ``pytme refine`` accept ``--devices``. The default,
``auto``, uses all visible GPUs or the available CPU cores. Use ``gpu:2``
for two GPUs, ``gpu-indices:0,2`` for specific GPUs, or ``cpu:16`` for
16 CPU cores. ``JAX_NUM_CPU_DEVICES`` changes how CPU cores map to
devices, see :ref:`environment-variables`.

Both commands plan computation within a memory budget, divided among
the selected devices. ``--memory-scaling`` controls this budget and
defaults to 0.85. On GPU, scaling applies to the memory pool that XLA
reserves on each card. ``XLA_PYTHON_CLIENT_MEM_FRACTION`` sets the size
of that pool, and pytme sets it to 0.9 unless it is already set, so the
default budget is about 76% of GPU memory. On CPU there is no such pool,
and pytme applies ``--memory-scaling`` directly to host RAM.

.. _choose-a-score:

Choose a score
--------------

``pytme match`` and ``pytme refine`` take a ``--score`` parameter to
select a given similarity metric. Scores differ in normalization and mask
handling, so thresholds do not transfer freely between them. An overview is
presented below.

.. list-table:: Scoring functions
   :header-rows: 1
   :widths: 25 25 15 35

   * - Score
     - Template mask
     - Target mask
     - Typical use
   * - ``FLCSphericalMask``
     - **+** Spherical, fixed
     - −
     - Globular particle picking (default)
   * - ``FLC``
     - **+** Any shape, rotated
     - −
     - Membrane proteins, asymmetric particles
   * - ``MCC``
     - **+** Any shape, rotated
     - **+**
     - Partial-overlap fitting

**+** means supported; **−** means the score ignores that mask. Fixed masks
do not rotate with the particle. We typically use ``FLCSphericalMask``
and ``FLC`` for particle picking in cryo-ET. ``MCC`` is primarily useful for
fitting atomic structures into averaged maps.


Choose a peak caller
--------------------

``pytme pick`` extracts particle poses from scores computed by
``pytme match``. Each pose combines a peak's position with its matching
template rotation. Use ``--peak-caller`` to choose how peaks are
identified; the diagrams below illustrate the available methods.

.. tab-set::

   .. tab-item:: PeakCallerMaximumFilter

      The default method uses a maximum-filter window sized by
      ``--exclusion-radius`` to find local maxima. It filters candidates by
      score, distance from the map boundary, and separation from already
      accepted peaks.

      .. figure:: ../_static/reference/analyzer/peak_caller_maximum_filter_process.webp
         :width: 100%

   .. tab-item:: PeakCallerRecursiveMasking

      This method repeatedly selects the strongest peak and masks its
      neighborhood using the winning template rotation. It uses the mask
      from matching by default. Set ``--template-mask`` to use a different
      mask for picking.

      .. figure:: ../_static/reference/analyzer/peak_caller_recursive_masking_process.webp
         :width: 100%

We typically use ``PeakCallerMaximumFilter``, and
``PeakCallerRecursiveMasking`` when an isotropic ``--exclusion-radius`` does
not fit the particle, as for elongated or closely packed membrane
proteins.


pytme utils
-----------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Subcommand
     - Purpose
   * - ``pytme utils average``
     - Create a simple average from picks.
   * - ``pytme utils mesh``
     - Build a surface mesh from a segmentation.
   * - ``pytme utils align``
     - Place a template into its target using given poses.
   * - ``pytme utils export``
     - Convert output of ``pytme match`` to MRC/CSV.
   * - ``pytme utils check-wedge``
     - Check the tilt geometry against the tomogram.
