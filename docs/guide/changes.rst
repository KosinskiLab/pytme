Changes in version 1.0
======================

Version 1.0 is a JAX native rewrite of the previous multi-backend engine.
That makes it easier to use and to develop new features. The overall
workflow remains unchanged, but there have been specific adaptations to
individual tools that are listed below.


pytme match
-----------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - 0.3.4
     - 1.0
   * - ``--backend``
     - Removed.
   * - ``--gpu-indices``, ``--processes``
     - ``--devices``, written as ``gpu-indices:0,2`` or ``cpu:4``.
   * - ``--memory``
     - takes the meaning of ``--memory-scaling``, a fraction of GPU
       allocator capacity (host RAM on CPU) rather than an absolute figure.
   * - ``--centering``
     - Removed. Atomic models are centered on conversion. Center a density
       with ``pytme template``.
   * - ``--invert-cone``, ``--cone-sampling``, ``--cone-angle``, ``--cone-axis``,
       ``--axis-angle``, ``--axis-sampling``, ``--axis-symmetry``
     - Removed. Use ``--angular-sampling`` and ``--symmetry`` for rotation
       sampling, or ``--constraints`` with ``--constraints-cone`` for
       per-position angular constraints.
   * - ``--orientations``, ``--orientations-cone``, ``--orientations-mode``
     - ``--constraints``, ``--constraints-cone``, ``--mesh-mode``.
       The old spellings still work and warn.
   * - ``--angular-sampling``
     - Same meaning, but is now an upper bound on the angular error, which is slightly stricter (more rotations) than in previous versions.
   * - ``--no-flip-phase``
     - Removed. Use ``--ctf-correction raw``, the default being ``phase-flip``.
   * - ``--no-filter-target``
     - Removed.
   * - ``--pass-format``
     - Removed. ``--lowpass`` and ``--highpass`` take resolutions in Å.
   * - ``--tilt-angles``, ``--ctf-file``
     - ``--tilt-file``, taking both files at once. A single file
       stating angles and defocus now builds the wedge and the CTF,
       where ``--tilt-angles`` alone built only the wedge. Opt out with
       ``--ctf-correction none``.
   * - ``--spherical-aberration``
     - In mm, as in tilt files, instead of Å.
   * - ``--orientations-scaling``
     - ``--coordinate-scale``, which multiplies the seed coordinates where the
       old flag divided them. STAR files written by pytme are rescaled
       automatically.
   * - ``--orientations-uncertainty``, ``--orientations-offset``
     - ``--search-radius``, ``--normal-offset``, in Å. The old spellings
       still work in voxels and warn.
   * - ``--reconstruction-filter``
     - Removed. ``--reconstruction-weighting`` selects how overlapping tilts
       are combined.
   * - ``--reconstruction-interpolation-order``
     - Removed. Tilt filters use trilinear Fourier insertion.
   * - ``--score CC``, ``--score NCC``, ``--score CAM``
     - Gone. Use ``FLCSphericalMask``.
   * - ``--score LCC``
     - Gone. Use ``FLCSphericalMask`` with ``--laplace``.
   * - ``--scheduling-mask``
     - ``--search-mask``. The old spelling still works but warns.
   * - ``--sampling-rate``
     - ``--spacing``. The old spelling still works but warns.
   * - ``--output`` defaulting to ``output.pickle``
     - Results are HDF5 and default to the target name, so ``tomo2.mrc``
       gives ``tomo2.hdf5``.
   * - ``--use-memmap``
     - Removed. Intermediate results are not kept in host memory.
   * - ``--temp-directory``
     - Removed.
   * - SerialEM ``.mdoc`` and GCTF ``.star`` files
     - No longer read.

Previous result files are no longer read or written.
Results are HDF5 datasets stored in blocks of 128 voxels per axis.
Constrained matching also compresses them with LZF to save storage.


pytme pick
----------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - 0.3.4
     - 1.0
   * - ``pytme postprocess``
     - Was renamed to ``pytme pick``.
   * - ``--target-mask``, ``-M``
     - ``--search-mask``, as in ``pytme match``, where ``--target-mask`` is
       the MCC mask of the target. The old spellings still work and warn.
   * - ``--num-peaks``
     - ``--n-peaks``, like ``--n-false-positives``. The old spelling still
       works and warns.
   * - ``--input-files``, ``--background-files``
     - ``-i``, ``--input`` and ``-b``, ``--background-file``. The old
       spellings still work and warn.
   * - ``--orientations``
     - Gone. Rerun ``pytme pick`` on the match result with new thresholds or
       another ``--output-format`` instead.
   * - ``--output-format orientations``
     - Only ``relion4`` or ``relion5``.
   * - ``--output-format alignment``
     - ``pytme utils align``.
   * - ``--output-format extraction``
     - ``pytme utils average``.
   * - ``--output-prefix``
     - ``--output``, ``-o`` now take the complete STAR filename, including
       ``.star``. The old spelling is a deprecated alias with the
       same semantics.
   * - ``--output-format pickle``, ``--output-format hdf5``
     - Gone. Picking only writes STAR files using ``relion4``
       or ``relion5`` conventions.
   * - ``_rlnClassNumber`` of ``-1``
     - ``1``, as RELION numbers classes from 1. The column still names the
       input a peak came from when several are combined.
   * - ``--snr``
     - Gone.
   * - ``--use-memmap``
     - Gone.
   * - ``--peak-caller PeakCallerScipy``
     - Gone. Use ``PeakCallerMaximumFilter``.
   * - ``--no-stats``
     - Removed.
   * - ``--min-distance``, ``--min-boundary-distance``
     - ``--exclusion-radius``, ``--edge-distance``, in Å.
       ``--exclusion-radius`` defaults to the distance from the template
       center to the nearest edge of its mask instead of 5 voxels. The old
       spellings still work in voxels and warn.

pytme batch
-----------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - 0.3.4
     - 1.0
   * - ``pytme batch matching``
     - ``pytme batch match``, with the forwarded options after ``--``.
   * - ``pytme batch analysis``
     - ``pytme batch pick``, likewise.
   * - ``--quiet``
     - Removed.
   * - Output directories ``matching_results`` and ``analysis_results``
     - ``match``, ``pick`` and ``refine``, named after the tool.
   * - ``--tomograms`` and ``--tomo-list``
     - ``--targets`` and ``--datasets``, since match and refine take any
       target. The old spellings still work and warn.
   * - ``--metadata``
     - ``--tilt-files``, one glob pattern per kind of file. Every file
       whose key matches a tomogram reaches that job's ``--tilt-file``.
   * - ``--masks``
     - ``--target-masks`` for ``--target-mask`` and ``--search-masks`` for
       ``--search-mask``.
   * - Files paired by name similarity
     - Files pair on what the ``*`` of their pattern
       captures, so every pattern has to name the tilt series,
       ``--targets 'tomo/rec_*_bin?.mrc'``. An invocation that used to pair
       on similar names no longer pairs.

Use ``--constraints`` with ``pytme batch match`` and ``--poses`` with
``pytme batch refine`` to pair files with targets. Batch glob options
require these spellings. Arguments after ``--`` follow the child
command's rules.


pytme template and pytme utils
------------------------------

The old spellings in this table still work and warn.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - 0.3.4
     - 1.0
   * - ``pytme template -m``, ``--data``
     - ``-i``, ``--input``, as in the other utilities.
   * - ``pytme template --sampling-rate``, ``--input-sampling-rate``
     - ``--spacing``, ``--input-spacing``.
   * - ``pytme utils average --tomograms``
     - ``--targets``, as in ``pytme batch``. ``-t`` is unchanged.
   * - ``pytme utils average --scale``
     - ``--coordinate-scale``.

These were removed without an alias.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - 0.3.4
     - 1.0
   * - ``pytme utils mask --shape``
     - Removed. The mask type follows from the flags. Box and membrane masks
       are gone.
   * - ``pytme utils mask --output-prefix``
     - ``-o``, ``--output``.
   * - ``pytme utils average -s``, ``--starfiles``
     - ``--poses``.
   * - ``pytme utils average --pad``
     - Removed.
   * - ``pytme utils mesh --segmentation``
     - ``-i``, ``--input``.
   * - ``pytme utils mesh --thickness``, ``--depth``, ``--deldist``
     - Poisson reconstruction removed. Use a dedicated tool such as Mosaic
       to prepare membrane surfaces with controlled orientation.

``pytme utils average`` always standardizes each particle to zero mean and
unit variance before averaging; ``--normalize`` has been removed. Statistics
exclude padding outside the tomogram. Constant or empty boxes contribute zeros.

``pytme utils mask`` moved to ``pytme mask``, which takes lengths in Å,
except ``--center``, which stays in voxels.

``pytme utils align``, ``pytme utils average`` and ``pytme refine`` take
``--poses`` for STAR pose files. The old ``--orientations`` spelling still
works and warns.


Removed commands
----------------

``pytme gui``, ``pytme utils evaluate`` and ``pytme utils memory``
are not part of 1.0. Masks are built with ``pytme mask`` and
inspected in an external viewer. Matching results are written out
for one with ``pytme utils export``.


Python API
----------

``from tme import Density, Structure, Orientations`` becomes
``from tme.io import Density, Structure, PoseTable``. They have become frozen
dataclasses that no longer modify in place, so
``density.adjust_box(box)`` has to be assigned, for instance.

``sampling_rate`` is now ``spacing``, as an attribute of ``Density`` and as
an argument everywhere else.

``Density`` no longer reads or writes HDF5.

``PoseTable`` lives in ``tme.io.pose_table`` alongside ``Frame`` and reads
and writes STAR. Its ``from_file`` and ``to_file`` no longer take a
``file_format``. It is built
from ``Poses``, or with ``PoseTable.from_arrays(translations, angles)``
from Euler angles. Its ``metadata`` is now ``columns``, which also hold the
former ``scores`` as ``_pytmeScore`` and ``details`` as ``_rlnClassNumber``.
``to_voxels`` and ``to_centered_angstroms`` take a ``Frame`` describing the
target.

Beyond the io classes, treat the API as new. The matching data, backend and
analyzer classes have no direct counterpart. See :doc:`build-with-pytme`
for pointers on development.
