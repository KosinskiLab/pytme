Conventions
===========


.. _tilt-and-ctf-metadata:

Tilt and CTF metadata
---------------------

With ``--tilt-file``, you can model how a tomographic tilt series was
acquired, including the missing wedge, exposure weighting, and CTF effects.
When the metadata for one acquisition spans multiple files, pass them
together and pytme will merge them.

The tabs below show which files to pass to ``--tilt-file`` for each tool.

.. tab-set::
   :sync-group: tilt-format

   .. tab-item:: Warp, M

      The tilt series ``.xml`` file contains all the metadata pytme needs.

      .. code-block:: xml

         <TiltSeries AreAnglesInverted="False">
           <Angles>-60.0 -57.0 ...</Angles>
           <Dose>0.0 3.0 ...</Dose>
           <AxisAngle>85.3 85.3 ...</AxisAngle>
           <GridCTF>...</GridCTF>
         </TiltSeries>

      The per-tilt values are shown on one line here for clarity;
      Warp writes one per line.

   .. tab-item:: AreTomo3

      You can use ``<name>_TLT.txt``, ``<name>_CTF.txt``, and ``<name>.aln``.
      pytme assumes the tomogram was written with ``-FlipVol 2``. See
      :ref:`reconstruction-axis-conventions` for other ``-FlipVol`` settings.

      ``<name>_TLT.txt`` lists each tilt angle, its acquisition index and
      its exposure. pytme adds the exposures in acquisition order.

      .. code-block:: text

             0.00     1      3.00
             3.00     2      3.00
            -3.00     3      3.00


      ``<name>_CTF.txt`` provides CTF values. pytme ignores ``dfHand``
      because AreTomo3 rotates the tilt axis by 180 degrees as needed
      to keep defocus handedness consistent. When using
      ``-TiltAxis <angle>``, omit the trailing ``-1`` so AreTomo3 can
      still make this correction.

      .. code-block:: text

         # Columns: #1 micrograph number; #2 defocus1 [Angstroms]; ...
         1  30000.00  29500.00  45.00  0.0000  0.1500  5.0000   -1


      ``<name>.aln`` gives the tilt axis angle in its ``ROT`` column.
      Without this file, pytme averages the two defocus values and cannot
      model astigmatism.

      .. code-block:: text

         # AreTomo Alignment / Priims bprmMn
         # RawSize = 4096 4096 41
         # SEC     ROT       GMAG      TX       TY    SMEAN   SFIT  SCALE  BASE    TILT
             0  85.2000   1.00000   1.234    5.678     1.00   1.00   1.00  0.00  -60.00
             1  85.3000   1.00000   2.345    6.789     1.00   1.00   1.00  0.00  -57.00

      Do not ask me about the header.

   .. tab-item:: RELION

      Pass the per-series ``.star`` file from
      ``tilt_series_metadata/tilt_series/``. After AlignTiltSeries runs,
      pytme reads the tilt angles from ``_rlnTomoYTilt`` and the tilt axis
      angles from ``_rlnTomoZRot``. Before then, it uses the nominal angles.
      pytme reverses the sign of RELION tilt angles on import, so the
      geometry follows the projection matrices RELION writes.
      The mean of ``_rlnTomoXTilt`` gives the level angle.

      .. code-block:: text

         data_TS_01

         loop_
         _rlnTomoNominalStageTiltAngle
         _rlnTomoNominalTiltAxisAngle
         _rlnMicrographPreExposure
         _rlnDefocusU
         _rlnDefocusV
         _rlnDefocusAngle
         _rlnTomoXTilt
         _rlnTomoYTilt
         _rlnTomoZRot
         0.00100  85.0  0.0  39424.76  38845.81   55.76  0.0   9.02  85.267
         3.00113  85.0  3.0  39158.60  38873.54  -82.99  0.0  12.02  85.276


      Nominal and aligned tilt angles can differ by the specimen pretilt.

      This file does not give voltage, spherical aberration or amplitude
      contrast. If the defaults are wrong, set ``--acceleration-voltage``,
      ``--spherical-aberration`` and ``--amplitude-contrast``
      in ``pytme match/refine``.

   .. tab-item:: CTFFIND

      Pass the CTFFIND results file (e.g., ``diagnostic_output.txt``) and
      a separate tilt-angle file (see Custom format).

      If CTFFIND5 ran with ``--determine-tilt``, pytme uses the tilt axis
      angle to model astigmatism. It deliberately ignores CTFFIND5's tilt
      angle estimates because the missing wedge should reflect the angles
      used to reconstruct the tomogram.

      .. code-block:: text

         # Output from CTFFind version 5.0.2, run on ...
         # Columns: #1 - micrograph number; #2 - defocus 1 [Angstroms]; ...
         1  30000  29500  45  0  0.10  5  85.2  -60  1500


   .. tab-item:: IMOD

      Use Ctfplotter's ``<name>.defocus`` with one fit per view for tilt
      angles and CTF values. Each row must start and end at the same view.
      pytme reverses the sign of IMOD tilt angles on import because it
      assumes the tomogram was finished with
      ``trimvol -rx`` or ``clip rotx`` (the default in etomo and TOMOMAN).
      See :ref:`reconstruction-axis-conventions` for other IMOD orientations.

      pytme assumes Ctfplotter ran without ``-invert`` on the aligned stack
      with the tilt axis vertical. If you fitted astigmatism per view on
      the raw stack, read the rotations with ``xf2rotmagstr <name>.xf``
      and add each view's signed rotation to its astigmatism angle in the
      ``.defocus`` file, using the same units.

      .. code-block:: text

         1  0 0. 0. 0  3
          1     1    -43.01    -43.01    3423    3292    -57.0
          2     2    -40.01    -40.01    3518    3391    -49.0


      For tilt angles alone, pass ``<name>.tlt`` instead. It lists one
      tilt angle per line.

      .. code-block:: text

         -43.01
         -40.01

      For exposure weighting with either file, supply exposure metadata separately.

   .. tab-item:: STOPGAP

      Pass a wedgelist for one tomogram. Only ``_tilt_angle`` is required.
      If you include ``_tomo_num``, use the same tomogram number on every
      row. Defocus is in microns, spherical aberration is in millimetres,
      and ``_exposure`` is the accumulated exposure.

      .. code-block:: text

         data_stopgap_wedgelist

         loop_
         _tilt_angle
         _exposure
         _defocus1
         _defocus2
         _astig_ang
         _pshift
         _voltage
         _cs
         _amp_contrast
         -60.0  0.0  3.10  2.90  30.0  0.0  300.0  2.7  0.07
         -57.0  3.0  3.20  3.00  30.0  0.0  300.0  2.7  0.07


      Use ``_defocus`` for a single defocus value, or ``_defocus1`` and
      ``_defocus2`` for astigmatic defocus. pytme averages the latter and
      ignores ``_astig_ang``, because the wedgelist has no tilt axis angle.
      Consequently, this format does not support astigmatic CTF models.

      pytme ignores ``_pixelsize``, ``_tomo_x``, ``_tomo_y``,
      ``_tomo_z`` and ``_z_shift``.

   .. tab-item:: Custom
      :name: custom-tilt-format
      :sync: custom

      Use a whitespace-separated table with a ``# fields:`` header naming
      its columns. ``angle`` is required. Use only the column names listed
      below. For fields marked *Series*, use the same value on every row.

      .. code-block:: text

         # fields: angle exposure defocus defocus_delta astigmatism_angle axis_angle
         -60.00  0.0  30000.0  250.0  45.0  85.2
         -57.00  3.0  30500.0  250.0  45.0  85.2

      .. list-table::
         :header-rows: 1
         :widths: 30 12 12 46

         * - Name
           - Unit
           - Applies to
           - Meaning
         * - ``angle``
           - degrees
           - Tilt
           - Tilt angle.
         * - ``exposure``
           - e/Å²
           - Tilt
           - Exposure accumulated before this tilt, zero for the first
             acquired.
         * - ``use_tilt``
           - 0 or 1
           - Tilt
           - Whether the tilt is used at all.
         * - ``defocus``, ``defocus_delta``
           - Å
           - Tilt
           - Mean of the astigmatic pair and half their difference, underfocus
             positive.
         * - ``astigmatism_angle``, ``phase_shift``
           - degrees
           - Tilt
           - Astigmatism direction and phase shift.
         * - ``axis_angle``
           - degrees
           - Tilt
           - Tilt axis angle; enables astigmatism modeling.
         * - ``defocus_handedness``
           - +1 or -1
           - Series
           - Sign relating a position along the beam to its defocus.
         * - ``level_x``, ``level_y``
           - degrees
           - Series
           - Stage leveling about the sweep axis and the tilt axis.
         * - ``acceleration_voltage``
           - kV
           - Series
           - 300 where no file states one.
         * - ``spherical_aberration``
           - mm
           - Series
           - Spherical aberration, 2.7 where no file states one.
         * - ``amplitude_contrast``
           - fraction
           - Series
           - 0.07 where no file states one.


.. _beam-axis:

.. _reconstruction-axis-conventions:

Reconstruction conventions
--------------------------

``--wedge-axes`` takes two array axes in order. The first is the beam
axis. The second is the direction the beam sweeps as the specimen tilts.
The remaining axis is the tilt axis. The default ``2,0`` means the beam
runs along z, sweeps along x, and the specimen tilts about y.

The default works with Warp, RELION 5, IMOD tomograms finished with
``trimvol -rx`` or ``clip rotx``, and AreTomo3 tomograms reconstructed with
``-FlipVol 2``.

For the following reconstructions, adjust the matching option or
reorient the tomogram before matching.

.. list-table::
   :header-rows: 1

   * - Reconstruction
     - What to do
   * - AreTomo3 ``-FlipVol 0`` (AreTomo3 default)
     - Use ``--wedge-axes 1,0``.
   * - AreTomo3 ``-FlipVol 1``
     - Run ``clip flipz``, then use ``--wedge-axes 2,0``.
   * - IMOD ``_full.rec``
     - Run ``clip rotx``, then use ``--wedge-axes 2,0``.
   * - IMOD after ``trimvol -yz`` or ``clip flipyz``
     - Run ``clip flipyz`` to undo the flip, then ``clip rotx``.
       Use ``--wedge-axes 2,0``.

``pytme utils check-wedge -m tomogram.mrc --tilt-file ts.defocus`` checks
the tilt geometry against the tomogram.


.. _coordinate-convention:

Coordinates and rotations
-------------------------

pytme uses array axes ``(x, y, z)`` for 3D density data. MRC files are
usually stored in ``(z, y, x)`` order. On import they are thus transposed
to the expected format by :meth:`Density.from_file <tme.io.density.Density.from_file>`.
The physical position in the global reference frame per-axis is assumed as

.. code-block:: none

    origin + voxel_position * spacing

Both come from the MRC header, ``origin`` and ``voxel_size``, and where
``origin`` is zero while ``nxstart``, ``nystart`` and ``nzstart`` are
not, the latter times the spacing is used instead. TIFF and PNG
files are not transposed.

Rotation helpers :func:`~tme.rotations.euler_to_matrix` and
:func:`~tme.rotations.euler_from_matrix` use intrinsic ZYZ Euler angles
in **degrees** by default. Core matching uses rotation matrices.

pytme uses pull rotation matrices. A matrix ``R`` maps output coordinates
back to the input, so input points move by ``R.T`` about the rotation center.
The :meth:`Density.rigid_transform <tme.io.density.Density.rigid_transform>`
and :meth:`Structure.rigid_transform <tme.io.structure.Structure.rigid_transform>`
methods rotate about a center ``c`` and then translate by ``t``, moving
a point ``x`` to
``R.T @ (x - c) + c + t``. ``c`` is voxel ``shape // 2`` for
:class:`~tme.io.density.Density`, as in matching, and the center of mass
for :class:`~tme.io.structure.Structure`.
The translation is in voxels for :class:`~tme.io.density.Density` and
in Å for :class:`~tme.io.structure.Structure`.

:class:`~tme.io.structure.Structure` reads mmCIF chains and residue numbers
from the author fields, as ChimeraX does.

The template reference axis is the z unit vector ``(0, 0, 1)``. This
applies to all conventions that relate to symmetry or orientation. Peak
positions refer to the template anchor (``template_shape // 2``), i.e., the
position the center of the template array needs to be moved to in order to
obtain a given score. Templates are also rotated about the anchor, as in
RELION and Warp, for odd and even boxes alike.


STAR files
----------

STAR files store particle positions and orientations in ``data_particles``.
``pytme`` supports RELION 4 style voxel coordinates and RELION 5 style
physical coordinates in Å relative to the target center
(see :class:`tme.io.PoseTable <tme.io.pose_table.PoseTable>`).

``pytme`` includes two additional particle columns.

* ``_pytmeScore``: the peak score used to select the particle.
* ``_rlnClassNumber``: the source matching run when results from several
  runs are combined, counting from 1.

The ``data_pytme`` block records the target's origin, size and spacing,
so the coordinate reference is stored with the particles. The recorded
grid lets pytme place picks on a cropped or resampled target when both
grids have accurate origins in the same physical coordinate system.
The block follows ``data_particles`` for compatibility with tools that
read the first block.

All other blocks are preserved when reading and writing STAR files.

Matching results
----------------

``pytme match`` writes an HDF5_ file. By default, it stores the best score
and the winning rotation index at each position, with ``-inf`` and ``-1``
at unsearched positions. Read these files with
:func:`tme.io.deserialize <tme.io.serialize.deserialize>` and write them
with :func:`tme.io.serialize <tme.io.serialize.serialize>`.

.. _HDF5: https://support.hdfgroup.org/documentation/hdf5/latest/_intro_h_d_f5.html

``pytme utils export`` writes files for viewing.

* ``_scores.mrc`` stores the scores, with zero at unsearched positions.
* ``_angles.mrc`` stores the winning rotation indices.
* ``_angles.csv`` maps those indices to intrinsic ZYZ Euler angles in
  degrees.

Use ``--scores-only`` to export just ``_scores.mrc``.
