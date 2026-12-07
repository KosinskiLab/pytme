Pick ribosomes
==============

*A classic.*

.. figure:: ../_static/examples/picking/overview.webp
   :width: 100%

   Left to right, a slice through the denoised tomogram, template matching
   scores, and the picked ribosomes.


Data acquisition
----------------

This example uses tomogram 2 from
`EMPIAR-11830 <https://www.ebi.ac.uk/empiar/EMPIAR-11830/>`_, a FIB-milled
*C. reinhardtii* cell at 7.84 Å voxel spacing. As a template, we use the
80S ribosome map `EMD-51847 <https://www.ebi.ac.uk/emdb/EMD-51847>`_.

.. code-block:: bash

   BASE=https://ftp.ebi.ac.uk/empiar/world_availability/11830/data
   RUN=01122021_BrnoKrios_arctis_lam1_pos4
   EMDB=https://ftp.ebi.ac.uk/pub/databases/emdb/structures

   wget "$BASE/ctf3d_bin4/2.rec"  # 1.0 GB reconstruction
   wget "$BASE/chlamy_visual_proteomics/$RUN/ctffind4/ctfphaseflip_ctffind4.txt"  # tilt angles and CTF
   wget "$EMDB/EMD-51847/map/emd_51847.map.gz"


pytme's defaults work with reconstructions from Warp, RELION 5, AreTomo3
``-FlipVol 2`` and IMOD after ``trimvol -rx`` or ``clip rotx`` (as used here).
For others, see
:ref:`reconstruction conventions <reconstruction-axis-conventions>`.
Here, the CTF is in IMOD's ctfphaseflip format, which also states the tilt
angles. See :ref:`tilt and CTF metadata formats <tilt-and-ctf-metadata>`
for which files to pass to ``--tilt-file`` for other tools.


Prepare the inputs
------------------

Resample the detailed subtomogram average to the voxel size of the
reconstruction and create a spherical mask for template matching.

.. code-block:: bash

   pytme template -i emd_51847.map.gz --spacing 7.84 \
        --box-size 80 --invert-contrast -o template.mrc

   pytme mask -i template.mrc --radius 156.8 \
        --soft-edge-width 23.52 -o template_mask.mrc

The template is inverted to match the dark contrast of this
reconstruction. Template handedness can be flipped using ``--mirror``.

For the sake of this tutorial, we crop a 300 x 300 x 300 voxel subset
from the tomogram so it runs quickly on a laptop.

.. skip-test

.. code-block:: python

   from tme.io import Density

   tomogram = Density.from_file("2.rec")
   subset = tomogram.adjust_box(
       (slice(150, 450), slice(150, 450), slice(100, 400))
   )
   subset.to_file("tomo2_subset.mrc")


Search the tomogram
-------------------

We lowpass filter the template to 40 Å, removing detail the tomogram
does not resolve, and weight it by the tilt-angle, wedge, and the
phase-flipped CTF from the tilt file.

.. code-block:: bash

   pytme match \
        -m tomo2_subset.mrc -i template.mrc -I template_mask.mrc \
        --particle-diameter 300 --lowpass 40 \
        --tilt-file ctfphaseflip_ctffind4.txt \
        --tilt-weighting angle \
        --output scores.hdf5

.. figure:: ../_static/quickstart/scores_baseline.webp
   :width: 100%
   :alt: A tomogram slice beside its template matching scores, peaks on the
      ribosome positions.

   A 13-slice slab at z = 85. The left panel shows a denoised cryoCARE
   volume for visualization. Matching used the CTF-corrected ``2.rec``
   reconstruction; the right panel shows its score slice.

Here, we use ``--particle-diameter`` to determine required angular
sampling for the given ``--lowpass`` as RELION does. Alternatively, you
can specify the nominal angular increment using ``--angular-sampling``.
If your template of interest has symmetry about its z-axis, you can pass
the respective group to ``--symmetry`` to reduce the search to relevant
rotations from this set.

The default score, ``FLCSphericalMask``, assumes a spherical template mask
like the one created above. For masks of any other shape, use ``-s FLC``,
which rotates the mask with the template at some extra cost.

.. tip::

    To inspect the score volume in an external viewer such as IMOD or
    ChimeraX, export it as MRC.

    .. code-block:: bash

       pytme utils export -i scores.hdf5 --scores-only -o tomo2_subset


.. _tuning-the-search:

Tuning the search
-----------------

The following tabs show additional ways to adjust matching. All panels
display the same slice for visual comparison with the baseline above.

.. tab-set::

   .. tab-item:: Background correction

      Score a phase-scrambled template alongside the original (an approach
      introduced in STOPGAP) to reduce background contamination. This can
      help particularly near high-contrast structures such as membranes and
      can also be useful in the cytosol.

      .. figure:: ../_static/quickstart/scores_background.webp
         :width: 100%
         :alt: Scores with background correction next to the tomogram.

      .. code-block:: bash

         pytme match \
             -m tomo2_subset.mrc -i template.mrc -I template_mask.mrc \
             --particle-diameter 300 --lowpass 40 \
             --tilt-file ctfphaseflip_ctffind4.txt \
             --tilt-weighting angle \
             --background-correction phase-scrambling \
             --output scores_snr.hdf5


   .. tab-item:: Exposure weighting

      Weight each tilt by its accumulated exposure to model radiation damage.
      Use this when per-tilt exposure information is available.

      .. figure:: ../_static/quickstart/scores_exposure.webp
         :width: 100%
         :alt: Scores with exposure weighting next to the tomogram.

      The ``--tilt-file`` used above has no exposure values, so we require
      additional metadata.

      .. code-block:: bash

         TL=$BASE/chlamy_visual_proteomics/$RUN/metadata/tomolist
         wget "$TL/collected_tilts.star" "$TL/removed_tilts.star" "$TL/dose.star"

      We can use these metadata to create a file with tilt angle and
      accumulated exposure.

      .. skip-test

      .. code-block:: python

         import numpy as np
         from tme.io import TiltSeries

         def column(path):
             rows = [x.split()[0] for x in open(path) if x.strip()]
             return np.array(
                 [float(x) for x in rows if x.lstrip("-")[0].isdigit()]
             )

         collected = column("collected_tilts.star")
         removed = column("removed_tilts.star")
         dose = column("dose.star")

         kept = ~np.isin(np.round(collected, 2), np.round(removed, 2))
         order = np.argsort(collected[kept])

         # dose.star includes each tilt's own exposure, pytme wants the exposure before it.
         exposure = (dose - dose.min())[kept][order]

         # The angles the reconstruction used, so the two files agree.
         angles = TiltSeries.from_file("ctfphaseflip_ctffind4.txt").geometry.angles

         np.savetxt(
             "tilts.txt",
             np.column_stack([angles, exposure]),
             fmt=["%.2f", "%.4f"],
             header="fields: angle exposure",
         )

      We pass both files to ``--tilt-file``. pytme takes the CTF from the
      first and the exposure from the second, pairing their rows in order,
      and ``--tilt-weighting relion`` then weights each tilt by its exposure.

      .. code-block:: bash

         pytme match \
             -m tomo2_subset.mrc -i template.mrc -I template_mask.mrc \
             --particle-diameter 300 --lowpass 40 \
             --tilt-file ctfphaseflip_ctffind4.txt tilts.txt \
             --tilt-weighting relion \
             --output scores_dose.hdf5


   .. tab-item:: Spectral whitening

      Spectral whitening reweights the target and template by the target's
      radial power spectrum. This works well when that spectrum is a good
      estimate of the background, which needs enough empty volume. In a
      crowded tomogram like the cutout below, the spectrum also contains
      particle signal, and whitening can remove some of it.

      .. figure:: ../_static/quickstart/scores_whitened.webp
         :width: 100%
         :alt: Scores with spectral whitening next to the tomogram.

      .. code-block:: bash

         pytme match \
             -m tomo2_subset.mrc -i template.mrc -I template_mask.mrc \
             --particle-diameter 300 --lowpass 40 --whiten-spectrum \
             --tilt-file ctfphaseflip_ctffind4.txt \
             --tilt-weighting angle \
             --output scores_whitened.hdf5


Pick particles
--------------

We identify candidate ribosome positions by finding local maxima in the
score map.

.. code-block:: bash

    pytme pick \
        --input scores.hdf5 --exclusion-radius 156.8 \
        --n-false-positives 10 --output particles.star

``--exclusion-radius`` controls the minimum distance between particles and
should be set to roughly the particle radius. Picks near boundaries are
typically unreliable and can be excluded using ``--mask-edges`` (or
``--edge-distance`` if you want a specific cutoff). We skip it
for the subset.

.. tip::

    ``--output-format relion5`` returns RELION 5 style coordinates.


.. _compare-against-the-deposited-positions:

Compare with deposited picks
----------------------------

For an optional comparison, download the deposited ribosome positions
for this tomogram from EMPIAR-11756.

.. code-block:: bash

   PICKS=https://ftp.ebi.ac.uk/empiar/world_availability/11756/data/tomoman_minimal_project
   wget "$PICKS/01122021_BrnoKrios_arctis_lam1_pos4/metadata/particles/rln_ribosome_bin1_tomo_2.star"

The deposited coordinates are in unbinned voxels. Divide them by four to
match the reconstruction's voxel spacing, then subtract the crop offset.

.. skip-test

.. code-block:: python

    import numpy as np
    from tme.io import PoseTable

    deposited = PoseTable.from_file("rln_ribosome_bin1_tomo_2.star").translations
    deposited = deposited / 4 - np.array([150, 150, 100])
    inside = deposited[np.all((deposited >= 0) & (deposited < 300), axis=1)]

    ours = PoseTable.from_file("particles.star").translations
    distance = np.linalg.norm(ours[:, None] - inside[None], axis=2)
    print(f"{(distance.min(axis=1) < 10).sum()} of {len(ours)} picks lie within")
    print(f"10 voxels of one of {len(inside)} deposited positions")
    print(f"{(distance.min(axis=0) < 10).sum()} deposited positions recovered")

Running the same picking on each search shown gives the values below for
the full tomogram, with the subset in parentheses. On the full tomogram,
each search covers all of ``2.rec``, is picked with
``--edge-distance 156.8`` and is compared against all 451 deposited
positions.

.. list-table::
   :header-rows: 1
   :widths: 34 16 16 17 17

   * - Run
     - Picks
     - Recovered
     - Recall
     - Precision
   * - Default
     - 863 (148)
     - 444 (81)
     - 0.98 (0.93)
     - 0.51 (0.55)
   * - Spectral whitening
     - 911 (142)
     - 447 (80)
     - 0.99 (0.92)
     - 0.49 (0.56)
   * - Background correction
     - 870 (151)
     - 446 (81)
     - 0.99 (0.93)
     - 0.51 (0.54)
   * - Exposure weighting
     - 866 (148)
     - 444 (81)
     - 0.98 (0.93)
     - 0.51 (0.55)

Recall is the more trustworthy column in this comparison. The deposited
positions came from subtomogram averaging and classification, they are
neither guaranteed exhaustive nor independent. Therefore, a pick without
a deposited neighbor is not necessarily wrong.


.. _restrict-the-search-to-a-region:

Search within a region
----------------------

Prior knowledge of where particles can occur, such as a segmentation of
the cytosol or of the lamella, can be used to restrict the search space.

In ``pytme match``, ``--search-mask`` speeds up matching by scheduling boxes
around the mask. All voxels in scheduled boxes may be scored, including holes
in the mask. ``--n-false-positives`` estimates its cutoff from the scored
region. That region usually holds more signal, so the cutoff tends to be
stricter, and a larger value may be needed.

.. code-block:: bash

   pytme match \
       -m tomo2_subset.mrc -i template.mrc -I template_mask.mrc \
       --particle-diameter 300 --lowpass 40 \
       --tilt-file ctfphaseflip_ctffind4.txt \
       --tilt-weighting angle \
       --search-mask cytosol.mrc \
       --output scores_masked.hdf5

In ``pytme pick``, the mask determines where peaks are called.

.. code-block:: bash

   pytme pick --input scores.hdf5 \
       --search-mask cytosol.mrc --exclusion-radius 156.8 \
       --n-false-positives 10 --output particles_region.star


Refine the selected poses
-------------------------

Refinement is optional. ``pytme match`` evaluates a discrete grid of
rotations at voxel precision, while ``pytme refine`` optimizes each
pose locally against the target, yielding sub-voxel translations and
orientations between grid points.

.. code-block:: bash

   pytme refine -m tomo2_subset.mrc -i template.mrc -I template_mask.mrc \
       --poses particles.star --search-radius 20 --lowpass 40 \
       --tilt-file ctfphaseflip_ctffind4.txt \
       --tilt-weighting angle \
       -o particles_refined.star

``--search-radius`` is a per-axis translation budget in Å, chosen from
the expected error in the initial picks.

Once the single-tomogram workflow is satisfactory, scale it using
:doc:`cluster`.
