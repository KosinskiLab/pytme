Constrained matching
====================

*Not every pose needs a score.*

Constrained matching integrates geometric priors to restrict the search to
plausible poses. Such priors can describe any macromolecular arrangement.
Here we outline two approaches to specify such priors from membrane
segmentations. For details on the method, see our
`bioRxiv preprint <https://doi.org/10.1101/2025.06.10.658890>`_.


.. figure:: ../_static/examples/constrained/overview.webp
   :width: 100%

   The same slice, searched without and with constraints. Unconstrained,
   the membrane itself scores highest. Constrained, the search peaks on
   the glycoproteins.


Data acquisition
----------------

This example uses a tomogram of influenza A virus
simulated with `MEPSi <https://doi.org/10.1016/j.jsb.2022.107921>`_
at 6.8 Å voxel spacing.

.. code-block:: bash

   wget -O iav_example.zip https://oc.embl.de/index.php/s/KhbLe0Y1JI61ct8/download && unzip iav_example.zip

The downloaded directory should contain these files (maybe more).

.. code-block:: text

   iav_example/
     tomogram_solvated_ctf_noise.mrc      # Simulated tomogram, phase flipped
     segmentation_clean.mrc               # Cleaned segmentation
     tilt_metadata.txt                    # Tilt angles and defocus

     templates/
       ha.pdb                             # HA atomic structure
       na.pdb                             # NA atomic structure

     seed_points/
       surface_mesh.obj                   # Membrane mesh
       SeedingPoints_40_80.star           # Positions and orientations


Constraint specification
------------------------

``pytme match`` supports two principal ways to specify ``--constraints``.

**Seed points** (STAR) specify constraints from discrete positions and
orientations. **Triangular meshes** (OBJ, PLY, or STL) specify constraints
from continuous surfaces. Both can represent a membrane. A mesh accounts
for how the membrane normal varies continuously between seed points, giving
strictly more accurate orientation constraints in those regions.

We used `Mosaic <https://github.com/KosinskiLab/mosaic>`_ to turn a membrane
segmentation into a mesh and seed points. The video walks through both steps.
Many other groups have built great tools for membrane segmentation, meshing,
and seed placement. If you use one of them, make sure your mesh coordinates
are in Å and your STAR file follows the Euler angle convention in
:doc:`conventions`.

.. raw:: html

   <iframe class="tutorial-video" src="https://www.youtube-nocookie.com/embed/Qb_qzMMBjSI"
     title="Mosaic: preparing membrane surfaces and seed points for constrained matching"
     loading="lazy" allowfullscreen></iframe>

As a fallback, ``pytme utils mesh`` can generate a mesh directly from a
segmentation.

.. code-block:: bash

   pytme utils mesh -i segmentation_clean.mrc -o surface_mesh.obj

The mesh encloses the segmented volume, allowing matches on both sides of
the membrane. This is fine for most applications. For finer control, tools
such as Mosaic can create a single surface with normals oriented toward
the intended side.


Prepare templates and mask
--------------------------

We use the z-axis as our reference when we constrain orientations. Add
``--align-axis 2`` when you prepare HA and NA to line them up with that axis.

.. code-block:: bash

   pytme template -i templates/ha.pdb -o templates/ha_aligned.mrc \
       --spacing 6.8 --box-size 60 --align-axis 2 --invert-contrast

   pytme template -i templates/na.pdb -o templates/na_aligned.mrc \
       --spacing 6.8 --box-size 60 --align-axis 2 --invert-contrast

Take a look at both templates in your preferred volume viewer. Their
membrane anchors should point toward negative z (0, 0, -1) and their
ectodomains toward positive z. For instance in ChimeraX.

.. code-block:: text

   open templates/ha_aligned.mrc
   volume scale #1 factor -1
   volume #2 style surface level 60 originIndex 30,30,30
   shape cylinder radius 2.5 height 90 center 115,0,-15 color goldenrod
   shape cone radius 7 height 22 center 115,0,41 color goldenrod
   turn x -90

.. figure:: ../_static/examples/constrained/templates.webp
   :width: 75%
   :align: center

   HA (left) and NA (right) after alignment;
   z-axis in golden pointing towards positive z.

If either template points the other way, rerun ``pytme template``
with ``--flip-axis``.

.. tip::

   To choose a different principal axis, use ``--align-eigenvector``
   (0, 1, or 2). If your initial average includes membrane density, use
   ``--contour-level`` to limit which density is used for alignment.

A cylindrical mask covers the density of both proteins and reduces
contributions from membrane and neighboring glycoproteins.

.. code-block:: bash

   pytme mask -i templates/ha_aligned.mrc \
       --outer-radius 68 --height 251.6 --center 30,30,23.5 \
       --symmetry-axis 2 -o templates/protein_mask.mrc


Search with seed points
-----------------------

The main difference to a regular run is that we have to specify
constraints via ``--constraints``. Here, seed points are about
40 Å apart and sit 80 Å off the membrane, near the expected
centers of the glycoproteins.

.. code-block:: bash

   pytme match \
       -m tomogram_solvated_ctf_noise.mrc \
       -i templates/ha_aligned.mrc -I templates/protein_mask.mrc \
       --score FLC --angular-sampling 10 \
       --constraints seed_points/SeedingPoints_40_80.star \
       --constraints-cone 20 --search-radius 40.8,40.8,68 \
       --tilt-file tilt_metadata.txt \
       -o results/ha_seeds.hdf5

   pytme match \
       -m tomogram_solvated_ctf_noise.mrc \
       -i templates/na_aligned.mrc -I templates/protein_mask.mrc \
       --score FLC --angular-sampling 10 \
       --constraints seed_points/SeedingPoints_40_80.star \
       --constraints-cone 20 --search-radius 40.8,40.8,68 \
       --tilt-file tilt_metadata.txt \
       -o results/na_seeds.hdf5

At each seed, ``--constraints-cone`` sets the angular tolerance around the
seed normal. ``--search-radius`` defines a search ellipsoid around the seed
in its local frame, with z along the normal. Choose the radius along the
membrane based on the seed spacing so neighboring ellipsoids overlap and
cover positions between seeds.


Search with a mesh
------------------

Mesh inputs work much the same way but require the ``mesh`` extra
(see :doc:`installation`).

.. code-block:: bash

   pytme match \
       -m tomogram_solvated_ctf_noise.mrc \
       -i templates/ha_aligned.mrc -I templates/protein_mask.mrc \
       --score FLC --angular-sampling 10 \
       --constraints seed_points/surface_mesh.obj \
       --constraints-cone 20 --search-radius 68 \
       --normal-offset 68 \
       --tilt-file tilt_metadata.txt \
       -o results/ha_mesh.hdf5

``--search-radius`` sets how far from the membrane a match can be.
``--normal-offset`` shifts the surface used to measure that distance, here
68 Å outward toward the glycoproteins.

By default, ``pytme`` determines inside and outside from the mesh geometry,
assuming a closed surface. If your mesh carries vertex normals in your
preferred orientation, pass ``--trust-vertex-normals`` to use them instead.


Pick the two proteins
---------------------

``PeakCallerRecursiveMasking`` rotates the matching mask to each accepted
pose and excludes peaks within that mask. This lets the exclusion region
follow the shape of the glycoprotein and preserve close neighbors along the
membrane. Use ``--template-mask`` to supply a different mask.

.. code-block:: bash

   pytme pick \
       --input results/ha_seeds.hdf5 results/na_seeds.hdf5 \
       --peak-caller PeakCallerRecursiveMasking \
       --n-peaks 475 --output poses/picks_masked.star

This writes ``poses/picks_masked.star``. ``_rlnClassNumber``
identifies the input template in the order supplied, counting from 1.
``--n-peaks`` is chosen based on the expected (known here) particle number.

.. figure:: ../_static/examples/constrained/picks_overview.webp
   :width: 100%

   HA scores, NA scores, and the backmapped picks HA in red and NA in blue.


Beyond this example
-------------------

Search mode
~~~~~~~~~~~

With ``--constraints`` and no ``--search-mask``, the default is to score the
whole tomogram and keep matches that satisfy the constraints. Use
``--search-mode local`` to speed up matching by scoring boxes near the seeds
or mesh. ``pytme pick`` then uses score statistics from those boxes, so you
may need a larger ``--n-fp``.

Mesh modes
~~~~~~~~~~

``--mesh-mode`` decides how a mesh surface is turned into
constraints. ``outward`` and ``inward`` set the direction the normals
point, while ``outside_only`` and ``inside_only`` additionally restrict
which side of the surface is searched at all. ``natural`` points normals
away from the surface on both sides.

.. figure:: ../_static/examples/constrained/mesh_modes.webp
   :width: 100%

   Cross section through a closed surface. Shaded is the searched band,
   arrows are the normal each seed carries.

The default ``outward`` suits proteins on the outside of a compartment,
such as the glycoproteins here. ``inside_only`` is the counterpart for
lumenal proteins, and it halves the searched volume as a side effect.

Local refinement
~~~~~~~~~~~~~~~~

For local refinement, split the picks by template class and refine each
subset against the template it came from with ``pytme refine``.
