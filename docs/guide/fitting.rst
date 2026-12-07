Fit a structure into a map
==========================

*Or a map into a map.*

Data acquisition
----------------

This example fits `6HMS <https://www.rcsb.org/structure/6HMS>`_, a model
of DNA polymerase D from *Pyrococcus abyssi* bound to DNA, into its
cryo-EM map `EMD-0244 <https://www.ebi.ac.uk/emdb/EMD-0244>`_. The map
has 7.1 Å resolution and 1.36 Å voxel spacing.

.. code-block:: bash

   wget https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-0244/map/emd_0244.map.gz
   wget https://files.rcsb.org/download/6HMS.pdb


The deposited model is already fitted, so we displace it to have something
to recover.

.. skip-test

.. code-block:: python

   from tme.io import Structure
   from tme.rotations import euler_to_matrix, sample_rotations

   structure = Structure.from_file("6HMS.pdb")

   # One rotation the exhaustive search below tests, and one it cannot express.
   rotations, _ = sample_rotations(40, 3)
   grid = rotations[1]
   offgrid = euler_to_matrix((0, 15, 0))

   structure.rigid_transform(
       rotation=(grid @ offgrid).T,
       translation=(-15, 10, 0),
   ).to_file("6HMS_mod.pdb")

The displaced model is 23.7° and 18 Å from the deposited one, an RMSD of
21.9 Å. Only the first of the two rotations lies on the search grid, so
``pytme match`` can recover it and ``pytme refine`` has to recover the rest.


Search exhaustively
-------------------

``pytme match`` searches all poses of the template in the target. It
tests every voxel position and a fixed set of rotations with an angular
spacing of ``-a`` degrees.

.. code-block:: bash

   pytme match -m emd_0244.map.gz -i 6HMS_mod.pdb \
       -a 40 --lowpass 12 --output fit.hdf5

   pytme pick --input fit.hdf5 --n-peaks 1 \
       --mask-edges --output fit.star

   pytme utils align --poses fit.star -i 6HMS_mod.pdb -o matched

This places the model at 8.4 Å RMSD and recovers the on-grid rotation.
The off-grid rotation remains.

.. tip::

    ``-i`` accepts PDB, mmCIF and GRO models as well as densities. Models
    are rasterized at the target's spacing, so the commands are the
    same either way.

For real data, use a smaller ``-a`` to sample orientations more finely,
or let ``--particle-diameter`` set it from particle size and resolution.

Refine the pose
---------------

``pytme refine`` locally optimizes a given pose against the target.
It is not tied to the grid of the exhaustive search, so the result
is typically more precise.

.. code-block:: bash

   pytme refine -m emd_0244.map.gz -i 6HMS_mod.pdb \
       --poses fit.star --search-radius 6.8 --lowpass 12 \
       -o fit_refined.star

   pytme utils align --poses fit_refined.star -i 6HMS_mod.pdb -o fitted

This places the model at about 0.2 Å, closing 14.8° of the remaining 15°.
``pytme utils align`` writes one structure per pose, numbered after the
prefix. Open it with the map to inspect the fit.

.. figure:: ../_static/quickstart/fit_stages.webp
   :width: 100%
   :alt: The atomic model displaced from the density, after the exhaustive
      search, and after refinement.

   The model at each stage, left to right. Displaced by 21.9 Å, whole
   domains lie outside the density. After the search, 8.4 Å, inside the
   envelope but misoriented. After refinement, about 0.2 Å.


Refine without a search
-----------------------

Refinement also works without a prior search. Omit ``--poses``,
and the starting pose is the unrotated template at the position given by
the files' origins. As in the polishing case above, that lands at
about 0.2 Å. However, with a large search radius and no prior search,
refinement may get stuck in a wrong local maximum.

.. code-block:: bash

   pytme refine -m emd_0244.map.gz -i 6HMS_mod.pdb --search-radius 27.2 \
       --steps 500 --lr 2.0 --lowpass 12 -o local_fit.star

   pytme utils align --poses local_fit.star -i 6HMS_mod.pdb -o local

``--search-radius`` is the largest displacement per axis in Å, here 20
voxels at this map's 1.36 Å spacing. ``--lowpass`` can help avoid local
maxima. It generally makes sense to start at the resolution of the map
and coarsen from there. ``--lr`` is the step size in Å, how far the
outermost template voxel moves per step.

.. tip::

    ``--laplace`` filters template and target with the discrete Laplacian,
    which emphasizes edges in the density. Combine it with a generous
    ``--lowpass``, at or below the map resolution, since the Laplacian
    amplifies high-frequency noise.
