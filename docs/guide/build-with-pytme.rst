Build with pytme
================

This guide shows how to use pytme's Python API to search for a template,
refine particle poses, and define your own filters, reducers and scores.

pytme separates numerical operations from execution.

* :doc:`tme.core </api/core>` holds the numerical building blocks for one device.
* :doc:`tme.runtime </api/runtime>` plans the work and runs them across devices.

The table lists the package modules and their roles.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Module
     - Purpose
   * - :doc:`tme.core </api/core>`
     - Scores, reducers and numerical kernels.
   * - :doc:`tme.runtime </api/runtime>`
     - Memory planning, scheduling and execution across devices.
   * - :doc:`tme.filters </api/filters>`
     - Composable Fourier filters.
   * - :doc:`tme.io </api/io>`
     - Densities, structures, pose tables, tilt series and file formats.
   * - :mod:`tme.rotations`
     - Rotation sampling, conventions and symmetry.
   * - :mod:`tme.mask`
     - Mask generation.
   * - ``tme.utils``
     - Utilities for preprocessing and analysis.
   * - :doc:`tme.cli </cli>`
     - Command-line interface.


Common entry points
-------------------

Use :func:`tme.runtime.match.run` to search a target and
:func:`tme.runtime.refine.run` to refine known particle poses.
The runtime handles planning, execution and result assembly.

For arrays that fit on one device, :func:`tme.core.match.match_single`
runs a search, while :func:`tme.core.match.build` creates a reusable search
function with optional batching. :func:`tme.core.refine.refine_pose` and
:func:`tme.core.refine.refine_batch` refine one pose or a batch of poses.

For individual score evaluations, :func:`tme.core.evaluate.evaluator`
selects an :class:`~tme.core.evaluate.Evaluator` for the chosen score.
It provides ``score_map`` to score one rotation over all translations and
``score_at`` to score one rotation at selected translations.

The examples outline matching and refinement, each from the runtime
down to the functions that score individual rotations and poses.


Worked examples
---------------

The examples use a template placed at a known pose in a synthetic target.

.. code-block:: python

   import jax.numpy as jnp
   import numpy as np

   from tme.core.types import Poses

   rng = np.random.default_rng(7)
   template = rng.normal(size=(7, 7, 7)).astype(np.float32)
   mask = np.ones_like(template)
   target = 0.1 * rng.normal(size=(40, 40, 40)).astype(np.float32)
   corner = np.array([16, 17, 18])
   target[16:23, 17:24, 18:25] = template
   center = corner + np.array(template.shape) // 2
   rotations = jnp.eye(3)[None]

For your own data, call
:meth:`Density.from_file <tme.io.density.Density.from_file>` with
``"tomogram.mrc"`` and ``use_memmap=True``, then access ``.data``. Use
:func:`~tme.rotations.sample_rotations` to generate rotations at a given
angular spacing.

Next, choose a score and a reducer factory. Here we use the command-line
default :ref:`FLCSphericalMask <choose-a-score>` from
:data:`~tme.core.registry.SCORES` and the
:func:`~tme.core.reducer.aggregation.max_over_rotations` reducer, which
keeps the best score and rotation at each position.

.. code-block:: python

   from tme.core.reducer import max_over_rotations
   from tme.core.registry import SCORES

   ms = SCORES['FLCSphericalMask']
   reducer = max_over_rotations


Matching
--------

Matching exhaustively scores every template position in a target for
each rotation in a given set, producing a score map from which
template poses are picked.


Search a target
^^^^^^^^^^^^^^^

The runtime uses plans to organize computation within a memory budget
and distribute work across compute devices. Here, we create a plan with
:func:`~tme.runtime.plan.plan_target` and execute it with
:func:`match.run <tme.runtime.match.run>`.

.. code-block:: python

   from tme.runtime.plan import plan_target
   from tme.runtime.match import run

   plan = plan_target(
       target.shape, template.shape, budget=32 << 20,
       ms=ms, reducer=reducer,
   )
   result = run(
       target, template, mask, rotations, plan, ms=ms, reducer=reducer,
   )
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(result.scores), target.shape), center,
   )

:func:`match.run <tme.runtime.match.run>` returns the reducer's result.
Here, ``result.scores`` holds the best score at each position, and
``result.rotation_index`` identifies its rotation in ``rotations``.
By convention, positions locate the template anchor, at index
``size // 2`` along each template axis. A peak
therefore marks where the anchor sits when the template fits the target,
here at ``center``. See :ref:`coordinate-convention`.


Constrain the search
^^^^^^^^^^^^^^^^^^^^

Reducers determine how scores are aggregated during the search. Above,
:func:`~tme.core.reducer.aggregation.max_over_rotations` kept the best
score and rotation at each position, but a reducer can retain whatever
information the analysis needs.
:func:`~tme.core.reducer.aggregation.constrained` restricts
matches to neighborhoods around known positions and orientations. This
is the mechanism used in :doc:`constrained`.

Here, each seed is a pose. ``radius=2`` accepts positions within two
voxels of a seed, and ``cone_angle=20`` accepts orientations within a
20-degree cone around its axis. By default, the cone is measured using
the template's last axis.

.. code-block:: python

   from functools import partial

   from tme.core.reducer import constrained

   seeds = Poses(
       rotation=jnp.eye(3)[None], translation=jnp.asarray(center[None]),
   )
   reducer = partial(constrained, seeds=seeds, radius=2, cone_angle=20)
   plan = plan_target(
       target.shape, template.shape, budget=32 << 20,
       ms=ms, reducer=reducer,
   )
   result = run(
       target, template, mask, rotations, plan, ms=ms, reducer=reducer,
   )
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(result.scores), target.shape), center,
   )

Use ``partial`` to bind the seeds and constraints to the reducer factory.
The runtime calls this factory with each chunk's geometry. Pass the same
factory to :func:`~tme.runtime.plan.plan_target` so its memory estimate
includes the reducer's state.

See :ref:`custom-reducer` to define your own aggregation behavior.


Match with the core
^^^^^^^^^^^^^^^^^^^

:func:`~tme.core.match.match_single` searches a target that fits on one
device in a single call, and returns the reducer's state on the device.

The core takes a built reducer, while the runtime takes a reducer factory.
Use :meth:`Geometry.build <tme.core.geometry.Geometry.build>` to build
the geometry for the target and template shapes, then pass it to the
factory to create the reducer.

.. code-block:: python

   from tme.core.geometry import Geometry
   from tme.core.match import match_single

   # Building the reducer
   geom = Geometry.build(target.shape, template.shape)
   reducer = max_over_rotations(geom)

   # Running the search
   state = match_single(
       jnp.asarray(target), jnp.asarray(template), jnp.asarray(mask),
       rotations, None,
       ms=ms, reducer=reducer, geom=geom, interp_order=1,
   )
   peak = np.array(
       np.unravel_index(np.argmax(state.score), state.score.shape),
   )
   np.testing.assert_array_equal(peak, center)

``None`` disables template filtering. Filters can model effects such as
the CTF. See :ref:`filter-options` for filters in the runtime and core.


Batch inputs of one shape
^^^^^^^^^^^^^^^^^^^^^^^^^

Use :func:`~tme.core.match.build` to create a reusable search function
with a fixed score, reducer, geometry and interpolation order. It is
compiled on its first call.

With ``batch=('target',)``, the function searches a stack of targets
using the same template, mask and rotations. Each target must have the
shape used to build ``geom``. ``batch=('template',)`` stacks templates
and their masks instead. ``batch=('target', 'template')`` searches every
target-template pair, with the target axis first in the output. Batching
can improve device utilization when individual inputs are small.

.. code-block:: python

   from tme.core.match import build

   match_batch = build(ms, reducer, geom, 1, batch=('target',))
   batched = match_batch(
       jnp.asarray(np.stack([target, target])),
       jnp.asarray(template), jnp.asarray(mask), rotations, None,
   )
   assert batched.score.shape == (2, *geom.target_shape)

Rotations can also be batched with ``rotation_batch``, which evaluates
that many rotations per step at the cost of memory. In the runtime,
:func:`~tme.runtime.plan.plan_target` takes it as an upper limit and uses
as many rotations as the memory budget holds.


Score one rotation
^^^^^^^^^^^^^^^^^^

At the lowest level, the evaluator's ``score_map`` computes a score at
every integer translation for one rotation.
:func:`~tme.core.match.match_single` evaluates these maps over the
rotation set and passes them to the reducer.

Different classes of scoring methods require different preparation and
evaluation steps. :func:`~tme.core.evaluate.evaluator` selects the module
that implements these steps for ``ms``, giving them a common interface.

:class:`~tme.core.types.Specimen` groups the template density, mask and
optional filter. For this spatial score,
:func:`~tme.core.evaluate.spatial.prepare_template` and
:func:`~tme.core.evaluate.spatial.prepare_map` prepare the template and the
target for scoring. These prepared inputs can be reused to evaluate
multiple rotations.

.. code-block:: python

   from tme.core.evaluate import evaluator
   from tme.core.types import Specimen

   ev = evaluator(ms)
   spec = Specimen(data=jnp.asarray(template), mask=jnp.asarray(mask))
   prepared_template = ev.prepare_template(spec, ms)
   prepared = ev.prepare_map(
       jnp.asarray(target), ms, geom, template=prepared_template,
   )
   scores_one = ev.score_map(
       prepared, prepared_template, jnp.eye(3), ms, geom, 1,
   )
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(scores_one), scores_one.shape), center,
   )


Refinement
----------

Refinement locally optimizes translations and rotations from starting
poses by gradient ascent on the score.


Refine a pose
^^^^^^^^^^^^^

As with matching, the refinement runtime executes a plan. Starting from
positions and orientations stored in :class:`~tme.core.types.Poses`, use
:func:`~tme.runtime.plan.plan_poses` to plan batches of particles that
fit the memory budget. Afterwards,
:func:`refine.run <tme.runtime.refine.run>` refines each pose on a local
patch of the target.

.. code-block:: python

   from tme.core.types import Poses
   from tme.runtime.plan import plan_poses
   from tme.runtime.refine import run as refine

   initial = Poses(
       rotation=jnp.eye(3)[None],
       translation=jnp.asarray(center[None], dtype=jnp.float32),
   )

   search_radius = 2
   plan = plan_poses(
       len(initial.translation), template.shape, budget=32 << 20,
       ms=ms, search_radius=search_radius,
   )
   refined = refine(
       target, template, mask, initial, plan,
       ms=ms, search_radius=search_radius,
   )
   assert refined.success[0]
   assert np.isfinite(refined.score[0])

:func:`refine <tme.runtime.refine.run>` returns a
:class:`~tme.runtime.refine.RefineResult` with poses, scores and success
flags in input order as ``refined.poses``, ``refined.score`` and
``refined.success``. Translations can change by up to ``search_radius``
voxels along each axis from their starting positions. If refinement
fails for a particle, its input pose is retained with a NaN score and
``success=False``.


Refine a pose table
^^^^^^^^^^^^^^^^^^^

Refinement expects particle positions in target voxels.
:meth:`PoseTable.from_file <tme.io.pose_table.PoseTable.from_file>` reads
RELION-style STAR coordinates stored as voxel indices or as Å from the
tomogram center. If the STAR file has no recorded grid, its coordinates
must refer to the target used for refinement. Use
:meth:`PoseTable.to_voxels <tme.io.pose_table.PoseTable.to_voxels>` with
the target's :class:`~tme.io.pose_table.Frame` to get positions in that
grid.

.. skip-test

.. code-block:: python

   from tme.io import Frame, PoseTable

   pose_table = PoseTable.from_file('picks.star')

   frame = Frame(target.shape, spacing=1.0, origin=0.0)
   voxels = pose_table.to_voxels(frame)
   initial = voxels.poses

The plan is cut for a number of poses, so plan again for the loaded
table, then refine with the same settings as above.

.. skip-test

.. code-block:: python

   plan = plan_poses(
       len(initial.translation), template.shape, budget=32 << 20,
       ms=ms, search_radius=search_radius,
   )
   refined = refine(
       target, template, mask, initial, plan,
       ms=ms, search_radius=search_radius,
   )

After refinement, update the poses and scores with
:meth:`PoseTable.replace <tme.io.pose_table.PoseTable.replace>` and save
them to disk with :meth:`PoseTable.to_file <tme.io.pose_table.PoseTable.to_file>`.

.. skip-test

.. code-block:: python

   output = voxels.replace(
       poses=refined.poses,
       columns={**voxels.columns, '_pytmeScore': refined.score},
   )
   output.to_file('refined.star')


Refine with the core
^^^^^^^^^^^^^^^^^^^^

:func:`~tme.core.refine.refine_pose` refines one pose on a patch that
is already cut from the target. The pose is given in patch coordinates,
and :func:`~tme.core.evaluate.frame.anchor_offset` relates its
translation to the corner of the template box. Here, the patch is the
whole target, so patch and target coordinates coincide.

.. code-block:: python

   from tme.core.evaluate.frame import anchor_offset
   from tme.core.refine import refine_batch, refine_pose

   start = Poses(
       rotation=jnp.eye(3),
       translation=jnp.asarray(center, dtype=jnp.float32) + 0.4,
   )
   pose, score, within_bounds = refine_pose(
       jnp.asarray(target), spec, start, ms, anchor_offset(geom), 1,
       search_radius,
   )
   assert within_bounds
   np.testing.assert_allclose(pose.translation, center, atol=0.05)

``within_bounds`` is false when the final translation reaches
``search_radius`` along any axis from its starting position.
:func:`~tme.core.refine.refine_batch` refines several poses at once,
pairing a stack of patches with poses along the leading axis.

.. code-block:: python

   starts = Poses(
       rotation=jnp.stack([jnp.eye(3), jnp.eye(3)]),
       translation=jnp.asarray(
           [center + 0.4, center - 0.3], dtype=jnp.float32,
       ),
   )
   patches = jnp.stack([jnp.asarray(target), jnp.asarray(target)])
   poses, scores, within_bounds = refine_batch(
       patches, spec, starts, ms, anchor_offset(geom), 1, search_radius,
   )
   assert within_bounds.all()


Score selected poses
^^^^^^^^^^^^^^^^^^^^

``score_at`` scores one rotation at one or more continuous translations.
It uses the same evaluator interface as ``score_map`` and supports
JAX gradients, which refinement uses to optimize poses.

For this spatial score, use :func:`~tme.core.evaluate.spatial.prepare_template` and
:func:`~tme.core.evaluate.spatial.prepare_patch` once, then reuse the
prepared inputs to score different poses. Here, the patch covers the
whole target, so translations are expressed in target voxel coordinates.

.. code-block:: python

   import jax

   prepared_template = ev.prepare_template(spec, ms)
   particle = ev.prepare_patch(
       jnp.asarray(target), ms, anchor_offset(geom),
       template=prepared_template,
   )

   def score(translation):
       return ev.score_at(
           particle, prepared_template, jnp.eye(3), translation, ms, 1,
       )

Starting slightly away from the planted pose, the score gradient points
back toward its position.

.. code-block:: python

   start = jnp.asarray(center, dtype=jnp.float32) + 0.4
   gradient = jax.grad(score)(start)
   assert np.all(np.sign(gradient) == np.sign(center - start))

A translation of shape ``(3,)`` returns a scalar. Pass translations of
shape ``(n, 3)`` to obtain one score per translation at the same rotation.

.. code-block:: python

   shifts = start + jnp.asarray([[0.0, 0.0, 0.0], [-0.4, -0.4, -0.4]])
   assert score(shifts).shape == (2,)


Because ``prepare_patch`` and ``score_at`` are plain JAX functions, they
compose with JAX transformations. Prepare a stack of patches once, then
score every particle at the same rotation in one call. This makes
``score_at`` a general interface for evaluating poses beyond
refinement.

.. code-block:: python

   patches = jnp.stack([jnp.asarray(target), 0.5 * jnp.asarray(target)])
   particles = jax.vmap(
       lambda patch: ev.prepare_patch(
           patch, ms, anchor_offset(geom), template=prepared_template,
       )
   )(patches)

   score_all = jax.vmap(
       lambda particle, translation: ev.score_at(
           particle, prepared_template, jnp.eye(3), translation, ms, 1,
       )
   )
   translations = jnp.asarray([center, center], dtype=jnp.float32)
   assert score_all(particles, translations).shape == (2,)


Shared options
--------------

Matching and refinement share options for filtering inputs and selecting
compute devices.


.. _filter-options:

Filters
^^^^^^^

Filters weight the template and target in Fourier space, for example to
model the CTF or emphasize particular frequency ranges. pytme represents
a filter as a chain of components that are configured separately.
:class:`~tme.filters.compose.Compose` evaluates the components in order
and combines them into one weight.

Pass the chain to :func:`match.run <tme.runtime.match.run>` or
:func:`refine.run <tme.runtime.refine.run>` as
``template_filter``, ``target_filter``, or both.

.. code-block:: python

   from tme.filters import BandPassReconstructed, Compose

   lowpass = Compose([BandPassReconstructed(lowpass=3, spacing=1)])
   filtered = run(
       target, template, mask, rotations, ms=ms,
       template_filter=lowpass, target_filter=lowpass,
   )
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(filtered.scores), target.shape), center,
   )

The core accepts filter arrays. Use
:func:`~tme.filters.apply.evaluate_filter` to evaluate a chain for the
real-space shape it applies to.

.. code-block:: python

   from tme.filters import evaluate_filter

   template_filter = evaluate_filter(lowpass, geom.template_shape)
   target_filter = evaluate_filter(lowpass, geom.fast_shape)
   filtered_state = match_single(
       jnp.asarray(target), jnp.asarray(template), jnp.asarray(mask),
       rotations, template_filter,
       ms=ms, reducer=reducer, geom=geom, interp_order=1,
       target_filter=target_filter,
   )

You can also supply your own filter arrays to the core.
Arrays must match the required real-input Fourier grid, with zero
frequency at the origin. They are used unchanged. To define a custom
filter that participates in a chain, see `A new filter`_.

Filter settings can be overridden during evaluation through ``params``,
keyed by the filter's position in the chain. Each filter's ``free_fields``
lists the settings it exposes.

.. code-block:: python

   template_filter = evaluate_filter(
       lowpass, geom.template_shape, params={0: {"lowpass": 4}},
   )

For filters implemented with JAX operations, these parameters can also
participate in differentiation.

Refinement supports a different template filter for each particle, the
main use being a variation of the CTF. Pass a chain as ``template_filter``
and per-particle inputs through ``particle_args``, such as
``centered_position`` for :class:`~tme.filters.ctf.CTF`. Each array
in ``particle_args`` must have a leading axis aligned with the input
poses, and the runtime evaluates and stacks the filters for each batch.
Set ``particle_filter=True`` in :func:`~tme.runtime.plan.plan_poses` to
include this stack in the memory estimate.

For core refinement, :func:`~tme.filters.apply.stacked_filter` returns a
function that builds the stack for one batch. Call it for every batch and
pass the result as the :class:`~tme.core.types.Specimen` object's
``filter`` when calling :func:`~tme.core.refine.refine_batch`.


Devices
^^^^^^^

Both :func:`match.run <tme.runtime.match.run>` and
:func:`refine.run <tme.runtime.refine.run>` accept ``devices`` to select
where computation runs. By default, execution uses one device.

Pass an integer to use the first devices returned by JAX, ``True`` to
use all visible devices, or a platform name such as ``"gpu"`` to use
all devices on that platform. To select specific devices, pass a
sequence of JAX devices.

.. skip-test

.. code-block:: python

   import jax

   devices = [jax.devices()[0], jax.devices()[2]]

Create the plan with ``max_workers`` set to the number of devices, here
``len(devices)``, and execute it with ``devices=devices``. A plan can
also run on fewer devices than it supports.

On CPU, JAX exposes one device by default. Set the number of CPU devices
before the first JAX operation using ``JAX_NUM_CPU_DEVICES`` or
``jax.config.update("jax_num_cpu_devices", n)``. These devices share the
machine's cores. The command line defaults to one device per eight
available cores, with at least one device, unless
``JAX_NUM_CPU_DEVICES`` is set.


Extending
---------

Filters, reducers and scores are plain Python objects that the entry points
above accept in place of the built-in ones. Each one below is a complete
implementation on the synthetic data of the worked examples. See
:doc:`../api/core` and :doc:`../api/runtime` for the full interfaces.


A new filter
^^^^^^^^^^^^

A filter is a :class:`~tme.filters.compose.ComposableFilter` with one
method, ``_evaluate``. It receives the real-space ``shape`` the filter is
evaluated for and returns a dict with the filter over the full Fourier grid
under ``data`` and the ``shape`` it was built for. Settings live on the
instance as dataclass fields. Those listed in ``free_fields`` may be
overridden per call through ``params``.

.. code-block:: python

   from dataclasses import dataclass

   from tme.filters import ComposableFilter
   from tme.filters.utils import frequency_magnitude

   @dataclass
   class GaussianLowpass(ComposableFilter):
       sigma: float = 0.1
       free_fields = ("sigma",)
       layout = "grid"

       def _evaluate(self, shape, params, **kwargs):
           grid = frequency_magnitude(shape, spacing=1)
           sigma = params.get("sigma", self.sigma)
           return {
               "data": np.exp(-0.5 * (grid / sigma) ** 2), "shape": shape,
           }

   chain = Compose([GaussianLowpass(sigma=0.15)])
   smoothed = run(
       target, template, mask, rotations, ms=ms,
       template_filter=chain, target_filter=chain,
   )
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(smoothed.scores), target.shape), center,
   )

The class attribute ``layout`` defaults to ``"grid"``. Set it to
``"tilt_stack"`` for a filter that produces one Fourier plane per tilt.

:class:`~tme.filters.compose.Compose` evaluates the stages in order. For
an ordinary filter, it multiplies the new mask into the accumulated mask.
Both must have the same layout. A :class:`~tme.filters.compose.ChainTransform`
takes the accumulated mask in its ``input_layout`` and replaces it with a
result in its ``layout``.
For example, :class:`~tme.filters.reconstruction.ReconstructFromTilt`
takes a ``"tilt_stack"`` and returns a ``"grid"``, so per-tilt masks must
be applied before reconstruction.


.. _custom-reducer:

A new reducer
^^^^^^^^^^^^^

A :class:`~tme.core.reducer.base.Reducer` accumulates information from
score volumes in a state that is carried through the search. The state
holds whatever the reducer needs to retain, such as the best scores and
their rotations, and can be any pytree.

On the device, :attr:`~tme.core.reducer.base.Reducer.init` creates the
initial state. :attr:`~tme.core.reducer.base.Reducer.update` takes the
current state and a batch of score volumes stacked along a leading
rotation axis, along with the batch's rotation matrices and
``base_index``, the index of each rotation in the full rotation set.
:attr:`~tme.core.reducer.base.Reducer.finalize` processes that state
after the last batch.

On the host, :attr:`~tme.core.reducer.base.Reducer.allocate` creates a
state for the full target, and :attr:`~tme.core.reducer.base.Reducer.absorb`
merges each finished chunk state into it at its ``origin``. This separates
accumulation over rotations from assembly across chunks.

The example below uses a single array as its state, keeping the best
score at each position without the rotation that produced it.

.. code-block:: python

   from tme.core.reducer import Reducer

   def best_score(geom):
       shape = geom.target_shape

       def init():
           return jnp.full(shape, -jnp.inf)

       def update(state, scores, rotations, base_index):
           return jnp.maximum(state, jnp.max(scores, axis=0))

       def finalize(state):
           return state

       def allocate(like, shape, alloc):
           return alloc("scores", shape, like.dtype, -np.inf)

       def absorb(state, chunk, origin):
           region = tuple(
               slice(s, s + n) for s, n in zip(origin, chunk.shape)
           )
           state[region] = np.maximum(state[region], np.asarray(chunk))
           return state

       return Reducer(init, update, finalize, allocate, absorb)

   plan = plan_target(
       target.shape, template.shape, budget=32 << 20,
       ms=ms, reducer=best_score,
   )
   best = run(
       target, template, mask, rotations, plan, ms=ms, reducer=best_score,
   )
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(best), best.shape), center,
   )


The following schematic shows how these functions are used in code. For
each chunk, the core folds batches of score maps into a device state.

.. skip-test

.. code-block:: python

   reducer = best_score(geom)
   state = reducer.init()
   for scores, batch_rotations, base_index in score_batches:
       state = reducer.update(state, scores, batch_rotations, base_index)
   chunk = reducer.finalize(state)

The runtime then assembles the finished chunks on the host.

.. skip-test

.. code-block:: python

   state = None
   for reducer, chunk, origin in chunk_results:
       if state is None:
           state = reducer.allocate(chunk, target.shape, alloc)
       state = reducer.absorb(state, chunk, origin)
   final = (
       state if reducer.result is None
       else reducer.result(state, rotations)
   )

These loops illustrate the execution order. ``score_batches`` represents
the maps produced during matching, ``chunk_results`` the finished chunk
states, and ``alloc`` the output :data:`~tme.runtime.sink.Allocator`
supplied by the runtime.
When several workers share a chunk, the runtime splits its rotations
into groups and first absorbs the groups into a chunk-sized state, so
:attr:`~tme.core.reducer.base.Reducer.absorb` must also accept a state
from :attr:`~tme.core.reducer.base.Reducer.allocate`.

:attr:`~tme.core.reducer.base.Reducer.result` is optional. It formats the
host state once all chunks are absorbed, and without it
:func:`match.run <tme.runtime.match.run>` returns that state.

A reducer that only compares scores at the same translation can set
:attr:`~tme.core.reducer.base.Reducer.pointwise` to ``True``, as
:func:`~tme.core.reducer.aggregation.max_over_rotations` does. Its
:attr:`~tme.core.reducer.base.Reducer.update` then receives the scores
without their ``scale``, described below, and the keyword ``scale``.
:attr:`~tme.core.reducer.base.Reducer.finalize` is called as
``finalize(state, scale, null)``, where ``null`` is the maximum of the
background over rotations. Either may be ``None``. Background correction
requires a pointwise reducer.


A new score
^^^^^^^^^^^

pytme implements two classes of scores.

* :class:`~tme.core.scores.SpatialScore` rotates the template in real space.
* :class:`~tme.core.scores.SpectralScore` rotates it in Fourier space.

Both express a score through moments of the template and target, such as
cross-correlations and sums of squared amplitudes. For rotation ``R`` and
translation ``t``, the score takes the form

.. math::

   S(R, t) = f\bigl(m_1(R, t), \ldots, m_k(R, t)\bigr),

where :math:`f` combines the moments into the final score.

Built-in scores are available by name in
:data:`~tme.core.registry.SCORES`. A custom score is an instance of
:class:`~tme.core.scores.SpatialScore` or
:class:`~tme.core.scores.SpectralScore` and can be passed directly as
``ms`` to the matching and refinement functions. A new class of score
requires its own evaluator implementing the
:class:`~tme.core.evaluate.Evaluator` protocol, following
:mod:`tme.core.evaluate.spatial` and :mod:`tme.core.evaluate.spectral`.

Spatial scores
""""""""""""""

For a :class:`~tme.core.scores.SpatialScore`,
:attr:`~tme.core.scores.SpatialScore.target_terms` and
:attr:`~tme.core.scores.SpatialScore.template_terms` define functions of
the target and rotated template.
:attr:`~tme.core.scores.SpatialScore.pairing` selects which terms to
correlate, producing the moments introduced above.
:attr:`~tme.core.scores.SpatialScore.response` maps these moments to the
final score.

:attr:`~tme.core.scores.SpatialScore.scale` is an optional positive
factor that no rotation changes. It is evaluated once per target, and
the score is ``response * scale``. It may only read moments of template
terms that ignore the density, and the mask must not rotate.

:attr:`~tme.core.scores.SpatialScore.mask_policy` selects the full
template box, a fixed mask, or a mask that rotates with the template.
All functions must be traceable by JAX.

The score below standardizes both inputs to zero mean and unit variance,
much as `cisTEM <https://cistem.org/>`_ does, and divides the
cross-correlation by the square root of the number of template voxels.

.. code-block:: python

   from tme.core.types import MaskPolicy
   from tme.core.scores import SpatialScore
   from tme.core.standardize import standardize

   ncc = SpatialScore(
       target_terms=(lambda t, target_mask: standardize(t, 1, t.size),),
       template_terms=(
           lambda spec, n_obs: standardize(spec.data, spec.mask, n_obs),
       ),
       pairing=((0, 0),),
       response=lambda moments, n_obs: moments[0] / jnp.sqrt(n_obs),
       mask_policy=MaskPolicy.BOX,
   )

   ncc_scores = run(target, template, mask, rotations, ms=ncc).scores
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(ncc_scores), ncc_scores.shape), center,
   )

:func:`~tme.core.standardize.standardize` takes its mean and standard
deviation from the array it receives. Matching passes it one target
chunk at a time and refinement a template-sized patch, so where local
statistics differ from global ones, the normalization differs between
chunks and between matching and refinement.

The ``BOX`` option of :class:`~tme.core.types.MaskPolicy` uses the full
template box, so ``n_obs`` is the number of template voxels. For mask-based
policies, ``n_obs`` is the sum of the mask values.


Spectral scores
"""""""""""""""

Spectral scores naturally express objectives defined per Fourier
frequency, such as frequency-weighted squared differences. This allows
a pose to be evaluated entirely on a list of frequencies, with the
rotation sampling the template spectrum, the translation a phase and
the filters weights, which suits refinement and other local searches.

Spectral scores are built on three predefined moments, the cross term
between template and target and the power of each. These are exposed
through :class:`~tme.core.scores.SpectralMoments`. The mask acts as a
fixed particle window while the template rotates, allowing
target-dependent statistics to be reused across rotations.
:attr:`~tme.core.scores.SpectralScore.mask_policy` supports the full
template box or a fixed window.

The predefined moments and the fixed window are design choices that
support efficient scoring over a list of frequencies. General real-space
operations can couple Fourier frequencies. Multiplication by a rotating
mask, for example, becomes a convolution, introducing additional work
for each rotation.

The example below implements the squared difference used in the
`RELION <https://relion.readthedocs.io/>`_ E-step.

.. code-block:: python

   from tme.core.scores import SpectralScore

   relion = SpectralScore(
       response=lambda m: -0.5 * (
           m.target_power - 2 * m.cross + m.template_power
       ),
   )

   spectral_scores = run(
       target, template, mask, rotations, ms=relion,
   ).scores
   np.testing.assert_array_equal(
       np.unravel_index(np.argmax(spectral_scores), spectral_scores.shape),
       center,
   )

:attr:`~tme.core.scores.SpectralScore.response` expands the square in

.. math::

   S(R, t) = -\frac{1}{2N} \sum_k
       \bigl|H(k)\,X(k) - G(k)\,V_{R,t}(k)\bigr|^2,

where :math:`X` is the target spectrum, :math:`V_{R,t}` the template
spectrum at pose :math:`(R, t)`, :math:`N` the number of voxels, and the
filters :math:`G` and :math:`H` carry the CTF and noise weighting.
