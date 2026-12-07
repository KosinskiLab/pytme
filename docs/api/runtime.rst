Execution and memory
====================

.. autosummary::

   ~tme.runtime.plan.PoseChunk
   ~tme.runtime.plan.PosePlan
   ~tme.runtime.plan.Schedule
   ~tme.runtime.plan.TargetChunk
   ~tme.runtime.plan.TargetPlan
   ~tme.runtime.plan.plan_poses
   ~tme.runtime.plan.plan_target
   tme.runtime.match.run
   ~tme.runtime.refine.RefineResult
   tme.runtime.refine.run
   ~tme.runtime.reader.BoxReader
   ~tme.runtime.reader.box_origin
   ~tme.runtime.reader.read_box
   ~tme.runtime.reader.read_boxes
   ~tme.runtime.sink.memmap_sink
   ~tme.runtime.sink.ram_sink

tme.runtime.plan
----------------

.. automodule:: tme.runtime.plan
   :members:
   :exclude-members: pose_slices

tme.runtime.match
-----------------

.. automodule:: tme.runtime.match
   :members:

tme.runtime.refine
------------------

.. automodule:: tme.runtime.refine
   :members:
   :exclude-members: patch_origins

tme.runtime.reader
------------------

.. automodule:: tme.runtime.reader
   :members:

tme.runtime.sink
----------------

.. py:data:: Allocator
   :module: tme.runtime.sink

   Called as ``out(name, shape, dtype, fill)`` to allocate a result volume.
   The ``dtype`` is :py:data:`~numpy.typing.DTypeLike` and the result must
   support region reads and assignments.

.. automodule:: tme.runtime.sink
   :members:
   :exclude-members: Allocator
