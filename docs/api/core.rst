Scoring and reducers
====================

.. autosummary::

   ~tme.core.types.MaskPolicy
   ~tme.core.types.Poses
   ~tme.core.types.Specimen
   ~tme.core.geometry.Geometry
   ~tme.core.geometry.anchor
   ~tme.core.geometry.next_fast_len
   ~tme.core.geometry.rfft_shape
   ~tme.core.geometry.target_padding
   ~tme.core.registry.SCORES
   ~tme.core.scores.SpatialScore
   ~tme.core.scores.SpectralScore
   ~tme.core.scores.SpectralMoments
   ~tme.core.standardize.standardize
   ~tme.core.match.build
   ~tme.core.evaluate.evaluator
   ~tme.core.evaluate.Evaluator
   ~tme.core.evaluate.frame.anchor_offset
   ~tme.core.evaluate.spectral.antipode
   ~tme.core.refine.refine_batch
   ~tme.core.refine.refine_pose
   ~tme.core.refine.tangent_scale
   ~tme.core.reducer.base.Reducer
   ~tme.core.reducer.base.State
   ~tme.core.reducer.aggregation.MaxState
   ~tme.core.reducer.aggregation.RotationMaxState
   ~tme.core.reducer.aggregation.constrained
   ~tme.core.reducer.aggregation.max_over_rotations
   ~tme.core.reducer.aggregation.max_over_translations
   ~tme.core.reducer.peaks.PeakState
   ~tme.core.reducer.peaks.max_filter_peaks
   ~tme.core.reducer.peaks.recursive_masking_peaks
   ~tme.core.background.scramble_phases

tme.core.types
--------------

.. automodule:: tme.core.types
   :members:

tme.core.geometry
-----------------

.. automodule:: tme.core.geometry
   :members:

tme.core.scores
---------------

.. automodule:: tme.core.scores
   :members:

tme.core.registry
-----------------

.. py:data:: SCORES
   :module: tme.core.registry
   :type: Mapping[str, tme.core.scores.SpatialScore | tme.core.scores.SpectralScore]

   Built-in scores by name. Read-only, and each built on first access.

tme.core.standardize
--------------------

.. automodule:: tme.core.standardize
   :members:

tme.core.match
--------------

.. automodule:: tme.core.match
   :members:

tme.core.evaluate
-----------------

.. automodule:: tme.core.evaluate
   :members:

tme.core.evaluate.frame
-----------------------

.. automodule:: tme.core.evaluate.frame
   :members:

tme.core.evaluate.trace
-----------------------

.. automodule:: tme.core.evaluate.trace
   :members:

tme.core.evaluate.spatial
-------------------------

.. automodule:: tme.core.evaluate.spatial
   :members:

tme.core.evaluate.spectral
--------------------------

.. automodule:: tme.core.evaluate.spectral
   :members:

tme.core.refine
---------------

.. automodule:: tme.core.refine
   :members:

tme.core.reducer.base
---------------------

.. automodule:: tme.core.reducer.base
   :members:

tme.core.reducer.aggregation
----------------------------

.. automodule:: tme.core.reducer.aggregation
   :members:

tme.core.reducer.peaks
----------------------

.. automodule:: tme.core.reducer.peaks
   :members:

tme.core.background
-------------------

.. automodule:: tme.core.background
   :members:
