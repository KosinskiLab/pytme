"""
Interface required from every evaluator module.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from jax import lax

if TYPE_CHECKING:
    from jax import Array

    from ..geometry import Geometry
    from ..types import Specimen

__all__ = ["Evaluator"]


class Evaluator(Protocol):
    """
    Functions computing one class of score, met by
    :mod:`~tme.core.evaluate.spatial` and :mod:`~tme.core.evaluate.spectral`.

    ``prepare_template`` runs once per template. ``prepare_map`` then
    ``score_map`` scores every translation of a target chunk, ``prepare_patch``
    then ``score_at`` scores given poses of a particle. Each module defines
    ``Template``, ``MapTarget`` and ``PoseTarget`` for the prepared inputs.

    ``score_map`` multiplies the scores by ``MapTarget.scale`` unless it is None.
    """

    def prepare_template(self, spec: Specimen, ms: Any) -> Any: ...

    def prepare_map(
        self,
        target: Array,
        ms: Any,
        geom: Geometry,
        *,
        target_mask: Array | None = None,
        target_filter: Array | None = None,
        template: Any,
    ) -> Any: ...

    def score_map(
        self,
        target: Any,
        template: Any,
        rotation: Array,
        ms: Any,
        geom: Geometry,
        interp_order: int,
        *,
        background: Any = None,
    ) -> Any: ...

    def patch_shape(
        self, template_shape: tuple[int, ...], search_radius: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]: ...

    def prepare_patch(
        self,
        patch: Array,
        ms: Any,
        anchor_offset: tuple[int, ...],
        *,
        mask_patch: Array | None = None,
        target_filter: Array | None = None,
        template: Any,
    ) -> Any: ...

    def score_at(
        self,
        target: Any,
        template: Any,
        rotation: Array,
        translation: Array,
        ms: Any,
        interp_order: int,
        precision: lax.Precision | lax.DotAlgorithmPreset = lax.Precision.HIGHEST,
    ) -> Array: ...

    def chunk_bytes(
        self,
        geom: Geometry,
        ms: Any,
        *,
        rotation_batch: int = 1,
        background: bool = False,
        interp_order: int = 3,
    ) -> int: ...

    def pose_bytes(
        self,
        patch_shape: tuple[int, ...],
        template_shape: tuple[int, ...],
        interp_order: int,
        filter_shape: tuple[int, ...] | None = None,
    ) -> int: ...
