"""
Interface for the composition of filters.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Literal

from .utils import crop_real_fourier

__all__ = ["ChainTransform", "ComposableFilter", "Compose"]

FilterLayout = Literal["grid", "tilt_stack"]


def _crop_real_result(result: dict) -> None:
    result["data"] = crop_real_fourier(result["data"])
    if result.get("data_weights") is not None:
        result["data_weights"] = crop_real_fourier(result["data_weights"])


class ComposableFilter(ABC):
    """
    Base class for composable filters.

    Attributes
    ----------
    free_fields : tuple of str
        Fields a caller may override through ``params``.
    layout : {"grid", "tilt_stack"}
        A single Fourier grid for the image or volume, or a stack of Fourier
        planes with one plane per tilt. Defaults to ``"grid"``.
    """

    free_fields: ClassVar[tuple[str, ...]] = ()
    layout: ClassVar[FilterLayout] = "grid"

    @abstractmethod
    def _evaluate(self, **kwargs) -> dict:
        """
        Return ``data``, ``shape`` and optional ``data_weights``.

        Read tunable fields with ``params.get("name", self.name)`` and other
        fields from ``self``.
        """

    def __call__(
        self,
        *,
        params: dict | None = None,
        real: bool = False,
        **kwargs,
    ) -> dict:
        """
        Create the filter mask.

        Parameters
        ----------
        params : dict, optional
            Overrides for fields listed in :py:attr:`free_fields`.
        real : bool, default False
            Crop the mask and any sample weights to the ``rfftn`` half grid.
        **kwargs : dict
            Per-evaluation arguments such as ``shape`` and the chained ``data``.

        Returns
        -------
        dict
            ``data``, ``shape`` and optional ``data_weights``.

        Raises
        ------
        ValueError
            If ``params`` names a field outside :py:attr:`free_fields` or
            ``kwargs`` names an instance field.
        """
        params = {} if params is None else params
        unknown = set(params) - set(type(self).free_fields)
        if unknown:
            raise ValueError(
                f"{type(self).__name__} cannot tune {sorted(unknown)}; it exposes "
                f"{sorted(type(self).free_fields)}."
            )

        # Use params for per-call overrides of instance fields.
        shadowed = set(kwargs) & set(vars(self))
        if shadowed:
            raise ValueError(
                f"{type(self).__name__} takes {sorted(shadowed)} on the instance "
                f"or through params, not as a keyword. It exposes "
                f"{sorted(type(self).free_fields)} through params."
            )

        ret = self._evaluate(params=params, **kwargs)

        # Compose crops to the half grid after all stages run.
        if real:
            _crop_real_result(ret)
        return ret


class ChainTransform(ComposableFilter):
    """
    Transform the accumulated data and replace it with the result.

    Attributes
    ----------
    input_layout : {"grid", "tilt_stack"}
        Layout of the accumulated data passed to ``_evaluate``. Defaults to
        ``"grid"``. The result has the layout declared by ``layout``.
    """

    input_layout: ClassVar[FilterLayout] = "grid"


class Compose:
    """
    Multiply filter masks and replace the result at each chain transform.

    Parameters
    ----------
    transforms : sequence of ComposableFilter
        Filters, applied in order.

    Raises
    ------
    ValueError
        If an element is not a :py:class:`ComposableFilter`.
    """

    def __init__(self, transforms: Sequence[ComposableFilter]):
        for transform in transforms:
            if not isinstance(transform, ComposableFilter):
                raise ValueError(f"{transform} is not a child of {ComposableFilter}.")

        self.transforms = transforms

    @property
    def layout(self) -> FilterLayout | None:
        """Layout of the final result, or None for an empty chain."""
        return self.transforms[-1].layout if self.transforms else None

    def __call__(
        self,
        *,
        params: dict[int, dict] | None = None,
        real: bool = False,
        **kwargs,
    ) -> dict:
        """
        Evaluate the filter chain.

        Parameters
        ----------
        params : dict, optional
            Per-filter overrides keyed by position in ``transforms``.
        real : bool, default False
            Crop the final mask and any sample weights to the ``rfftn`` half grid.
        **kwargs : dict
            Per-evaluation arguments passed to every filter.

        Returns
        -------
        dict
            Final filter metadata with the accumulated JAX array in ``data``.
            ``data_weights`` carries the latest weights. A transform clears
            earlier weights. An empty chain returns ``{}``.

        Raises
        ------
        ValueError
            If ``params`` has a key outside the chain, or two filters have
            incompatible layouts.
        """
        import jax.numpy as jnp

        meta = {}
        if not len(self.transforms):
            return meta

        params = {} if params is None else params
        unknown = set(params) - set(range(len(self.transforms)))
        if unknown:
            raise ValueError(f"Parameter index {sorted(unknown)} is outside the chain.")

        # data_weights is an auxiliary channel used in normalization.
        layout, weights = None, None
        for index, transform in enumerate(self.transforms):
            replaces_data = isinstance(transform, ChainTransform)
            expected = transform.input_layout if replaces_data else transform.layout
            if layout is not None and layout != expected:
                raise ValueError(
                    f"{type(transform).__name__} expects {expected}, got {layout}."
                )

            step = {**kwargs, **meta}
            if weights is not None:
                step["data_weights"] = weights
            ret = transform(params=params.get(index), **step)

            # Convert filter outputs to JAX arrays for differentiation.
            if ret.get("data") is not None:
                ret["data"] = jnp.asarray(ret["data"])

            if replaces_data:
                weights = None
            else:
                prev_data = meta.get("data")
                if prev_data is not None:
                    ret["data"] = ret["data"] * prev_data

            weights = ret.get("data_weights", weights)
            layout, meta = transform.layout, ret

        if weights is not None:
            meta["data_weights"] = weights

        if real:
            _crop_real_result(meta)
        return meta
