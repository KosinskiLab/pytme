"""
Spreading a run's work over several devices.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from math import gcd
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "Replicated",
    "place",
    "resolve_devices",
    "split_workers",
    "stream",
]


def resolve_devices(devices: bool | int | str | Sequence[jax.Device]) -> tuple:
    """
    Devices a run distributes over.

    Parameters
    ----------
    devices : bool or int or str or sequence
        ``True`` for every device the backend addresses, an int for that many of
        them, a platform name for every device of that platform, or the devices
        themselves.

    Returns
    -------
    tuple
        At least one device.

    Raises
    ------
    ValueError
        If more devices were asked for than the backend addresses, or if ``devices``
        is empty or of an unsupported type.
    """
    if devices is True:
        return tuple(jax.devices())

    if isinstance(devices, str):
        # A platform jax has no backend for at all raises RuntimeError out of XLA.
        try:
            found = tuple(jax.devices(devices))
        except RuntimeError:
            found = ()
        if not found:
            raise ValueError(f"No {devices} device is addressable.")
        return found

    if isinstance(devices, int) and not isinstance(devices, bool):
        found = jax.devices()
        if devices < 1 or devices > len(found):
            raise ValueError(
                f"Asked for {devices} devices, {len(found)} are addressable. "
                "CPU devices are emulated and their count is fixed before jax "
                "initialises, through JAX_NUM_CPU_DEVICES=n."
            )
        return tuple(found[:devices])

    if isinstance(devices, Sequence) and len(devices):
        return tuple(devices)

    raise ValueError(
        "devices has to be True, a device count, a platform name or a non-empty "
        f"sequence of devices, got {devices!r}."
    )


def split_workers(
    n_chunks: int, n_workers: int, uniform: bool = True, split_rotations: bool = True
) -> tuple[int, int]:
    """
    How to spend ``n_workers`` on ``n_chunks``, as ``(n_outer, n_inner)``.

    Parameters
    ----------
    n_chunks : int
        Number of target chunks the plan holds.
    n_workers : int
        Concurrent workers the work is spread over.
    uniform : bool, default True
        Whether every chunk costs the same.
    split_rotations : bool, default True
        Whether workers may share a chunk by splitting its rotations.

    Returns
    -------
    tuple of int
        ``(n_outer, n_inner)``, whose product is ``n_workers`` unless rotation splitting
        is off and chunks are fewer than workers.

    Raises
    ------
    ValueError
        If either count is below one.
    """
    n_chunks, n_workers = int(n_chunks), int(n_workers)
    if n_chunks < 1 or n_workers < 1:
        raise ValueError(
            f"Need at least one chunk and one worker, got {n_chunks} and {n_workers}."
        )

    if not split_rotations:
        return min(n_chunks, n_workers), 1
    if uniform:
        n_outer = gcd(n_chunks, n_workers)
    else:
        n_outer = max(
            d for d in range(1, n_workers + 1) if not n_workers % d and d <= n_chunks
        )
    return n_outer, n_workers // n_outer


def _collect(state: Any) -> Any:
    """Pull a state to host and release the device buffers it held."""
    leaves = jax.tree.leaves(state)
    host = jax.tree.map(np.asarray, state)
    for leaf in leaves:
        if hasattr(leaf, "delete") and not leaf.is_deleted():
            leaf.delete()
    return host


def stream(
    dispatches: Sequence[Any],
    ring: Sequence[jax.Device | None],
    launch: Callable,
    prepare: Callable | None = None,
) -> Iterator[tuple[Any, Any]]:
    """
    Yield ``(dispatch, result)`` as results land, keeping every device fed.

    Parameters
    ----------
    dispatches : sequence
        Every dispatch, in order, handed to ``launch`` and yielded back with its
        result.
    ring : sequence
        Devices to spread over. A single ``None`` for the undistributed path.
    launch : callable
        ``launch(dispatch, device)``, or ``launch(dispatch, device, prepared)``
        when ``prepare`` is given, returning the dispatched state. Runs on a
        thread per slot, so it may block until the device has taken the work.
    prepare : callable, optional
        ``prepare(dispatch)``, host-only work such as reading the chunk. Runs on a
        worker thread up to ``len(ring)`` dispatches ahead and must not touch a
        device.

    Yields
    ------
    tuple
        The dispatch and its result on the host, in the order the results land.
    """
    pending: dict[int, tuple[Any, Future]] = {}
    ahead: dict[int, Future] = {}

    dispatched = 0
    pool = None if prepare is None else ThreadPoolExecutor(max_workers=1)

    # XLA enqueues from the calling thread, so inline launches would serialise the ring.
    launchers = ThreadPoolExecutor(max_workers=max(1, len(ring)))

    # Blocking on the slot thread lets the caller wake on whichever device lands first.
    def launched(*args) -> Any:
        state = jax.block_until_ready(launch(*args))
        # The host copy starts here, before the caller collects the state.
        jax.copy_to_host_async(state)
        return state

    def prepared(index: int) -> Any:
        if pool is None:
            return None

        for ahead_index in range(index, min(index + 1 + len(ring), len(dispatches))):
            if ahead_index not in ahead:
                ahead[ahead_index] = pool.submit(prepare, dispatches[ahead_index])
        return ahead.pop(index).result()

    def fill(slot: int) -> None:
        nonlocal dispatched
        if dispatched >= len(dispatches):
            return
        index = dispatched
        dispatched += 1
        dispatch = dispatches[index]
        if pool is None:
            future = launchers.submit(launched, dispatch, ring[slot])
        else:
            future = launchers.submit(launched, dispatch, ring[slot], prepared(index))
        pending[slot] = (dispatch, future)

    try:
        for slot in range(min(len(ring), len(dispatches))):
            fill(slot)

        while pending:
            wait([f for _, f in pending.values()], return_when=FIRST_COMPLETED)
            landed = []
            for slot, (dispatch, future) in list(pending.items()):
                if not future.done():
                    continue

                # Refill before yielding so devices stay busy while the caller works.
                host = _collect(future.result())
                del pending[slot]
                fill(slot)
                landed.append((dispatch, host))

            yield from landed
    finally:
        launchers.shutdown(wait=True)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


class Replicated:
    """Arrays copied once to each device, to the default device for ``None``."""

    def __init__(self, **arrays):
        self._arrays = arrays
        self._placed = {}

    def __call__(self, device: jax.Device | None) -> dict:
        """The arrays as ``device`` holds them, keyed as they were given."""
        key = None if device is None else id(device)
        if key not in self._placed:
            self._placed[key] = {
                name: None if value is None else place(value, device)
                for name, value in self._arrays.items()
            }
        return self._placed[key]


def place(tree: Any, device: jax.Device | None):
    """Place ``tree`` on ``device``, or on the default device if ``device`` is None."""
    if device is None:
        return jax.tree.map(jnp.asarray, tree)
    return jax.device_put(tree, device)
