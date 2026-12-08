"""
Serialize results as HDF5.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import json
import keyword
import os
from collections import namedtuple
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from os.path import exists
from pathlib import Path
from typing import Any

import numpy as np

from .. import version

__all__ = [
    "HDF5Loader",
    "HDF5Sink",
    "deserialize",
    "serialize",
]


def _is_namedtuple(value: object) -> bool:
    return isinstance(value, tuple) and hasattr(value, "_fields")


def _kind(group: Any) -> str | None:
    value = group.attrs.get("kind")
    return value.decode() if isinstance(value, bytes) else value


def _fields(group: Any) -> tuple[str, ...]:
    return tuple(json.loads(group.attrs["fields"]))


def _write_array(group: Any, name: str, value: object, compression: str | None) -> None:
    import h5py

    if name in group:
        existing = group[name]
        if (
            isinstance(value, h5py.Dataset)
            and value.file.id == group.file.id
            and existing.id == value.id
        ):
            return
        raise ValueError(f"HDF5 result field {name!r} already exists.")

    if isinstance(value, h5py.Dataset):
        if value.file.id == group.file.id:
            group[name] = value
            return
        value = value[...]

    kwargs = {}
    if np.ndim(value) > 0 and compression is not None:
        kwargs = {"chunks": True, "compression": compression}
    group.create_dataset(name, data=value, **kwargs)


def _check_fields(names: tuple[str, ...]) -> tuple[str, ...]:
    # Groups are read back as namedtuples, which refuse these names.
    bad = [
        n for n in names if not n.isidentifier() or keyword.iskeyword(n) or n[0] == "_"
    ]
    if bad:
        raise ValueError(f"Field names {bad} cannot be read back.")
    return names


def _write_group(group: Any, value: object, compression: str | None) -> None:
    names = None
    if isinstance(value, argparse.Namespace):
        names = tuple(vars(value))
    elif is_dataclass(value) and not isinstance(value, type):
        names = tuple(field.name for field in dataclass_fields(value))
    elif _is_namedtuple(value):
        names = tuple(value._fields)

    # Namespaces, dataclasses and namedtuples are all read back as namedtuples.
    if names is not None:
        names = _check_fields(names)
        group.attrs["kind"] = "namedtuple"
        group.attrs["fields"] = json.dumps(names)
        for name in names:
            _write_value(group, name, getattr(value, name), compression)
        return

    if isinstance(value, dict):
        group.attrs["kind"] = "mapping"
        group.attrs["length"] = len(value)
        for index, (key, item) in enumerate(value.items()):
            entry = group.create_group(f"item_{index}")
            _write_value(entry, "key", key, compression)
            _write_value(entry, "value", item, compression)
        return

    if isinstance(value, (list, tuple)):
        group.attrs["kind"] = "list" if isinstance(value, list) else "tuple"
        group.attrs["length"] = len(value)
        for index, item in enumerate(value):
            _write_value(group, f"item_{index}", item, compression)
        return

    raise TypeError(f"Cannot safely serialize {type(value).__name__}.")


def _write_value(group: Any, name: str, value: object, compression: str | None) -> None:
    import h5py

    if isinstance(value, Path):
        value = str(value)

    if isinstance(value, np.ndarray) and value.dtype.kind == "U":
        group.create_dataset(
            name, data=value.astype(object), dtype=h5py.string_dtype("utf-8")
        )
        return

    if isinstance(value, str):
        group.create_dataset(name, data=str(value), dtype=h5py.string_dtype("utf-8"))
        return

    if isinstance(value, (np.ndarray, np.generic, h5py.Dataset)):
        _write_array(group, name, value, compression)
        return

    if isinstance(value, (bool, int, float)):
        group.create_dataset(name, data=value)
        return

    child = group.create_group(name)
    if value is None:
        child.attrs["kind"] = "none"
        return
    _write_group(child, value, compression)


def _read_value(node: Any):
    import h5py

    if isinstance(node, h5py.Dataset):
        if node.ndim > 0 and h5py.check_string_dtype(node.dtype):
            return np.asarray(node.asstr()[...], dtype=str)
        if node.ndim > 0:
            return node
        value = node[()]
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value.item() if isinstance(value, np.generic) else value

    kind = _kind(node)
    if kind == "none":
        return None
    if kind == "namedtuple":
        fields = _fields(node)
        result_type = namedtuple("Result", fields)
        return result_type(*(_read_value(node[field]) for field in fields))
    if kind == "mapping":
        ret = {}
        for index in range(int(node.attrs["length"])):
            entry = node[f"item_{index}"]
            ret[_read_value(entry["key"])] = _read_value(entry["value"])
        return ret
    if kind in ("list", "tuple"):
        values = [
            _read_value(node[f"item_{index}"])
            for index in range(int(node.attrs["length"]))
        ]
        return values if kind == "list" else tuple(values)
    raise ValueError(f"Unknown HDF5 value kind {kind!r} at {node.name}.")


class HDF5Loader:
    """Lazy, context-managed view of a pytme HDF5 result."""

    def __init__(self, filename: str):
        import h5py

        if not exists(filename):
            raise FileNotFoundError(f"File not found: {filename}")
        if not h5py.is_hdf5(filename):
            raise ValueError(
                f"{filename} is not an HDF5 file. Pickle results from pytme 0.3 "
                "are no longer read, see Changes in version 1.0 in the documentation."
            )
        self.filename = filename
        self._file = h5py.File(filename, "r")
        if self._file.attrs.get("format") != "pytme-result":
            self.close()
            raise ValueError(f"{filename} is an HDF5 file, but not a pytme result.")
        self._value = _read_value(self._file["value"])

    @property
    def value(self):
        """The root value, with array leaves kept lazy."""
        if self._file is None:
            raise RuntimeError("HDF5Loader has been closed")
        return self._value

    def __enter__(self):
        return self

    def __repr__(self) -> str:
        state = "closed" if self._file is None else "open"
        fields = getattr(self._value, "_fields", None)
        structure = (
            f"fields={fields!r}"
            if fields is not None
            else f"root={type(self._value).__name__}"
        )
        return f"HDF5Loader({self.filename!r}, {state}, {structure})"

    def __dir__(self) -> list[str]:
        fields = getattr(self._value, "_fields", ())
        return sorted({*super().__dir__(), *fields})

    def __getattr__(self, name: str):
        value = self.__dict__.get("_value")
        if value is not None and name in getattr(value, "_fields", ()):
            if self._file is None:
                raise RuntimeError("HDF5Loader has been closed")
            return getattr(value, name)
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any):
        self.close()

    def close(self):
        """Close the underlying HDF5 file."""
        try:
            if self._file is not None:
                self._file.close()
            self._file = None
        except Exception:
            pass

    def __getitem__(self, index: Any):
        return self.value[index]

    def __len__(self):
        return len(self._value)

    def __iter__(self):
        return iter(self.value)


class HDF5Sink:
    """HDF5 result written atomically to ``filename`` on :meth:`~tme.io.serialize.HDF5Sink.commit`."""

    def __init__(self, filename: str, compression: str | None = None):
        self.filename = Path(filename)
        self.partial = self.filename.with_name(f"{self.filename.name}.partial")
        self.compression = compression
        self._file = None
        self._root = None
        self._committed = False

    def __enter__(self):
        import h5py

        self.filename.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.partial, "w")
        self._file.attrs["format"] = "pytme-result"
        self._file.attrs["created_by"] = version()
        self._root = self._file.create_group("value")
        return self

    def allocate(
        self, name: str, shape: tuple[int, ...], dtype: Any, fill: int | float
    ):
        """Create a writable dataset in the result root."""
        # Chunks make sure we do not read the entire file each time.
        kwargs = {"chunks": tuple(max(1, min(128, int(n))) for n in shape)}
        if self.compression is not None:
            kwargs["compression"] = self.compression
        return self._root.create_dataset(
            name,
            shape=tuple(shape),
            dtype=dtype,
            fillvalue=fill,
            **kwargs,
        )

    def commit(self, value: object) -> None:
        """Write the remaining leaves and publish the completed result."""
        _write_group(self._root, value, self.compression)
        self._file.flush()
        self._file.close()
        self._file = None
        self._root = None
        os.replace(self.partial, self.filename)
        self._committed = True

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any):
        if self._file is not None:
            self._file.close()
            self._file = None
            self._root = None
        if not self._committed:
            try:
                self.partial.unlink()
            except FileNotFoundError:
                pass


def serialize(filename: str, data: object, compression: str | None = None) -> None:
    """
    Write ``data`` to HDF5 atomically.

    Parameters
    ----------
    filename : str
        Output path. Nothing appears there unless the write completes.
    data : object
        Arrays, strings and scalars nested in namedtuples, dataclasses,
        namespaces, dicts, lists or tuples.
    compression : str, optional
        h5py dataset filter, ``None`` disables compression.
    """
    with HDF5Sink(filename, compression=compression) as sink:
        sink.commit(data)


def deserialize(filename: str) -> HDF5Loader:
    """
    Open an HDF5 result lazily.

    Parameters
    ----------
    filename : str
        Path to a result written by :func:`serialize` or :class:`HDF5Sink`.

    Returns
    -------
    HDF5Loader

    Examples
    --------
    >>> with deserialize("scores.hdf5") as result:
    ...     peak = np.asarray(result.scores[:10, :10, :10])
    """
    return HDF5Loader(filename)
