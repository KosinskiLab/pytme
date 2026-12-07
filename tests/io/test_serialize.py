"""
Tests for HDF5 result serialization.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

from tme.io import HDF5Sink, deserialize, serialize


@pytest.fixture
def temp_file(tmp_path):
    def _make_temp(suffix=""):
        return str(tmp_path / f"test_file{suffix}")

    return _make_temp


@pytest.mark.parametrize("use_compression", [False, True])
def test_serialize_roundtrip(temp_file, use_compression):
    filename = temp_file(".h5")
    data = [
        np.array([1, 2, 3], dtype=np.int32),
        {"key1": np.array([4, 5]), "key2": 10},
        (1, "test"),
        np.zeros((10, 20), dtype=np.float32),
    ]

    serialize(filename, data, compression="gzip" if use_compression else None)
    loaded_data = deserialize(filename)

    assert len(loaded_data) == len(data)
    assert np.array_equal(loaded_data[0], data[0])
    assert np.array_equal(loaded_data[1]["key1"], data[1]["key1"])
    assert loaded_data[2] == data[2]
    assert np.array_equal(loaded_data[3], data[3])

    array, mapping, pair, zeros = loaded_data
    assert np.array_equal(array, data[0])
    assert np.array_equal(mapping["key1"], data[1]["key1"])
    assert pair == data[2]
    assert np.array_equal(zeros, data[3])


def test_hdf5_zero_dominated_array_roundtrip(temp_file):
    filename = temp_file(".h5")
    data = np.zeros((20, 20), dtype=np.float32)
    data[3, 4] = 1.5

    serialize(filename, [data])
    assert np.array_equal(deserialize(filename)[0], data)


def test_hdf5_loader_iterates_mapping_keys(temp_file):
    filename = temp_file(".h5")
    data = {"target": 3, "template": 4}
    serialize(filename, data)

    with deserialize(filename) as loader:
        assert list(loader) == list(data)
        assert {key: loader[key] for key in loader} == data


def test_serialization_ignores_filename_suffix(temp_file):
    filename = temp_file(".result")
    serialize(filename, (np.arange(3),))
    assert np.array_equal(deserialize(filename)[0], np.arange(3))


def test_serialize_creates_output_directory(tmp_path):
    filename = str(tmp_path / "nested" / "dir" / "out.hdf5")
    serialize(filename, (np.array([1, 2, 3]),))
    assert np.array_equal(deserialize(filename)[0], np.array([1, 2, 3]))


def test_hdf5_memmap_classification_skips_read(temp_file):

    class Spy(np.memmap):
        reads = 0

        def __eq__(self, other):
            type(self).reads += 1
            return super().__eq__(other)

        __hash__ = None

    path = temp_file(".mm")
    np.memmap(path, dtype="float32", mode="w+", shape=(64, 64))[:] = 0.0
    data = Spy(path, dtype="float32", mode="r", shape=(64, 64))

    serialize(temp_file(".h5"), (data,))
    assert Spy.reads == 0, "the memmap was read to compute a discarded flag"


def test_hdf5_arrays_use_compressed_datasets(temp_file):
    dense, sparse = np.ones((16, 16), np.float32), np.zeros((16, 16), np.float32)
    sparse[0, 0] = 1.0

    filename = temp_file(".h5")
    serialize(filename, (dense, sparse), compression="lzf")

    import h5py

    with h5py.File(filename, "r") as f:
        assert isinstance(f["value/item_0"], h5py.Dataset)
        assert isinstance(f["value/item_1"], h5py.Dataset)
        assert f["value/item_0"].compression == "lzf"
        assert f["value/item_1"].compression == "lzf"


def test_namedtuple_roundtrip_discards_python_type(temp_file):
    result_type = namedtuple("Anything", ("scores", "metadata"))
    metadata_type = namedtuple("SomethingElse", ("origin", "label"))
    written = result_type(
        np.arange(4, dtype=np.float32),
        metadata_type(np.arange(3), "run"),
    )

    filename = temp_file(".h5")
    serialize(filename, written)
    loader = deserialize(filename)
    loaded = loader.value

    assert loaded._fields == written._fields
    assert loaded.metadata._fields == written.metadata._fields
    assert loaded.metadata.label == "run"
    assert np.array_equal(loaded.scores, written.scores)
    loader.close()


def test_hdf5_loader_exposes_named_result_fields(temp_file):
    result_type = namedtuple("Result", ("scores", "label"))
    filename = temp_file(".h5")
    serialize(filename, result_type(np.arange(3), "run"))

    with deserialize(filename) as loader:
        assert "scores" in dir(loader)
        assert loader.scores is loader.value.scores
        assert loader.label == "run"
        assert "fields=('scores', 'label')" in repr(loader)

    assert "closed" in repr(loader)
    with pytest.raises(RuntimeError):
        _ = loader.scores


def test_hdf5_rejects_unknown_python_objects(temp_file):
    with pytest.raises(TypeError):
        serialize(temp_file(".h5"), [object()])


def test_hdf5_loader_rejects_unrelated_file(temp_file):
    import h5py

    filename = temp_file(".h5")
    with h5py.File(filename, "w") as handle:
        handle.create_dataset("data", data=np.arange(3))

    with pytest.raises(ValueError):
        deserialize(filename)


def test_hdf5_loader_rejects_a_legacy_pickle(temp_file):
    import pickle

    filename = temp_file(".pickle")
    with open(filename, "wb") as handle:
        pickle.dump((np.zeros(3),), handle)

    with pytest.raises(ValueError):
        deserialize(filename)


@pytest.mark.parametrize("compression", [None, "lzf"])
def test_hdf5_sink_commits_without_copy(temp_file, compression):
    filename = temp_file(".h5")
    result_type = namedtuple("Result", ("scores", "count"))

    with HDF5Sink(filename, compression=compression) as sink:
        scores = sink.allocate("scores", (200, 5), np.float32, -np.inf)
        scores[1:3] = 2.0
        sink.commit(result_type(scores, 7))

    import h5py

    with h5py.File(filename, "r") as handle:
        assert handle.attrs["format"] == "pytme-result"
        assert isinstance(handle.attrs["created_by"], str)
        stored = handle["value/scores"]
        assert stored.compression == compression
        assert stored.chunks == (128, 5)
        assert np.all(np.isneginf(stored[0]))
        assert np.all(stored[1:3] == 2.0)
        assert np.all(np.isneginf(stored[128:]))
        assert handle["value/count"][()] == 7


def test_hdf5_sink_skips_incomplete_result(temp_file):
    filename = temp_file(".h5")
    with pytest.raises(RuntimeError):
        with HDF5Sink(filename) as sink:
            sink.allocate("scores", (2, 2), np.float32, -np.inf)
            raise RuntimeError("failed run")

    assert not Path(filename).exists()
    assert not Path(f"{filename}.partial").exists()


@pytest.mark.parametrize(
    "value",
    [
        argparse.Namespace(**{"class": 1}),
        argparse.Namespace(_hidden=1),
    ],
)
def test_unreadable_name_rejected(temp_file, value):
    filename = temp_file(".h5")
    with pytest.raises(ValueError):
        serialize(filename, value)
    assert not Path(filename).exists()


def test_strings_round_trip(temp_file):
    result = namedtuple("Result", ("name", "names"))(
        np.str_("TS_01"), np.array(["a.mrc", "bé.mrc"])
    )
    filename = temp_file(".h5")
    serialize(filename, result)
    with deserialize(filename) as loaded:
        assert loaded.name == "TS_01"
        np.testing.assert_array_equal(loaded.names, ["a.mrc", "bé.mrc"])


def test_serialize_does_not_compress_by_default(temp_file):
    import h5py

    filename = temp_file(".h5")
    serialize(filename, (np.ones((16, 16), np.float32),))
    with h5py.File(filename, "r") as f:
        assert f["value/item_0"].compression is None
