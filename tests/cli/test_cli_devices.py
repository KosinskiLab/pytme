"""
Tests for the ``-n`` device flag.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse
import os

import pytest

from tme.cli import _common as cli
from tme.cli._common import DeviceSpec

MODULE = os.path.abspath(__file__)


@pytest.fixture(autouse=True)
def clear_device_export_cache():
    DeviceSpec.export.cache_clear()
    yield
    DeviceSpec.export.cache_clear()


@pytest.mark.parametrize(
    "value,want",
    [
        ("auto", DeviceSpec()),
        ("cpu", DeviceSpec(platform="cpu")),
        ("cpu:8", DeviceSpec(platform="cpu", count=8)),
        ("gpu", DeviceSpec(platform="gpu")),
        ("gpu:2", DeviceSpec(platform="gpu", count=2)),
        ("gpu-indices:0,2", DeviceSpec(platform="gpu", indices=(0, 2))),
        ("GPU-Indices:3", DeviceSpec(platform="gpu", indices=(3,))),
    ],
)
def test_device_spec_formats(value, want):
    assert cli.check_devices(value) == want


@pytest.mark.parametrize(
    "want",
    [
        DeviceSpec(),
        DeviceSpec(platform="cpu"),
        DeviceSpec(platform="cpu", count=8),
        DeviceSpec(platform="gpu"),
        DeviceSpec(platform="gpu", count=2),
        DeviceSpec(platform="gpu", indices=(0, 2)),
        DeviceSpec(platform="gpu", indices=(3,)),
    ],
)
def test_device_spec_string_roundtrip(want):
    assert cli.check_devices(str(want)) == want


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "foo",
        "16",
        "cpu:0",
        "cpu:1.5",
        "gpu:x",
        "tpu:2",
        "-1",
        "gpu-indices:",
        "gpu-indices:0,0",
        "gpu-indices:x",
    ],
)
def test_invalid_device_spec_rejected(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.check_devices(bad)


def test_device_indices_use_visible_selection(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    cli.check_devices("gpu-indices:1,3").export()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,7"


def test_cards_default_to_machine_devices(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cli.check_devices("gpu-indices:1,3").export()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,3"


def test_device_outside_allocation_rejected(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    with pytest.raises(ValueError):
        cli.check_devices("gpu-indices:3").export()


@pytest.mark.parametrize("value", ["auto", "cpu:8", "gpu"])
def test_unindexed_devices_preserve_environment(monkeypatch, value):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    cli.check_devices(value).export()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5"


@pytest.mark.parametrize(
    "visible,want",
    [("4,5,6,7", "4,5"), (None, "0,1"), ("GPU-a,GPU-b,GPU-c", "GPU-a,GPU-b")],
)
def test_device_count_hides_unused_devices(monkeypatch, visible, want):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    cli.check_devices("gpu:2").export()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == want


def test_device_count_preserves_empty_selection(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    cli.check_devices("gpu:2").export()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def _parsed(argv):
    from tme.cli.match import get_parser

    parser = get_parser()
    args, _ = parser.parse_known_args(["-m", MODULE, "-i", MODULE, "-a", "7", *argv])
    return args.devices


def test_legacy_device_flags_rejected():
    from tme.cli.match import get_parser

    parser = get_parser()
    complete = ["-m", MODULE, "-i", MODULE, "-a", "7"]
    assert parser.parse_args(complete).devices is not None
    for gone in (["--gpu-indices", "0,2"], ["--processes", "3"]):
        with pytest.raises(SystemExit):
            parser.parse_args([*complete, *gone])


def test_default_device_is_auto():
    assert _parsed([]) == DeviceSpec()


def test_unavailable_platform_raises_value_error():
    import jax

    if any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("this machine has a GPU")

    with pytest.raises(ValueError):
        cli.setup_devices(cli.check_devices("gpu"))


def test_auto_selects_all_visible_devices():
    import jax

    assert cli.setup_devices(DeviceSpec()) == tuple(jax.devices())


class _Affinity:
    def __init__(self, monkeypatch, allowed):
        self.allowed, self.pinned = set(allowed), None
        monkeypatch.setattr(
            os, "sched_getaffinity", lambda pid: self.allowed, raising=False
        )
        monkeypatch.setattr(os, "sched_setaffinity", self._set, raising=False)

    def _set(self, pid, cores):
        self.pinned = set(cores)


def test_cpu_count_pins_allowed_cores(monkeypatch):
    affinity = _Affinity(monkeypatch, [64, 65, 2, 3, 0, 1])
    assert cli._pin_cores(4) == 4
    assert affinity.pinned == {0, 1, 2, 3}


def test_unspecified_cpu_count_preserves_affinity(monkeypatch):
    affinity = _Affinity(monkeypatch, range(8, 40))
    assert cli._pin_cores(None) == 32
    assert affinity.pinned is None


def test_cpu_count_exceeding_affinity_rejected(monkeypatch):
    _Affinity(monkeypatch, range(4))
    with pytest.raises(ValueError):
        cli._pin_cores(5)


def test_cpu_count_without_affinity_sets_device_count(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert cli._pin_cores(None) == 6
    assert cli._pin_cores(4) == 4


@pytest.fixture
def configured(monkeypatch):
    import jax

    from tme.runtime import shard

    seen = {}
    monkeypatch.setattr(
        jax.config, "update", lambda name, value: seen.update({name: value})
    )
    monkeypatch.setattr(
        shard, "resolve_devices", lambda devices: tuple(f"cpu{i}" for i in range(16))
    )
    monkeypatch.delenv("JAX_NUM_CPU_DEVICES", raising=False)
    _Affinity(monkeypatch, range(32))
    return seen


@pytest.mark.parametrize("cores,devices", [(24, 3), (16, 2), (15, 1), (1, 1)])
def test_cpu_count_sets_affinity_and_devices(configured, cores, devices):
    found = cli.setup_devices(cli.check_devices(f"cpu:{cores}"))
    assert configured["jax_num_cpu_devices"] == devices
    assert len(found) == 16


def test_cpu_alone_and_auto_use_every_allowed_core(configured):
    cli.setup_devices(cli.check_devices("cpu"))
    assert configured["jax_num_cpu_devices"] == 4
    configured.clear()
    cli.setup_devices(cli.check_devices("auto"))
    assert configured["jax_num_cpu_devices"] == 4


@pytest.mark.parametrize(
    "value,want", [("cpu", "cpu"), ("cpu:8", "cpu"), ("auto", None)]
)
def test_cpu_run_skips_other_backends(configured, monkeypatch, value, want):
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    cli.setup_devices(cli.check_devices(value))
    assert configured.get("jax_platforms") == want


def test_jax_platforms_environment_override(configured, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cuda,cpu")
    cli.setup_devices(cli.check_devices("cpu"))
    assert "jax_platforms" not in configured


def test_jax_cpu_count_environment_override(configured, monkeypatch):
    monkeypatch.setenv("JAX_NUM_CPU_DEVICES", "4")
    cli.setup_devices(cli.check_devices("cpu:32"))
    assert "jax_num_cpu_devices" not in configured


@pytest.mark.parametrize("given, expected", [(None, "0.9"), ("0.5", "0.5")])
def test_start_devices_respects_memory_fraction_override(monkeypatch, given, expected):
    import logging

    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", given or "unset")
    if given is None:
        monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION")
    monkeypatch.setattr(cli, "setup_devices", lambda spec: ("device",))
    monkeypatch.setattr(cli, "setup_jax_cache", lambda: None)
    monkeypatch.setattr(cli, "print_entry", lambda logger: None)

    args = argparse.Namespace(devices=cli.check_devices("cpu"))
    cli.start_devices(args, logging.getLogger("test"))

    assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == expected


@pytest.mark.parametrize("indices, expected", [("1,0", "5,4"), ("1", "5")])
def test_repeated_start_devices_preserves_visible_selection(
    monkeypatch, indices, expected
):
    import logging

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setattr(cli, "setup_devices", lambda spec: ("device",))
    monkeypatch.setattr(cli, "setup_jax_cache", lambda: None)
    monkeypatch.setattr(cli, "print_entry", lambda logger: None)

    for _ in range(2):
        args = argparse.Namespace(devices=cli.check_devices(f"gpu-indices:{indices}"))
        assert cli.start_devices(args, logging.getLogger("test")) == (("device",), None)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == expected
