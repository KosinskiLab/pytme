"""
Tests for the memory ``--memory-scaling`` is a fraction of.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
import sys
import warnings

import pytest

from tme.cli import _common as cli
from tme.runtime import memory


class _Device:
    def __init__(self, limit: int | None = None, platform: str = "cpu"):
        self._limit = limit
        self.platform = platform

    def memory_stats(self):
        if self._limit is None:
            raise RuntimeError("this device keeps no allocator stats")
        return {"bytes_limit": self._limit}


def test_host_memory_exceeds_free_memory(monkeypatch):
    monkeypatch.setattr(memory, "_cgroup_memory_limit", lambda: None)
    try:
        free = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, AttributeError, OSError):
        pytest.skip("this platform does not report free memory")
    assert memory.host_memory() > free


@pytest.mark.skipif(sys.platform != "win32", reason="requires the Windows memory API")
def test_windows_host_memory_reports_physical_memory():
    assert memory.host_memory() > 0


def test_accelerator_memory_limits_are_summed():
    devices = [_Device(4 << 30), _Device(6 << 30)]
    assert cli._available_memory(devices) == (10 << 30)


def test_emulated_devices_count_host_memory_once(monkeypatch):
    monkeypatch.setattr(memory, "host_memory", lambda: 8 << 30)
    one = cli._available_memory([_Device()])
    assert cli._available_memory([_Device() for _ in range(4)]) == one
    assert one == 8 << 30


def test_memory_combines_host_and_devices(monkeypatch):
    monkeypatch.setattr(memory, "host_memory", lambda: 8 << 30)
    devices = [_Device(4 << 30), _Device(), _Device()]
    assert cli._available_memory(devices) == 12 << 30


def test_unknown_host_memory_warns_and_defaults_32_gib(monkeypatch):
    monkeypatch.setattr(memory, "host_memory", lambda: None)
    with pytest.warns(UserWarning):
        assert cli._available_memory([_Device()]) == 32 << 30


def _cgroup(tmp_path, entry, files):
    proc = tmp_path / "cgroup"
    proc.write_text(entry + "\n")
    root = tmp_path / "fs"
    for name, value in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(value + "\n")
    return str(proc), str(root)


def test_slurm_memory_uses_job_allocation(tmp_path):
    proc, root = _cgroup(
        tmp_path,
        "0::/system.slice/slurmstepd.scope/job_7/step_batch/user/task_0",
        {
            "system.slice/slurmstepd.scope/job_7/memory.max": str(128 << 30),
            "system.slice/slurmstepd.scope/job_7/step_batch/memory.max": "max",
            "system.slice/slurmstepd.scope/job_7/step_batch/user/task_0/memory.max": "max",
        },
    )
    assert memory._cgroup_memory_limit(proc, root) == 128 << 30


def test_cgroup_uses_tightest_ancestor(tmp_path):
    proc, root = _cgroup(
        tmp_path,
        "0::/job_7/step_0",
        {"job_7/memory.max": str(64 << 30), "job_7/step_0/memory.max": str(96 << 30)},
    )
    assert memory._cgroup_memory_limit(proc, root) == 64 << 30


def test_cgroup_v1_uses_memory_controller(tmp_path):
    proc, root = _cgroup(
        tmp_path,
        "11:cpuset:/pinned\n4:memory:/slurm/uid_1/job_7",
        {
            "memory/pinned/memory.limit_in_bytes": str(1 << 30),
            "memory/slurm/uid_1/job_7/memory.limit_in_bytes": str(32 << 30),
        },
    )
    assert memory._cgroup_memory_limit(proc, root) == 32 << 30


def test_unlimited_cgroup_has_no_limit(tmp_path):
    proc, root = _cgroup(tmp_path, "0::/user.slice", {"user.slice/memory.max": "max"})
    assert memory._cgroup_memory_limit(proc, root) is None


def test_missing_cgroup_has_no_limit(tmp_path):
    assert memory._cgroup_memory_limit(str(tmp_path / "absent"), str(tmp_path)) is None


@pytest.mark.parametrize("limit_gib, expected_gib", [(1, 1), (64, 8)])
def test_host_memory_capped_by_cgroup(monkeypatch, limit_gib, expected_gib):
    sysconf = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 1 << 21}
    monkeypatch.setattr(os, "sysconf", sysconf.__getitem__, raising=False)
    monkeypatch.setattr(memory, "_cgroup_memory_limit", lambda: limit_gib << 30)
    assert memory.host_memory() == expected_gib << 30


@pytest.mark.parametrize("platform,warned", [("gpu", 1), ("cpu", 0)])
def test_unlimited_accelerator_warns(platform, warned, monkeypatch):
    monkeypatch.setattr(memory, "host_memory", lambda: 8 << 30)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cli._available_memory([_Device(platform=platform), _Device(platform=platform)])
    assert len(caught) == 2 * warned
