"""
Tests for the Fourier transform helpers and the optional cuFFT library.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme.core.fourier import (
    correlate_at,
    correlation_layout,
    inverse_scale,
    irfftn_at,
    multiplicity,
    pad_to,
    phase_ramp,
    physical,
    rfftn_at,
)
from tme.core.geometry import Geometry
from tme.core.transform import half_grid


def test_pad_to_places_input_at_origin():
    x = jnp.ones((3, 3))
    out = pad_to(x, (5, 5))
    assert out.shape == (5, 5)
    assert jnp.allclose(out[:3, :3], 1.0) and jnp.allclose(out[3:, :], 0.0)


@pytest.mark.parametrize("delta", [(0.0, 0.0), (1.0, -2.0), (3.0, 5.0)])
def test_integer_shift_matches_roll(delta):
    x = jax.random.normal(jax.random.key(1), (16, 16))
    spectrum = rfftn_at(x, x.shape) * inverse_scale(x.shape)
    got = irfftn_at(spectrum * phase_ramp(x.shape, jnp.asarray(delta)), x.shape)
    want = jnp.roll(x, tuple(int(d) for d in delta), axis=(0, 1))
    assert jnp.allclose(got, want, atol=1e-4)


def test_fractional_shift_derivatives():
    x = jax.random.normal(jax.random.key(2), (16, 16))
    spectrum = rfftn_at(x, x.shape)

    def f(d):
        return jnp.sum(
            irfftn_at(spectrum * phase_ramp(x.shape, d), x.shape) ** 2
            * jnp.arange(16)[:, None]
        )

    h = jax.hessian(f)(jnp.zeros(2))
    assert jnp.any(jnp.abs(h) > 1e-8), "phase ramp must give non-degenerate curvature"


def test_frequency_list_phase_ramp_matches_grid():
    shape = (12, 10, 9)
    rshape = shape[:-1] + (shape[-1] // 2 + 1,)
    index = jnp.asarray(half_grid(shape))
    delta = jnp.asarray([1.3, -2.7, 0.45])
    on_list = phase_ramp(shape, delta, index).reshape(rshape)
    assert jnp.allclose(on_list, phase_ramp(shape, delta), atol=1e-5)

    deltas = jnp.asarray([[1.3, -2.7, 0.45], [-0.6, 0.2, 3.1], [2.25, 1.8, -1.05]])
    batched = phase_ramp(shape, deltas, index)
    single = jnp.stack([phase_ramp(shape, d, index) for d in deltas])
    assert batched.shape == (3, index.shape[0])
    assert jnp.allclose(batched, single, atol=1e-6)


@pytest.mark.parametrize(
    "shape", [(16, 16, 16), (15, 15, 15), (16, 12, 10), (16, 16), (9, 8)]
)
def test_multiplicity_satisfies_parseval(shape):
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=shape), rng.normal(size=shape)
    index = half_grid(shape)
    product = (np.conj(np.fft.rfftn(a)) * np.fft.rfftn(b)).reshape(-1)
    got = float(np.sum(np.asarray(multiplicity(index, shape)) * product.real)) / a.size
    assert got == pytest.approx(float((a * b).sum()), rel=1e-6)


def test_multiplicity_one_on_self_mirror_planes():
    even = np.array([[1, 0, 0], [0, 3, 0], [0, 0, 8], [0, 0, 7], [5, 5, 8]])
    odd = np.array([[1, 0, 0], [0, 3, 0], [0, 0, 7], [0, 0, 1], [5, 5, 7]])
    assert np.asarray(multiplicity(even, (16, 16, 16))).tolist() == [1, 1, 1, 2, 1]
    assert np.asarray(multiplicity(odd, (16, 16, 15))).tolist() == [1, 1, 2, 2, 2]


def test_physical_frequency_divides_by_each_axis():
    got = np.asarray(physical(np.array([[8, -6, 5]]), (16, 12, 10)))
    assert np.allclose(got, [[0.5, -0.5, 0.5]])


def test_inverse_and_scale_dispatch_together():
    for shape, box in (((16, 16), (4, 4)), ((20, 18, 16), (5, 4, 3))):
        g = Geometry.build(shape, box, pad_target=True)
        x = jax.random.normal(jax.random.key(0), g.fast_shape)
        shape = g.fast_shape
        got = irfftn_at(rfftn_at(x, shape) * inverse_scale(shape), shape)
        assert jnp.allclose(got, x, atol=1e-4), shape


def test_fallback_inverse_scale_is_one():
    from tme.core.fourier import _cufft_inverse

    g = Geometry.build((16, 16, 16), (4, 4, 4))
    total = g.fast_shape[0] * g.fast_shape[1] * g.fast_shape[2]
    from tme.core.fourier import _host_transforms

    if _cufft_inverse() is None and _host_transforms() is None:
        assert inverse_scale(g.fast_shape) == 1.0
    else:
        assert inverse_scale(g.fast_shape) == pytest.approx(1.0 / total)


@pytest.mark.parametrize("batch_shape", [(3,), (2, 3)])
def test_cuda_inverse_rebinds_scratch_for_cached_plans(batch_shape: tuple[int, ...]):
    import tme.core.fourier as mod

    if not mod._has_cuda():
        pytest.skip("CUDA required")
    if mod._library("cuda") is None:
        pytest.skip("Optional cuFFT handler unavailable")
    inverse = mod._cufft_inverse()
    assert inverse is not None, "Built cuFFT handler failed its round-trip check"

    for shape in ((8, 8, 8), (7, 9, 11)):
        x = jax.random.normal(
            jax.random.key(0), (*batch_shape, *shape), dtype=jnp.float32
        )
        ft = jnp.fft.rfftn(x, axes=(-3, -2, -1)) / float(np.prod(shape))
        direct = jax.jit(lambda spectra: inverse(spectra, shape))
        vmapped = jax.jit(jax.vmap(lambda spectrum: inverse(spectrum, shape)))
        for apply in (direct, vmapped):
            # Dispatch twice before waiting to hit the cache with fresh scratch.
            first, second = apply(ft), apply(ft)
            assert first.shape == x.shape
            np.testing.assert_allclose(first, x, atol=1e-4)
            np.testing.assert_allclose(second, x, atol=1e-4)


def test_roundtrip_check_traces_on_first_call():
    from tme.core.fourier import _round_trips

    def inverse(ft: jax.Array, shape: tuple[int, ...]) -> jax.Array:
        return jnp.fft.irfftn(ft, s=shape, norm="forward")

    @jax.jit
    def traced(x: jax.Array) -> jax.Array:
        assert _round_trips(inverse)
        return x

    assert traced(jnp.asarray(1.0)) == 1.0


def test_transform_2d_skips_custom_call(monkeypatch):
    import tme.core.fourier as mod

    def trap(ft, shape):
        raise AssertionError("2D reached the custom call")

    monkeypatch.setattr(mod, "_cufft_inverse", lambda: trap)
    monkeypatch.setattr(mod, "_host_transforms", lambda: None)

    g = Geometry.build((16, 16), (4, 4), pad_target=True)
    shape = g.fast_shape
    assert mod.inverse_scale(shape) == 1.0, (
        "2D must not be scaled for an unnormalised inverse"
    )
    x = jax.random.normal(jax.random.key(0), shape)
    got = mod.irfftn_at(mod.rfftn_at(x, shape) * mod.inverse_scale(shape), shape)
    assert jnp.allclose(got, x, atol=1e-4)

    with pytest.raises(AssertionError, match="reached the custom call"):
        g3 = Geometry.build((8, 8, 8), (2, 2, 2), pad_target=True)
        mod.irfftn_at(rfftn_at(jnp.zeros(g3.fast_shape), g3.fast_shape), g3.fast_shape)


class TestWhereTheLibraryLives:
    @pytest.fixture
    def locations(self, monkeypatch, tmp_path):
        import tme._ffi as ffi

        installed, cached = tmp_path / "site" / "_ffi", tmp_path / "cache" / "fft"
        installed.mkdir(parents=True)
        cached.mkdir(parents=True)
        monkeypatch.setattr(ffi, "package_dir", lambda: installed)
        monkeypatch.setattr(ffi, "cache_dir", lambda: cached)
        return installed, cached

    def test_installed_library_preferred(self, locations):
        import tme._ffi as ffi

        installed, cached = locations
        (cached / ffi.filename()).write_bytes(b"cached")
        assert ffi.locate() == cached / ffi.filename()

        (installed / ffi.filename()).write_bytes(b"installed")
        assert ffi.locate() == installed / ffi.filename()

    def test_locate_returns_none_when_library_is_missing(self, locations):
        import tme._ffi as ffi

        assert ffi.locate() is None

    def test_on_demand_build_preserves_install(self, locations, monkeypatch):
        import subprocess

        import tme._ffi as ffi
        from tme.core import fourier

        installed, cached = locations
        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)

        def succeeding(output, cxx=None):
            output.write_bytes(b"not really a library")
            return subprocess.CompletedProcess([], 0, "", "")

        monkeypatch.setattr("tme._ffi.build.build", succeeding)

        built = fourier._library("cuda")
        assert built == str(cached / ffi.filename())
        assert not list(installed.iterdir()), "the install must be untouched"

    def test_prebuilder_prefers_install(self, locations):
        import tme._ffi as ffi

        installed, _ = locations
        assert ffi.install_target() == installed / ffi.filename()

    def test_prebuilder_readonly_install_fallback(self, locations, monkeypatch):
        import tme._ffi as ffi

        installed, cached = locations
        access = os.access

        def readonly_install(path, mode):
            if path == installed and mode == os.W_OK:
                return False
            return access(path, mode)

        monkeypatch.setattr(os, "access", readonly_install)
        assert ffi.install_target() == cached / ffi.filename()

    def test_library_name_includes_cache_key(self, locations):
        import jaxlib

        import tme._ffi as ffi

        assert jaxlib.__version__ in ffi.filename()
        assert all(path.name == ffi.filename() for path in ffi.candidates())

    def test_library_name_follows_cuda_install(self, monkeypatch):
        import tme._ffi as ffi
        from tme._ffi import build as builder

        names = set()
        for lib in ("/venv12/nvidia/cufft/lib", "/venv13/nvidia/cu13/lib"):
            monkeypatch.setattr(builder, "_flags", lambda lib=lib: ([], [f"-L{lib}"]))
            names.add(ffi.filename())
        assert len(names) == 2

    @pytest.mark.parametrize("enabled", [True, False])
    def test_user_site_searched_only_when_enabled(self, monkeypatch, tmp_path, enabled):
        from tme._ffi import build as builder

        (tmp_path / "user" / "nvidia").mkdir(parents=True)
        monkeypatch.setattr("site.getsitepackages", lambda: [str(tmp_path / "venv")])
        monkeypatch.setattr("site.getusersitepackages", lambda: str(tmp_path / "user"))
        monkeypatch.setattr("site.ENABLE_USER_SITE", enabled)
        assert (tmp_path / "user" / "nvidia" in builder._nvidia_roots()) is enabled


class TestOnDemandBuild:
    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch, tmp_path):
        """No test here may read or write a library this machine has."""
        import tme._ffi as ffi

        monkeypatch.setattr(ffi, "package_dir", lambda: tmp_path / "site")
        monkeypatch.setattr(ffi, "cache_dir", lambda: tmp_path / "fft")
        (tmp_path / "site").mkdir()
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)

    @pytest.mark.parametrize(
        "platform, expected",
        [
            ("gpu", True),
            ("cuda", True),
            ("cpu", False),
            ("tpu", False),
        ],
    )
    def test_has_cuda_uses_jax_platform(self, monkeypatch, platform, expected):
        from tme.core import fourier

        class FakeDevice:
            def __init__(self, platform):
                self.platform = platform

        monkeypatch.setattr("jax.devices", lambda *a, **k: [FakeDevice(platform)])
        assert fourier._has_cuda() is expected

    def test_has_cuda_handles_device_enumeration_failure(self, monkeypatch):
        from tme.core import fourier

        def boom(*a, **k):
            raise RuntimeError("no backend")

        monkeypatch.setattr("jax.devices", boom)
        assert fourier._has_cuda() is False

    def test_cuda_fft_build_requires_cuda_device(self, monkeypatch, tmp_path):
        from tme.core import fourier

        monkeypatch.setattr(fourier, "_has_cuda", lambda: False)

        calls = []
        monkeypatch.setattr(
            "tme._ffi.build.build", lambda output, cxx=None: calls.append(output)
        )

        fourier._cufft_inverse.cache_clear()
        assert fourier._cufft_inverse() is None
        fourier._cufft_inverse.cache_clear()
        assert not calls, "must not compile without a cuda device"
        assert not (tmp_path / "fft").exists()

    def test_cuda_host_honors_opt_out(self, monkeypatch, tmp_path):
        from tme.core import fourier

        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)
        monkeypatch.setenv("PYTME_NO_COMPILE", "1")

        calls = []
        monkeypatch.setattr(
            "tme._ffi.build.build", lambda output, cxx=None: calls.append(output)
        )

        assert fourier._library("cuda") is None
        assert not calls, "must not compile when the opt out is set"
        assert not (tmp_path / "fft").exists(), "must not touch the cache either"

    def test_opt_out_skips_existing_library(self, monkeypatch, tmp_path):
        import tme._ffi as ffi
        from tme.core import fourier

        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)

        prebuilt = (tmp_path / "site") / ffi.filename()
        prebuilt.write_bytes(b"not really a library")
        assert fourier._library("cuda") == str(prebuilt)

        monkeypatch.setenv("PYTME_NO_COMPILE", "1")
        assert fourier._library("cuda") is None

    def test_compile_failure_warns_and_retries(self, monkeypatch, tmp_path, caplog):
        import logging
        import subprocess

        from tme.core import fourier

        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)

        calls = []

        def failing(output, cxx=None):
            calls.append(output)
            return subprocess.CompletedProcess([], 1, "", "no cufft.h")

        monkeypatch.setattr("tme._ffi.build.build", failing)

        with caplog.at_level(logging.WARNING, logger="tme.core.fourier"):
            assert fourier._library("cuda") is None
            assert fourier._library("cuda") is None
        assert len(calls) == 2, "a failure must not be remembered across calls"
        assert not list(tmp_path.rglob("*.failed"))
        assert [r.levelno for r in caplog.records] == [logging.WARNING] * 2

    def test_library_load_failure_warns(self, monkeypatch, tmp_path, caplog):
        import logging

        import tme._ffi as ffi
        from tme.core import fourier

        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)
        ((tmp_path / "site") / ffi.filename()).write_bytes(b"not really a library")

        fourier._cufft_inverse.cache_clear()
        with caplog.at_level(logging.WARNING, logger="tme.core.fourier"):
            assert fourier._cufft_inverse() is None
        fourier._cufft_inverse.cache_clear()
        assert [r.levelno for r in caplog.records] == [logging.WARNING]

    def test_unresolved_flags_handled(self, monkeypatch):
        from tme.core import fourier

        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)

        def raising(output, cxx=None):
            raise RuntimeError("No wheel found for cufft, cudart")

        monkeypatch.setattr("tme._ffi.build.build", raising)
        assert fourier._library("cuda") is None

    def test_built_library_reused(self, monkeypatch, tmp_path):
        from tme.core import fourier

        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)

        calls = []

        def succeeding(output, cxx=None):
            import subprocess

            calls.append(output)
            output.write_bytes(b"not really a library")
            return subprocess.CompletedProcess([], 0, "", "")

        monkeypatch.setattr("tme._ffi.build.build", succeeding)

        first = fourier._library("cuda")
        second = fourier._library("cuda")
        assert first is not None and first == second
        assert len(calls) == 1, "second call must hit the cache"
        assert not list((tmp_path / "fft").glob("*.tmp")), "scratch file left behind"


class TestPrebuild:
    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch, tmp_path):
        import tme._ffi as ffi

        monkeypatch.setattr(ffi, "package_dir", lambda: tmp_path / "site")
        monkeypatch.setattr(ffi, "cache_dir", lambda: tmp_path / "fft")
        (tmp_path / "site").mkdir()

    @staticmethod
    def recorder(seen):
        def recording(output, cxx=None):
            seen.append(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"not really a library")
            return ["true"]

        return recording

    def test_builder_paths_match_loader(self, monkeypatch):
        from tme._ffi import build as builder
        from tme._ffi import locate

        cuda, host = [], []
        monkeypatch.setattr(builder, "command", self.recorder(cuda))
        monkeypatch.setattr(builder, "command_host", self.recorder(host))

        assert builder.main([]) == 0
        assert cuda[0].parent == locate("cuda").parent
        assert host[0].parent == locate("host").parent

    def test_builder_ignores_opt_out(self, monkeypatch):
        from tme._ffi import build as builder
        from tme._ffi import locate

        monkeypatch.setenv("PYTME_NO_COMPILE", "1")
        monkeypatch.setattr(builder, "command", self.recorder([]))
        monkeypatch.setattr(builder, "command_host", self.recorder([]))

        assert builder.main([]) == 0
        assert locate("cuda") is not None and locate("host") is not None

    @pytest.mark.parametrize("broken", ["command", "command_host"])
    def test_compile_failure_exits_nonzero(self, monkeypatch, broken):
        from tme._ffi import build as builder

        monkeypatch.setattr(builder, "command", self.recorder([]))
        monkeypatch.setattr(builder, "command_host", self.recorder([]))
        monkeypatch.setattr(builder, broken, lambda output, cxx=None: ["false"])
        assert builder.main([]) != 0

    def test_compile_failure_preserves_previous_library(self, monkeypatch):
        from tme._ffi import KINDS, install_target
        from tme._ffi import build as builder

        def partial(output, cxx=None):
            output.write_bytes(b"half a library")
            return ["false"]

        monkeypatch.setattr(builder, "command", partial)
        monkeypatch.setattr(builder, "command_host", partial)
        for kind in KINDS:
            install_target(kind).write_bytes(b"a working library")

        assert builder.main([]) != 0
        for kind in KINDS:
            assert install_target(kind).read_bytes() == b"a working library"
        names = {install_target(kind).name for kind in KINDS}
        assert {path.name for path in install_target("host").parent.iterdir()} == names

    def test_unresolved_cuda_flags_skip_library(self, monkeypatch):
        from tme._ffi import build as builder
        from tme._ffi import locate

        def raising(output, cxx=None):
            raise RuntimeError("No wheel found for cufft, cudart")

        monkeypatch.setattr(builder, "command", raising)
        monkeypatch.setattr(builder, "command_host", self.recorder([]))
        assert builder.main([]) == 0
        assert locate("host") is not None and locate("cuda") is None


class TestCheck:
    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch, tmp_path):
        import tme._ffi as ffi

        monkeypatch.setattr(ffi, "package_dir", lambda: tmp_path / "site")
        monkeypatch.setattr(ffi, "cache_dir", lambda: tmp_path / "fft")
        (tmp_path / "site").mkdir()
        (tmp_path / "fft").mkdir()

    def test_empty_build_exits_nonzero(self):
        from tme._ffi import build as builder

        assert builder.main(["--check"]) != 0

    def test_check_fails_under_compile_opt_out(self, monkeypatch, tmp_path):
        import tme._ffi as ffi
        from tme._ffi import build as builder

        ((tmp_path / "site") / ffi.filename()).write_bytes(b"not really a library")
        monkeypatch.setenv("PYTME_NO_COMPILE", "1")

        assert builder.main(["--check"]) != 0

    def test_roundtrip_failure_exits_nonzero(self, monkeypatch, tmp_path):
        import tme._ffi as ffi
        from tme._ffi import build as builder

        ((tmp_path / "site") / ffi.filename()).write_bytes(b"not really a library")
        assert builder.main(["--check"]) != 0


class TestPaddedForwardTransform:
    @pytest.mark.parametrize("box", [(8, 8, 8), (5, 9, 7), (1, 1, 1)])
    def test_per_pass_padding_matches_upfront_padding(self, box):
        shape = (32, 24, 16)
        x = jnp.asarray(np.random.default_rng(0).normal(size=box), jnp.float32)
        want = jnp.fft.rfftn(pad_to(x, shape), s=shape)
        got = rfftn_at(x, shape)
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, atol=1e-5 * float(np.abs(want).max()))

    def test_transform_preserves_batch_axis(self):
        shape = (16, 16, 16)
        x = jnp.asarray(np.random.default_rng(1).normal(size=(3, 6, 6, 6)), jnp.float32)
        got = rfftn_at(x, shape)
        assert got.shape == (3, 16, 16, 9)
        for i in range(3):
            want = rfftn_at(x[i], shape)
            np.testing.assert_allclose(
                got[i], want, atol=1e-5 * float(np.abs(want).max())
            )

    def test_matching_shape_uses_single_transform(self, monkeypatch):
        import tme.core.fourier as mod

        monkeypatch.setattr(mod, "_on_cpu", lambda: False)
        mod._host_transforms.cache_clear()
        shape = (16, 16, 16)
        exact = jnp.zeros(shape, jnp.float32)
        padded = jnp.zeros((6, 6, 6), jnp.float32)
        # A fresh closure per lowering, since jit caches on the function object.
        counts = [
            jax.jit(lambda v: rfftn_at(v, shape))
            .lower(x)
            .as_text()
            .count("stablehlo.fft")
            for x in (exact, padded)
        ]
        mod._host_transforms.cache_clear()
        assert counts == [1, len(shape)]


def test_complex128_normalized_once(monkeypatch):
    import tme.core.fourier as mod

    def trap(ft, shape):
        raise AssertionError("complex128 reached the custom call")

    monkeypatch.setattr(mod, "_cufft_inverse", lambda: trap)

    shape = (8, 8, 8)
    with jax.enable_x64(True):
        x = jax.random.normal(jax.random.key(0), shape, dtype=jnp.float64)
        ft = mod.rfftn_at(x, shape)
        assert ft.dtype == jnp.complex128
        got = mod.irfftn_at(ft * mod.inverse_scale(shape), shape)
        assert jnp.allclose(got, x, atol=1e-8)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows uses the JAX FFT fallback")
class TestHostTransforms:
    @pytest.fixture(autouse=True)
    def on_host(self, monkeypatch):
        import shutil

        from tme.core import fourier

        if not shutil.which(os.environ.get("CXX", "c++")):
            pytest.skip("no C++ compiler")
        if jax.default_backend() != "cpu":
            pytest.skip("host transforms run on the CPU backend")
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)
        fourier._host_transforms.cache_clear()
        monkeypatch.setattr(fourier, "_on_cpu", lambda: True)
        assert fourier._host_transforms() is not None, "the host library must build"
        yield
        monkeypatch.undo()
        fourier._host_transforms.cache_clear()

    @staticmethod
    def lowered(fn, *args):
        return jax.jit(fn).lower(*args).as_text()

    def test_cleared_memo_reuses_registered_build(self, monkeypatch, tmp_path):
        import shutil

        from tme.core import fourier

        other = tmp_path / "other.so"
        shutil.copy(fourier._library("host"), other)
        fourier._host_transforms.cache_clear()
        monkeypatch.setattr(fourier, "_library", lambda kind: str(other))

        assert fourier._host_transforms() is not None

    @pytest.mark.parametrize("shape", [(12, 10, 8), (16, 12), (3, 12, 10, 8)])
    def test_host_roundtrip_matches_jnp(self, shape):
        rank = min(len(shape), 3)
        tshape = shape[-rank:]
        x = jax.random.normal(jax.random.key(1), shape)
        ft = rfftn_at(x, tshape)
        assert jnp.allclose(ft, jnp.fft.rfftn(x, s=tshape), atol=1e-3)
        back = irfftn_at(ft * inverse_scale(tshape), tshape)
        assert jnp.allclose(back, x, atol=1e-5)
        text = self.lowered(lambda v: irfftn_at(rfftn_at(v, tshape), tshape), x)
        assert "pytme_host_rfft" in text and "pytme_host_irfft" in text

    def test_complex128_uses_normalized_xla_inverse(self, monkeypatch):
        from tme.core import fourier

        forward, _ = fourier._host_transforms()

        def trap(ft, shape):
            raise AssertionError("complex128 reached the host library")

        monkeypatch.setattr(fourier, "_host_transforms", lambda: (forward, trap))
        shape = (8, 8, 8)
        with jax.enable_x64(True):
            x = jax.random.normal(jax.random.key(0), shape, dtype=jnp.float64)
            ft = rfftn_at(x, shape)
            assert ft.dtype == jnp.complex128
            assert inverse_scale(shape) != 1.0
            got = irfftn_at(ft * inverse_scale(shape), shape)
            assert jnp.allclose(got, x, atol=1e-8)

    def test_inside_vmap_and_scan(self):
        shape = (10, 8, 6)
        xs = jax.random.normal(jax.random.key(3), (4, *shape))
        box = jax.random.normal(jax.random.key(4), (4, 3, 3, 2))
        scale = inverse_scale(shape)

        def step(carry, item):
            x, b = item
            scores = irfftn_at(rfftn_at(x, shape) * scale * rfftn_at(b, shape), shape)
            return carry + scores, None

        got = jax.jit(
            lambda xs, box: jax.lax.scan(step, jnp.zeros(shape), (xs, box))[0]
        )(xs, box)
        want = sum(
            jnp.fft.irfftn(
                jnp.fft.rfftn(x, s=shape) * jnp.fft.rfftn(pad_to(b, shape)), s=shape
            )
            for x, b in zip(xs, box)
        )
        assert jnp.allclose(got, want, atol=1e-4)
        batched = jax.jit(
            jax.vmap(lambda x: irfftn_at(rfftn_at(x, shape) * scale, shape))
        )(xs)
        assert jnp.allclose(batched, xs, atol=1e-5)

    def test_fft_derivatives_match_jnp(self):
        shape = (6, 8)
        x = jax.random.normal(jax.random.key(5), shape)
        t = jax.random.normal(jax.random.key(6), shape)
        _, got = jax.jvp(lambda v: rfftn_at(v, shape), (x,), (t,))
        assert jnp.allclose(got, jnp.fft.rfftn(t, s=shape), atol=1e-4)
        scale = inverse_scale(shape)

        def loss(v):
            return jnp.sum(irfftn_at(rfftn_at(v, shape) * scale * 2.0, shape) ** 2)

        got = jax.grad(loss)(x)
        want = jax.grad(
            lambda v: jnp.sum(jnp.fft.irfftn(jnp.fft.rfftn(v) * 2.0, s=shape) ** 2)
        )(x)
        assert jnp.allclose(got, want, atol=1e-4)

    def test_padded_transform_matches_dense_dft(self):
        from tme.core.fourier import _dft_pad

        for shape, box in (((30, 24, 20), (5, 4, 3)), ((18, 14), (3, 5))):
            x = jax.random.normal(jax.random.key(2), box)
            want = jnp.fft.rfftn(pad_to(x, shape))
            assert jnp.allclose(_dft_pad(x, shape), want, atol=1e-4)
            assert jnp.allclose(rfftn_at(x, shape), want, atol=1e-4)
        text = self.lowered(lambda v: rfftn_at(v, (16, 16, 16)), jnp.zeros((6, 6, 6)))
        assert text.count("stablehlo.fft") == 1
        assert text.count("stablehlo.dot_general") == 2
        assert "pytme_host" not in text

    def test_host_fft_requires_cpu_backend(self, monkeypatch):
        from tme.core import fourier

        fourier._host_transforms.cache_clear()
        monkeypatch.setattr(fourier, "_on_cpu", lambda: False)
        assert fourier._host_transforms() is None
        assert inverse_scale((64, 64, 64)) == 1.0
        assert fourier.transform_name() == "jnp.fft"
        fourier._host_transforms.cache_clear()
        monkeypatch.setattr(fourier, "_on_cpu", lambda: True)
        assert fourier.transform_name() == "pocketfft"


class TestHostLibraryBuild:
    def test_library_names_include_kind_and_machine(self):
        import platform

        import tme._ffi as ffi

        assert ffi.filename("host") != ffi.filename("cuda")
        assert "host" in ffi.filename("host")
        assert platform.machine() in ffi.filename("host")
        with pytest.raises(ValueError):
            ffi.filename("tpu")

    def test_host_build_requires_no_cuda(self, tmp_path):
        from tme._ffi import build as builder

        cmd = builder.command_host(tmp_path / "out.so")
        assert not any("cufft" in part or "cudart" in part for part in cmd)
        assert str(builder.HOST_SOURCE) in cmd


def _correlation(term, target, shape):
    padded = np.zeros(shape)
    padded[tuple(slice(0, n) for n in term.shape)] = term
    product = np.conj(np.fft.rfftn(padded)) * np.fft.rfftn(target)
    return np.fft.irfftn(product, s=shape, axes=(0, 1, 2))


def _spectrum(target, shape):
    spectrum = np.fft.rfftn(target).astype(np.complex64) * np.float32(
        inverse_scale(shape)
    )
    return correlation_layout(jnp.asarray(spectrum), shape)


@pytest.mark.parametrize("length", [128, 490, 768, 896, 960, 1536])
def test_correlate_at_matches_numpy(length):
    shape = (length, 6, 10)
    rng = np.random.default_rng(length)
    term = rng.standard_normal((5, 4, 3)).astype(np.float32)
    target = rng.standard_normal(shape).astype(np.float32)

    got = jax.jit(lambda t, s: correlate_at(t, (s,), shape)[0])(
        jnp.asarray(term), _spectrum(target, shape)
    )
    want = _correlation(term, target, shape)
    # float32 transforms of a few thousand points stay well inside 1e-5 of the peak.
    np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())


@pytest.mark.parametrize("batch", ["templates", "targets", "pairs", "both"])
def test_correlate_at_batches(batch):
    shape = (960, 6, 10)
    rng = np.random.default_rng(1)
    terms = rng.standard_normal((2, 5, 4, 3)).astype(np.float32)
    targets = rng.standard_normal((2, *shape)).astype(np.float32)
    spectra = jnp.stack([_spectrum(target, shape) for target in targets])
    want = np.stack([[_correlation(t, x, shape) for t in terms] for x in targets])

    def correlate(term, spectrum):
        return correlate_at(term, (spectrum,), shape)[0]

    fn, spectrum, want = {
        "templates": (jax.vmap(correlate, (0, None)), spectra[0], want[0]),
        "targets": (jax.vmap(correlate, (None, 0)), spectra, want),
        "pairs": (jax.vmap(correlate, (0, 0)), spectra, want[[0, 1], [0, 1]]),
        "both": (jax.vmap(jax.vmap(correlate, (0, None)), (None, 0)), spectra, want),
    }[batch]
    got = jax.jit(fn)(jnp.asarray(terms), spectrum)
    np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())


def test_correlate_at_shares_the_term_transform():
    shape = (960, 6, 10)
    rng = np.random.default_rng(3)
    term = rng.standard_normal((5, 4, 3)).astype(np.float32)
    targets = rng.standard_normal((2, *shape)).astype(np.float32)
    spectra = [_spectrum(target, shape) for target in targets]
    got = jax.jit(lambda t, s: correlate_at(t, s, shape))(jnp.asarray(term), spectra)
    assert len(got) == 2
    for g, target in zip(got, targets):
        want = _correlation(term, target, shape)
        np.testing.assert_allclose(g, want, atol=1e-5 * np.abs(want).max())


@pytest.mark.parametrize(
    "length, fused", [(128, True), (768, True), (896, True), (960, True), (490, False)]
)
def test_correlation_kernel_covers_split_lengths(length, fused):
    from tme._ffi import build
    from tme.core import fourier

    if not fourier._has_cuda() or build.correlate_missing() is not None:
        pytest.skip("CUDA, nvcc and cuFFTDx required")
    assert (fourier._fused((length, 6, 10)) is not None) is fused


def test_correlate_at_derivative_matches_composition(monkeypatch):
    from tme._ffi import build
    from tme.core import fourier

    shape = (960, 6, 10)
    if not fourier._has_cuda() or build.correlate_missing() is not None:
        pytest.skip("CUDA and cuFFTDx required")
    assert fourier._fused(shape) is not None

    rng = np.random.default_rng(2)
    term = jnp.asarray(rng.standard_normal((5, 4, 3)), jnp.float32)
    target = rng.standard_normal(shape).astype(np.float32)
    weights = jnp.asarray(rng.standard_normal(shape), jnp.float32)
    natural = jnp.asarray(
        np.fft.rfftn(target).astype(np.complex64) * np.float32(inverse_scale(shape))
    )

    def loss(t, s):
        return jnp.sum(correlate_at(t, (s,), shape)[0] * weights)

    fused = jax.grad(loss, argnums=(0, 1))(term, correlation_layout(natural, shape))
    monkeypatch.setattr(fourier, "_fused", lambda shape: None)
    ref = jax.grad(loss, argnums=(0, 1))(term, natural)

    np.testing.assert_allclose(
        fused[0], ref[0], atol=1e-5 * np.abs(np.asarray(ref[0])).max()
    )
    spectrum_grad = jnp.moveaxis(fused[1], -1, -3)
    np.testing.assert_allclose(
        spectrum_grad, ref[1], atol=1e-5 * np.abs(np.asarray(ref[1])).max()
    )


@pytest.mark.parametrize("shape", [(315, 315, 189), (33, 35), (64, 64, 64), (7, 5)])
def test_fast_shape_covers_the_bound_with_an_even_last_axis(shape):
    from tme.core.fourier import fast_shape
    from tme.core.geometry import next_fast_len

    fast = fast_shape(shape)
    assert all(f >= n for f, n in zip(fast, shape))
    assert all(next_fast_len(f) == f for f in fast)
    assert fast[-1] % 2 == 0


@pytest.mark.parametrize("cuda, missing", [(False, None), (True, "no headers")])
def test_fast_shape_keeps_the_smallest_length_without_the_fused_correlation(
    monkeypatch, cuda, missing
):
    from tme._ffi import build
    from tme.core import fourier

    monkeypatch.setattr(fourier, "_has_cuda", lambda: cuda)
    monkeypatch.setattr(build, "correlate_missing", lambda: missing)
    assert fourier.fast_shape((315, 315, 192)) == (315, 315, 192)


@pytest.mark.parametrize(
    "bound, length", [(315, 320), (577, 600), (601, 625), (4097, 4116)]
)
def test_fast_shape_takes_a_fused_length_on_the_first_of_three_axes(
    monkeypatch, bound, length
):
    from tme._ffi import build
    from tme.core import fourier
    from tme.core.geometry import next_fast_len

    monkeypatch.setattr(fourier, "_has_cuda", lambda: True)
    monkeypatch.setattr(build, "correlate_missing", lambda: None)
    assert fourier.fast_shape((bound, 64, 64)) == (length, 64, 64)
    assert fourier.fast_shape((bound, 64)) == (next_fast_len(bound), 64)


def test_geometry_transforms_at_the_fast_shape():
    from tme.core.fourier import fast_shape

    geom = Geometry.build((300, 300, 180), (16, 16, 10), pad_target=True)
    assert geom.fast_shape == fast_shape((315, 315, 189))
    assert geom.fast_shape[-1] == 192


def test_fused_correlation_declines_an_odd_volume_once(monkeypatch, caplog):
    import logging

    from tme.core import fourier

    kernel = object()
    monkeypatch.setattr(fourier, "_has_cuda", lambda: True)
    monkeypatch.setattr(fourier, "_unnormalised_inverse", lambda shape: kernel)
    monkeypatch.setattr(fourier, "_cuda_correlate", lambda length: kernel)
    fourier._odd_volume.cache_clear()
    with caplog.at_level(logging.WARNING, logger="tme.core.fourier"):
        assert fourier._fused((27, 25, 21)) is None
        assert fourier._fused((27, 25, 21)) is None
        assert fourier._fused((27, 25, 22)) is kernel
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def test_fused_correlation_is_quiet_where_no_kernel_runs(monkeypatch, caplog):
    import logging

    from tme.core import fourier

    monkeypatch.setattr(fourier, "_has_cuda", lambda: True)
    monkeypatch.setattr(fourier, "_unnormalised_inverse", lambda shape: object())
    monkeypatch.setattr(fourier, "_cuda_correlate", lambda length: None)
    fourier._odd_volume.cache_clear()
    with caplog.at_level(logging.WARNING, logger="tme.core.fourier"):
        assert fourier._fused((27, 25, 21)) is None
    assert not caplog.records


def test_correlate_at_batches_an_odd_volume():
    shape = (63, 45, 45)
    rng = np.random.default_rng(5)
    terms = rng.standard_normal((3, 5, 4, 3)).astype(np.float32)
    target = rng.standard_normal(shape).astype(np.float32)
    want = np.stack([_correlation(term, target, shape) for term in terms])

    got = jax.jit(jax.vmap(lambda t, s: correlate_at(t, (s,), shape)[0], (0, None)))(
        jnp.asarray(terms), _spectrum(target, shape)
    )
    np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())
