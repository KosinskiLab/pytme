"""
Tests for the cache directory and its opt-out.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from pathlib import Path

import pytest

from tme.utils import cache


class TestRoot:
    def test_cache_directory_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "chosen"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "ignored"))
        assert cache.root() == tmp_path / "chosen"

    def test_cache_falls_back_to_xdg(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PYTME_CACHE_DIR", raising=False)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        assert cache.root() == tmp_path / "pytme"

    def test_cache_falls_back_to_home(self, monkeypatch):
        monkeypatch.delenv("PYTME_CACHE_DIR", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        assert cache.root() == Path.home() / ".cache" / "pytme"

    def test_cache_lookup_creates_no_directories(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "chosen"))
        cache.subdir("fft")
        cache.subdir("jax")
        assert not (tmp_path / "chosen").exists()


class TestOptOut:
    @pytest.mark.parametrize("value", ["1", "true", "0", "no"])
    def test_nonempty_compile_opt_out_disables_cache(self, monkeypatch, value):
        monkeypatch.setenv("PYTME_NO_COMPILE", value)
        assert cache.enabled() is False

    @pytest.mark.parametrize(
        "value", [pytest.param(None, id="unset"), pytest.param("", id="empty")]
    )
    def test_missing_compile_opt_out_enables_cache(self, monkeypatch, value):
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)
        if value is not None:
            monkeypatch.setenv("PYTME_NO_COMPILE", value)
        assert cache.enabled() is True


class TestBothSubsystemsShareIt:
    def test_fft_and_jax_share_cache_root(self, monkeypatch, tmp_path):
        import tme._ffi as ffi
        from tme.cli import _common as cli

        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "shared"))
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)

        assert cli.setup_jax_cache() == str(tmp_path / "shared" / "jax")
        assert ffi.cache_dir() == tmp_path / "shared" / "fft"

    def test_compile_opt_out_disables_fft_and_jax(self, monkeypatch, tmp_path):
        from tme.cli import _common as cli
        from tme.core import fourier

        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "shared"))
        monkeypatch.setenv("PYTME_NO_COMPILE", "1")
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
        monkeypatch.setattr(fourier, "_has_cuda", lambda: True)
        monkeypatch.setattr("tme._ffi.package_dir", lambda: tmp_path / "absent")

        calls = []
        monkeypatch.setattr(
            "tme._ffi.build.build", lambda output, cxx=None: calls.append(output)
        )

        assert cli.setup_jax_cache() is None
        assert fourier._library("cuda") is None
        assert not calls, "the opt out must reach the on demand build too"
        assert not (tmp_path / "shared").exists(), "nothing may be written"

    def test_jax_cache_override_preserved(self, monkeypatch, tmp_path):
        from tme.cli import _common as cli

        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "shared"))
        monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path / "theirs"))
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)

        assert cli.setup_jax_cache() == str(tmp_path / "theirs")
        assert not (tmp_path / "shared").exists()

    def test_additional_xla_caches_are_off_by_default(self, monkeypatch, tmp_path):
        import jax

        from tme.cli import _common as cli

        updates = []
        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "shared"))
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
        monkeypatch.delenv("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", raising=False)
        monkeypatch.setattr(
            jax.config, "update", lambda name, value: updates.append((name, value))
        )

        cli.setup_jax_cache()

        assert ("jax_persistent_cache_enable_xla_caches", "none") in updates
        assert updates[-1] == (
            "jax_compilation_cache_dir",
            str(tmp_path / "shared" / "jax"),
        )

    def test_explicit_xla_cache_choice_wins(self, monkeypatch, tmp_path):
        import jax

        from tme.cli import _common as cli

        updates = []
        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "shared"))
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
        monkeypatch.setenv(
            "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES",
            "xla_gpu_per_fusion_autotune_cache_dir",
        )
        monkeypatch.setattr(
            jax.config, "update", lambda name, value: updates.append((name, value))
        )

        cli.setup_jax_cache()

        assert "jax_persistent_cache_enable_xla_caches" not in dict(updates)
        assert updates[-1] == (
            "jax_compilation_cache_dir",
            str(tmp_path / "shared" / "jax"),
        )

    def test_small_programs_are_cached_unless_the_user_set_a_floor(
        self, monkeypatch, tmp_path
    ):
        import jax

        from tme.cli import _common as cli

        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "shared"))
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)

        for floor, expected in ((None, 0), ("2.5", None)):
            updates = []
            monkeypatch.setattr(
                jax.config, "update", lambda name, value: updates.append((name, value))
            )
            if floor is None:
                monkeypatch.delenv(
                    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", raising=False
                )
            else:
                monkeypatch.setenv("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", floor)

            cli.setup_jax_cache()

            got = dict(updates).get("jax_persistent_cache_min_compile_time_secs")
            assert got == expected


class TestRetiredNames:
    def test_legacy_opt_out_keeps_cache_enabled(self, monkeypatch, tmp_path):
        from tme.cli import _common as cli

        monkeypatch.setenv("PYTME_CACHE_DIR", str(tmp_path / "shared"))
        monkeypatch.setenv("PYTME_NO_COMPILATION_CACHE", "1")
        monkeypatch.delenv("PYTME_NO_COMPILE", raising=False)
        monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)

        assert cli.setup_jax_cache() == str(tmp_path / "shared" / "jax")


def test_cache_import_skips_heavy_dependencies():
    import subprocess
    import sys

    code = (
        "import sys; from tme.utils import cache; cache.root();"
        "assert 'jax' not in sys.modules and 'numpy' not in sys.modules;"
        "print('ok')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout
