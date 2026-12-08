# Warp CPU reference values

Tests use the committed `../warp_reference.json`; regeneration is optional.
Requires Bash, Git, Python 3.8+, a .NET 8 SDK, and a Warp checkout. No GPU is
needed. The build restores NuGet dependencies.

From the repository root:

```bash
WARP=/path/to/warp BUILD=/tmp/warp-cpu-reference \
  bash tests/data/conventions/warp_reference_src/run.sh
```

`DOTNET` selects the SDK executable (default `dotnet`). The runner checks
the commit recorded in the CPU fixture; set `ALLOW_DIFFERENT_COMMIT=1` to use
another version deliberately.

Build artifacts stay under `BUILD`. Review `$BUILD/warp_reference.json` and its
provenance before replacing the committed fixture, then run
`python -m pytest tests/io/test_warp_convention.py`.

See also the [GPU volume generator](../warp_ctf3d_src/README.md).

## License

This directory is licensed under the GNU GPL version 3 (see `LICENSE`), the license
of [Warp](https://github.com/warpem/warp), because it builds only against Warp. The
rest of pytme is MIT. `../warp_reference.json` holds values computed by Warp and no
Warp code.
