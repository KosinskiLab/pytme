# AreTomo3 reference values

Tests use the committed `../aretomo3_reference.json`; regeneration is optional.
Requires Bash, Git, Python 3.8+, a C++17 compiler, an AreTomo3 checkout, and CUDA
headers (`cuda.h`, `cufft.h`). No GPU is needed.

From the repository root:

```bash
ARETOMO3=/path/to/AreTomo3 CUDA_HOME=/path/to/cuda \
  BUILD=/tmp/aretomo3-reference \
  bash tests/data/conventions/aretomo3_reference_src/build_and_run.sh
```

`CXX` defaults to `g++`; `CUDA_HOME` falls back to `EBROOTCUDA`.
The script checks the commit recorded in the fixture; set
`ALLOW_DIFFERENT_COMMIT=1` to use another version deliberately.

## License

This directory is MIT like the rest of pytme. It contains no AreTomo3 code and only
calls AreTomo3's public classes, which are BSD-3-Clause licensed
([AreTomo3](https://github.com/czimaginginstitute/AreTomo3)). The binary that
`build_and_run.sh` links falls under AreTomo3's license and is never committed.
`../aretomo3_reference.json` holds values computed by AreTomo3 and no AreTomo3 code.
