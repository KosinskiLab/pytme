# Warp 3D CTF reference volume

Tests use committed fixtures; regeneration is optional. Requires Linux x64,
a CUDA-capable GPU, Warp's native libraries and runtime dependencies, plus the
[CPU generator's requirements and configuration](../warp_reference_src/README.md).

From the repository root:

```bash
WARP=/path/to/warp WARP_NATIVE_DIR=/path/to/native-libraries \
  BUILD=/tmp/warp-gpu-reference \
  bash tests/data/conventions/warp_ctf3d_src/run.sh
```

`WARP_NATIVE_DIR` defaults to `$WARP/Release/linux-x64`; `PARAMS` defaults to this
directory's `params.txt`.

Outputs are `$BUILD/warp_astigmatism_ctf3d.mrc` and a `.provenance.json` sidecar
recording source/toolchain details and input, native-library, and output hashes.
To convert the MRC to an NPZ candidate (requires `mrcfile` and `numpy`):

```python
from pathlib import Path
import mrcfile
import numpy as np

build = Path("/tmp/warp-gpu-reference")
with mrcfile.open(build / "warp_astigmatism_ctf3d.mrc") as volume:
    np.savez_compressed(build / "warp_astigmatism_ctf3d.npz", data=volume.data.copy())
```

Preserve the MRC array layout. Review the candidate before replacing the committed
NPZ, retain its provenance sidecar, and run
`python -m pytest tests/io/test_astigmatism_frame_convention.py`.

`make_fixture.py` separately rewrites the XML and parameters; use it only when
intentionally changing the input scenario.

## License

This directory is licensed under the GNU GPL version 3 (see `LICENSE`), the license
of [Warp](https://github.com/warpem/warp). `AstigmatismCtfVolume.cs` follows the
CTF volume construction in Warp's `TiltSeries.MatchFull.cs`, and the directory
builds only against Warp. The rest of pytme is MIT. The committed
`../warp_astigmatism_ctf3d.npz` and `../warp_astigmatism_series.xml` hold values
computed by Warp and no Warp code.
