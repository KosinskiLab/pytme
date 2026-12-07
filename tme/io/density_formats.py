"""
Density readers and writers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import warnings
from gzip import open as gzip_open
from io import BytesIO
from os.path import splitext
from typing import TYPE_CHECKING

import numpy as np

from ._files import is_gzipped, strip_gz

if TYPE_CHECKING:
    from .density import Density

__all__ = []


def _load_mrc(filename: str, use_memmap: bool = False):
    import mrcfile

    with mrcfile.open(filename, header_only=True, permissive=True) as mrc:
        # Origin and voxel sizes are physical XYZ values, independent of storage.
        origin = (
            mrc.header["origin"]
            .astype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
            .view(("<f4", 3))
        )

        # mapc := column; mapr := row; maps := section;
        crs_index = tuple(int(mrc.header[x]) - 1 for x in ("mapc", "mapr", "maps"))
        if not (0 in crs_index and 1 in crs_index and 2 in crs_index):
            raise ValueError(f"Malformatted CRS array in {filename}")

        # mrcfile exposes [section, row, column]; locate X, Y and Z in that order.
        storage_axes = crs_index[::-1]
        xyz_axes = tuple(np.argsort(storage_axes))
        start = np.array([mrc.header[x] for x in ("nzstart", "nystart", "nxstart")])
        start = np.take(start, xyz_axes)

        spacing = mrc.voxel_size.astype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
        ).view(("<f4", 3))

        # Zero equals unset as per mrcfile.new.
        spacing = np.where(np.array(spacing) == 0, 1.0, spacing)
        if np.allclose(origin, 0) and not np.allclose(start, 0):
            origin = np.multiply(start, spacing)

        if int(mrc.header.nz) == 1:
            raise ValueError("2D MRC files are not supported.")

        metadata = {
            "min": float(mrc.header.dmin),
            "max": float(mrc.header.dmax),
            "mean": float(mrc.header.dmean),
            "std": float(mrc.header.rms),
        }

    non_standard_crs = not np.all(crs_index == (0, 1, 2))
    if non_standard_crs:
        warnings.warn("Non standard MAPC, MAPR, MAPS, adapting storage axes to XYZ.")

    if is_gzipped(filename):
        if use_memmap:
            warnings.warn(
                f"Memmap requires uncompressed data. Run 'gunzip {filename}' first.",
                stacklevel=4,
            )
        use_memmap = False

    kwargs = {"header_only": False, "permissive": True}
    if not use_memmap:
        with mrcfile.open(filename, **kwargs) as mrc:
            data = mrc.data
    else:
        with mrcfile.mrcmemmap.MrcMemmap(filename, **kwargs) as mrc:
            data = mrc.data

    if data is None:
        raise ValueError("The file holds less data than its header declares.")
    return data.transpose(xyz_axes), origin, spacing, metadata


def _load_skio(filename: str):
    import imageio.v3 as iio

    swap, read_kwargs = filename, {}
    if is_gzipped(filename):
        read_kwargs["extension"] = splitext(strip_gz(filename))[1]
        with gzip_open(filename, "rb") as infile:
            swap = BytesIO(infile.read())

    data = iio.imread(swap, **read_kwargs)
    warnings.warn("origin and spacing are not yet extracted from non CCP4/MRC files.")
    return data, np.zeros(data.ndim), np.ones(data.ndim), {}


def _read(
    filename: str, use_memmap: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Data, origin, spacing and metadata, see :py:meth:`Density.from_file`."""
    # Provoke error if missing.
    open(filename, "rb").close()
    if _format(filename) == "mrc":
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                return _load_mrc(filename=filename, use_memmap=use_memmap)

        except (ValueError, OSError, EOFError) as error:
            # A missing or unreadable file keeps its own error.
            if isinstance(error, OSError) and error.errno is not None:
                raise
            raise ValueError(f"Could not read {filename}: {error}") from error

    try:
        return _load_skio(filename=filename)
    except ImportError as missing:
        raise ValueError(
            f"Reading {filename} needs pip install 'pytme[images]'."
        ) from missing


def _save_mrc(filename: str, density: "Density", gzip: bool) -> None:
    import mrcfile

    data = np.swapaxes(density.data, 0, 2)
    try:
        _ = mrcfile.utils.mode_from_dtype(data.dtype)
    except ValueError:
        warnings.warn(
            "Current data type not supported by MRC format. Defaulting to float32."
        )
        data = data.astype(np.float32)

    compression = "gzip" if gzip else None
    with mrcfile.new(filename, overwrite=True, compression=compression) as mrc:
        mrc.set_data(data)
        mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart = np.rint(
            np.divide(density.origin, density.spacing)
        )
        mrc.header.mapc, mrc.header.mapr, mrc.header.maps = (1, 2, 3)
        mrc.header["origin"] = tuple(density.origin)
        mrc.voxel_size = tuple(density.spacing)


def _save_skio(filename: str, density: "Density", gzip: bool) -> None:
    import imageio.v3 as iio

    extension = splitext(strip_gz(filename))[1].lower()
    data = density.data
    if extension == ".png":
        if data.dtype.type not in (np.uint8, np.uint16):
            raise ValueError(
                "PNG output requires uint8 or uint16 data. "
                "Use TIFF for floating-point data."
            )
    else:
        data = data.astype(np.float32)

    swap, kwargs = filename, {}
    if extension in (".tif", ".tiff"):
        # imageio's bundled TIFF writer fails on in-memory files under NumPy 2.
        kwargs["plugin"] = "tifffile"
    if gzip:
        swap = BytesIO()
        kwargs["extension"] = extension

    iio.imwrite(swap, data, **kwargs)
    if gzip:
        with gzip_open(filename, "wb") as outfile:
            outfile.write(swap.getvalue())


_MRC_SUFFIXES = (".mrc", ".mrcs", ".map", ".ccp4", ".rec", ".st", ".ali")


def _format(filename: str) -> str:
    """``"mrc"`` or ``"image"`` by suffix, refusing any other name."""
    name = strip_gz(filename).lower()
    if name.endswith(_MRC_SUFFIXES):
        return "mrc"
    if name.endswith((".tif", ".tiff", ".png")):
        return "image"
    if name.endswith((".h5", ".hdf5")):
        raise ValueError(
            f"Support for HDF5 densities ({filename}) was DROPPED in version 1.0. "
            "Use CCP4/MRC. pytme match results are read with tme.io.deserialize."
        )
    raise ValueError(
        f"{filename} is neither CCP4/MRC ({', '.join(_MRC_SUFFIXES)}) nor, with "
        "pip install 'pytme[images]', TIFF or PNG (.tif, .tiff, .png)."
    )


def _write(filename: str, density: "Density", gzip: bool = False) -> None:
    if strip_gz(filename) != filename:
        if not gzip:
            raise ValueError("A .gz filename requires gzip=True.")
    elif gzip:
        # append missing gz
        filename = f"{filename}.gz"

    if _format(filename) == "mrc":
        if density.ndim != 3:
            raise ValueError(f"MRC holds 3D data, got {density.ndim}D.")
        return _save_mrc(filename=filename, density=density, gzip=gzip)

    try:
        return _save_skio(filename=filename, density=density, gzip=gzip)
    except ImportError as missing:
        raise ValueError(
            f"Writing {filename} needs pip install 'pytme[images]'."
        ) from missing
