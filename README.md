# pytme

pytme (Python Template Matching Engine) finds molecules in cryo-electron
tomograms, refines their poses, and fits atomic models into maps, on CPUs
and GPUs.

[Documentation](https://kosinskilab.github.io/pytme/) ·
[Tutorials](https://kosinskilab.github.io/pytme/guide/particle-picking.html) ·
[Issues](https://github.com/KosinskiLab/pytme/issues)

![A tomogram slice, its template matching scores, and the picked ribosomes](https://raw.githubusercontent.com/KosinskiLab/pytme/main/docs/_static/examples/picking/overview.webp)

*Ribosome picking: tomogram, matching scores, and picked particles.
[See how it's done](https://kosinskilab.github.io/pytme/guide/particle-picking.html).*

## Why we built pytme

We want template matching to be accurate, easy to use, and fast.

To improve matching accuracy, pytme accounts for the effects of the
astigmatic CTF, exposure, and missing wedge. It can also use known
geometries to guide the search. When searching for membrane proteins, for
example, it can restrict positions and orientations to those consistent
with the surrounding membrane.

Workflows are easy to set up using data processed in Warp, RELION, AreTomo3,
IMOD, CTFFIND, and STOPGAP. Built-in batch execution scales the same workflow
to a whole dataset, submitting jobs to a cluster with a single command.

Searches are fast, running on optimized, just-in-time compiled kernels,
with work automatically distributed across available compute devices.

We see plenty of opportunities for new methods and applications. To support
such development, pytme is MIT licensed and provides a documented Python
API.

## Installation

Python 3.11 or newer is required. See the
[installation guide](https://kosinskilab.github.io/pytme/guide/installation.html)
for more options.

```bash
pip install 'pytme[cuda13]'   # NVIDIA GPU
pip install 'pytme[cuda12]'   # GPUs older than Turing or drivers older than 580
pip install pytme             # CPU only
```

## Tutorials

- [Particle picking](https://kosinskilab.github.io/pytme/guide/particle-picking.html)
- [Constrained matching](https://kosinskilab.github.io/pytme/guide/constrained.html)
- [Fitting into a map](https://kosinskilab.github.io/pytme/guide/fitting.html)
- [Running on a cluster](https://kosinskilab.github.io/pytme/guide/cluster.html)
- [Python API](https://kosinskilab.github.io/pytme/guide/build-with-pytme.html)

Coming from 0.3? [Changes in version 1.0](https://kosinskilab.github.io/pytme/guide/changes.html) lists what changed.

## Example workflow

The commands below show a particle-picking workflow for a tomogram
reconstructed with [Warp](https://warpem.github.io/), but
[many others are supported](https://kosinskilab.github.io/pytme/guide/conventions.html#tilt-and-ctf-metadata).

```bash
# Prepare a template at the tomogram's voxel size, and a mask around it
pytme template -i emd_51847.map.gz --spacing 7.84 \
    --box-size 80 --invert-contrast -o template.mrc
pytme mask -i template.mrc --radius 156.8 \
    --soft-edge-width 23.52 -o template_mask.mrc

# Search the tomogram
pytme match -m tomogram.mrc -i template.mrc -I template_mask.mrc \
    --particle-diameter 300 --lowpass 40 \
    --tilt-file tomogram.xml -o scores.hdf5

# Pick particles
pytme pick -i scores.hdf5 --n-fp 10 -o particles.star

# Refine each particle pose locally
pytme refine -m tomogram.mrc -i template.mrc -I template_mask.mrc \
    --poses particles.star --search-radius 20 --lowpass 40 \
    --tilt-file tomogram.xml -o particles_refined.star
```

The same search over a whole dataset is one command on a cluster.

```bash
pytme batch match \
    --targets 'tomograms/*.mrc' --tilt-files 'tilts/*.xml' -- \
    -i template.mrc -I template_mask.mrc \
    --particle-diameter 300 --lowpass 40
```

## Citation

If pytme helps your work, please cite
[this manuscript](https://doi.org/10.1016/j.softx.2024.101636), and for
constrained matching also [this one](https://doi.org/10.1101/2025.06.10.658890).

```bibtex
@article{pytme,
  title   = {PyTME (Python Template Matching Engine): A fast, flexible, and
             multi-purpose template matching library for cryogenic electron
             microscopy data},
  author  = {Maurer, Valentin J. and Siggel, Marc and Kosinski, Jan},
  journal = {SoftwareX},
  volume  = {25},
  pages   = {101636},
  year    = {2024},
  doi     = {10.1016/j.softx.2024.101636}
}

@article{pytme_constrained,
  title   = {Constrained template matching using rejection sampling},
  author  = {Maurer, Valentin J. and Grunwald, Lukas and Kennes, Dante M. and
             Dietrich, Lea and Kosinski, Jan},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.06.10.658890}
}
```

## License

MIT
