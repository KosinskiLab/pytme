# Changelog

## 1.0.1

- `correlate_at` introduces an optional fused cuFFTDx kernel for NVIDIA GPUs.
- `pytme pick` reads rotations during peak calling to reduce io.
- `rotate_spectrum` computes coordinates without matmul to reduce temporaries.
- `pytme pick` jits reducer functions to prevent a memory leak.
- `pytme batch` accepts a job count with `--jobs`.

## 1.0.0

A rewrite of pytme in JAX. Commands, flags and file formats changed, see
[Changes in 1.0](https://kosinskilab.github.io/pytme/guide/changes.html).
