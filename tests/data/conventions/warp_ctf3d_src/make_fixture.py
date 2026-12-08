"""
Write the Warp XML and the reference parameter file.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import pathlib

import numpy as np

# A sign error shifts the astigmatism angle by twice the axis angle, which inverts it at
# 45 and is nearly invisible at the ~85 of a real series.
AXIS_ANGLE = 45.0
TILTS = np.arange(-54.0, 54.001, 6.0)
N = len(TILTS)
DEFOCUS_UM = 3.0 + 0.02 * np.arange(N)
DELTA_UM = 0.8 + 0.01 * np.arange(N)
ASTIG_DEG = 10.0 + 4.0 * np.arange(N)
DOSE = 3.0 * np.arange(N)
PIXEL_SIZE = 4.0
SIZE = 32

HERE = pathlib.Path(__file__).resolve().parent


def _nodes(values: np.ndarray) -> str:
    return "\n".join(f'    <Node Value="{v:.6f}" />' for v in values)


def _column(values: object) -> str:
    return "\n".join(f"{v}" for v in values)


def main() -> None:
    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<TiltSeries AreAnglesInverted="False" LevelAngleX="0.0" LevelAngleY="0.0">
  <Angles>{_column(f"{a:.6f}" for a in TILTS)}</Angles>
  <Dose>{_column(f"{d:.6f}" for d in DOSE)}</Dose>
  <UseTilt>{_column("True" for _ in TILTS)}</UseTilt>
  <AxisAngle>{_column(f"{AXIS_ANGLE:.6f}" for _ in TILTS)}</AxisAngle>
  <CTF>
    <Param Name="PhaseShift" Value="0.0" />
    <Param Name="Amplitude" Value="0.07" />
    <Param Name="Defocus" Value="3.0" />
    <Param Name="Voltage" Value="300.0" />
    <Param Name="Cs" Value="2.7" />
    <Param Name="DefocusAngle" Value="0.0" />
    <Param Name="DefocusDelta" Value="0.0" />
    <Param Name="PixelSize" Value="{PIXEL_SIZE}" />
  </CTF>
  <GridCTF>
{_nodes(DEFOCUS_UM)}
  </GridCTF>
  <GridCTFDefocusDelta>
{_nodes(DELTA_UM)}
  </GridCTFDefocusDelta>
  <GridCTFPhase>
{_nodes(np.zeros(N))}
  </GridCTFPhase>
  <GridCTFDefocusAngle>
{_nodes(ASTIG_DEG)}
  </GridCTFDefocusAngle>
</TiltSeries>
"""
    (HERE.parent / "warp_astigmatism_series.xml").write_text(xml)

    lines = [
        f"size {SIZE}",
        f"pixelsize {PIXEL_SIZE}",
        "voltage 300.0",
        "cs 2.7",
        "amplitude 0.07",
        f"axisangle {AXIS_ANGLE}",
        f"ntilts {N}",
    ]
    lines += [
        f"{t:.6f} {d:.6f} {dd:.6f} {aa:.6f}"
        for t, d, dd, aa in zip(TILTS, DEFOCUS_UM, DELTA_UM, ASTIG_DEG)
    ]
    (HERE / "params.txt").write_text("\n".join(lines) + "\n")
    print(
        f"{N} tilts, axis angle {AXIS_ANGLE}, astig {ASTIG_DEG[0]:.0f}-{ASTIG_DEG[-1]:.0f} deg"
    )


main()
