// SPDX-License-Identifier: GPL-3.0-only
// Warp's 3D CTF volume (TiltSeries.MatchFull.cs:370-410) for
// tests/io/test_astigmatism_frame_convention.py. Warp keeps the astigmatism angle in
// the detector frame and applies the tilt axis angle in the back-projection, while
// pytme rotates the angle, so the two only agree as volumes. Dose and cosine
// weighting are off, so only the geometry is compared.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Warp;
using Warp.Tools;

public static class AstigmatismCtfVolume
{
    static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    public static void Main(string[] args)
    {
        string paramPath = args[0], outPath = args[1];

        int size = 0, nTilts = 0;
        float pixelSize = 1, voltage = 300, cs = 2.7f, amplitude = 0.07f, axisAngle = 0;
        var tilt = new List<float>();
        var defocus = new List<float>();
        var delta = new List<float>();
        var astig = new List<float>();

        foreach (string raw in File.ReadAllLines(paramPath))
        {
            string line = raw.Trim();
            if (line.Length == 0 || line.StartsWith("#")) continue;
            string[] p = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            float F(int i) => float.Parse(p[i], Inv);
            switch (p[0])
            {
                case "size": size = (int)F(1); break;
                case "pixelsize": pixelSize = F(1); break;
                case "voltage": voltage = F(1); break;
                case "cs": cs = F(1); break;
                case "amplitude": amplitude = F(1); break;
                case "axisangle": axisAngle = F(1); break;
                case "ntilts": nTilts = (int)F(1); break;
                default:
                    tilt.Add(F(0)); defocus.Add(F(1)); delta.Add(F(2)); astig.Add(F(3));
                    break;
            }
        }
        if (tilt.Count != nTilts)
            throw new Exception($"ntilts {nTilts} but {tilt.Count} rows");

        int sizePadded = size * 2;   // MatchFull.cs:77
        Image ctfCoords = CTF.GetCTFCoords(sizePadded, sizePadded);
        int3 stackDims = new int3(ctfCoords.Dims.X, ctfCoords.Dims.Y, nTilts);

        // Dose and cosine weighting are off, so `weighted` has no effect. It is kept to
        // match GetCTFsForOneParticle.
        CTFStruct[] Params(bool weighted)
        {
            var res = new CTFStruct[nTilts];
            for (int t = 0; t < nTilts; t++)
            {
                CTF c = new CTF
                {
                    PixelSize = (decimal)pixelSize,
                    Voltage = (decimal)voltage,
                    Cs = (decimal)cs,
                    Amplitude = (decimal)amplitude,
                    Defocus = (decimal)defocus[t],
                    DefocusDelta = (decimal)delta[t],
                    // Detector frame, as Warp stores it.
                    DefocusAngle = (decimal)astig[t],
                    PhaseShift = 0M,
                    Scale = 1M,
                    Bfactor = 0M,
                };
                res[t] = c.ToStruct();
            }
            return res;
        }

        Image ctfs = new Image(IntPtr.Zero, stackDims, true);
        GPU.CreateCTF(ctfs.GetDevice(Intent.Write), ctfCoords.GetDevice(Intent.Read),
                      IntPtr.Zero, (uint)ctfCoords.ElementsSliceComplex,
                      Params(true), false, (uint)nTilts);

        Image ctfsAbs = new Image(IntPtr.Zero, stackDims, true);
        GPU.CreateCTF(ctfsAbs.GetDevice(Intent.Write), ctfCoords.GetDevice(Intent.Read),
                      IntPtr.Zero, (uint)ctfCoords.ElementsSliceComplex,
                      Params(false), false, (uint)nTilts);
        ctfsAbs.Abs();

        Image ctfsComplex = new Image(ctfs.Dims, true, true);
        ctfsComplex.Fill(new float2(1, 0));
        ctfsComplex.Multiply(ctfs);
        ctfsComplex.Multiply(ctfs);

        // With every correction grid and level angle zero, GetAngleInAllTilts
        // (TiltSeries.cs:686-699) reduces to Matrix3.Euler(0, tilt, -axisAngle).
        float3[] angles = new float3[nTilts];
        for (int t = 0; t < nTilts; t++)
            angles[t] = Matrix3.EulerFromMatrix(
                Matrix3.Euler(0, tilt[t] * Helper.ToRad, -axisAngle * Helper.ToRad));

        Projector projCtf = new Projector(new int3(sizePadded), 1);
        Projector projWeights = new Projector(new int3(sizePadded), 1);
        projCtf.Data.Fill(new float2(0, 0)); projCtf.Weights.Fill(0);
        projWeights.Data.Fill(new float2(0, 0)); projWeights.Weights.Fill(0);

        projCtf.BackProject(ctfsComplex, ctfsAbs, angles, Matrix2.Identity());

        ctfsAbs.Fill(1);
        projWeights.BackProject(ctfsComplex, ctfsAbs, angles, Matrix2.Identity());
        projWeights.Weights.Min(1);
        projCtf.Data.Multiply(projWeights.Weights);

        Image psf = projCtf.Reconstruct(false, "C1", null, -1, -1, -1, 0);
        psf.RemapToFT(true);

        Image cropped = psf.AsPadded(new int3(size), true);
        Image asFT = cropped.AsFFT(true);
        Image result = asFT.AsReal();
        result.Multiply(1f / (sizePadded * sizePadded));

        result.WriteMRC(outPath, pixelSize, true);
        Console.WriteLine($"wrote {outPath} dims {result.Dims} ntilts {nTilts} "
                          + $"padded {sizePadded} axisangle {axisAngle}");
    }
}
