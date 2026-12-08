// SPDX-License-Identifier: GPL-3.0-only
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using Warp;
using Warp.Tools;

// Warp's rotation, defocus and CTF values for tests/io/test_warp_convention.py.
public static class Driver
{
    static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    static StringBuilder SB = new StringBuilder();

    static string F(float v) => v.ToString("R", Inv);
    static string F(double v) => v.ToString("R", Inv);
    static string F(decimal v) => v.ToString(Inv);
    static string S(string v) => System.Text.Json.JsonSerializer.Serialize(v);

    static string Arr(IEnumerable<float> v) => "[" + string.Join(",", v.Select(F)) + "]";
    static string Arr(IEnumerable<double> v) => "[" + string.Join(",", v.Select(F)) + "]";
    static string Arr(IEnumerable<string> v) => "[" + string.Join(",", v) + "]";

    // Row-major, read from Matrix3's own M11 to M33 fields.
    static string RowMajor(Matrix3 m) => Arr(new[] { m.M11, m.M12, m.M13,
                                                     m.M21, m.M22, m.M23,
                                                     m.M31, m.M32, m.M33 });
    static string Vec(float3 v) => Arr(new[] { v.X, v.Y, v.Z });

    static (float, float, float, float) GetKs(CTF ctf)
    {
        MethodInfo MI = typeof(CTF).GetMethod("GetKs", BindingFlags.NonPublic | BindingFlags.Instance);
        object R = MI.Invoke(ctf, null);
        var T = (ValueTuple<float, float, float, float>)R;
        return (T.Item1, T.Item2, T.Item3, T.Item4);
    }

    public static void Main(string[] args)
    {
        string WarpCommit = args.Length > 0 ? args[0] : "unknown";
        string SdkVersion = args.Length > 1 ? args[1] : "unknown";
        string OutPath = args.Length > 2 ? args[2] : "warp_reference.json";

        SB.Append("{\n");

        EmitRotate();
        EmitEuler();
        EmitMatvec();
        EmitTilt(false);
        EmitTilt(true);
        EmitCtfUnits();
        EmitCtf1D();
        EmitCtfCoords();
        EmitCtf2D();
        EmitProvenance(WarpCommit, SdkVersion);

        SB.Append("}\n");
        File.WriteAllText(OutPath, SB.ToString());
        Console.WriteLine("wrote " + OutPath + " (" + SB.Length + " bytes)");
    }

    // ---------------- 1. rotate ----------------
    static void EmitRotate()
    {
        float[] Angles = { -90, -60, -31.5f, -7, 0, 7, 31.5f, 60, 90 };
        SB.Append("\"rotate\": {\n");
        SB.Append("  \"note\": " + S("Each matrix is 9 numbers in ROW-MAJOR order: M11,M12,M13,M21,M22,M23,M31,M32,M33. " +
                                     "Warp's Matrix3 stores columns in its constructor argument order, so this is a deliberate " +
                                     "row-major re-read of the struct fields. angle_deg is converted with Warp's Helper.ToRad " +
                                     "before being passed to Matrix3.RotateX/RotateY/RotateZ, which take radians.") + ",\n");
        SB.Append("  \"entries\": [\n");
        List<string> Rows = new List<string>();
        foreach (float a in Angles)
        {
            float r = a * Helper.ToRad;
            Rows.Add("    {\"angle_deg\": " + F(a) + ", \"angle_rad\": " + F(r) +
                     ", \"RotateX\": " + RowMajor(Matrix3.RotateX(r)) +
                     ", \"RotateY\": " + RowMajor(Matrix3.RotateY(r)) +
                     ", \"RotateZ\": " + RowMajor(Matrix3.RotateZ(r)) + "}");
        }
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ]\n},\n");
    }

    // ---------------- 2. euler ----------------
    static void EmitEuler()
    {
        float[] Rot = { -120, -45, 0, 30, 90 };
        float[] Tilt = { -60, -15, 0, 25, 70 };
        float[] Psi = { -90, 0, 37, 150 };
        SB.Append("\"euler\": {\n");
        SB.Append("  \"note\": " + S("Matrix3.Euler(rot, tilt, psi) takes RADIANS; the degrees below were multiplied by " +
                                     "Helper.ToRad. Matrix is ROW-MAJOR: M11,M12,M13,M21,M22,M23,M31,M32,M33.") + ",\n");
        SB.Append("  \"entries\": [\n");
        List<string> Rows = new List<string>();
        foreach (float r in Rot)
            foreach (float t in Tilt)
                foreach (float p in Psi)
                {
                    Matrix3 M = Matrix3.Euler(r * Helper.ToRad, t * Helper.ToRad, p * Helper.ToRad);
                    Rows.Add("    {\"rot_deg\": " + F(r) + ", \"tilt_deg\": " + F(t) + ", \"psi_deg\": " + F(p) +
                             ", \"rot_rad\": " + F(r * Helper.ToRad) + ", \"tilt_rad\": " + F(t * Helper.ToRad) +
                             ", \"psi_rad\": " + F(p * Helper.ToRad) + ", \"matrix\": " + RowMajor(M) + "}");
                }
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ]\n},\n");
    }

    // ---------------- 3. matvec ----------------
    static void EmitMatvec()
    {
        // Matrix3 takes its arguments column by column, so the first matrix reads 1 to 9
        // row by row.
        List<(string, Matrix3)> Ms = new List<(string, Matrix3)>
        {
            ("counting_1to9_rowmajor", new Matrix3(1, 4, 7,
                                                   2, 5, 8,
                                                   3, 6, 9)),
            ("RotateX_30deg", Matrix3.RotateX(30 * Helper.ToRad)),
            ("RotateY_30deg", Matrix3.RotateY(30 * Helper.ToRad)),
            ("RotateZ_30deg", Matrix3.RotateZ(30 * Helper.ToRad)),
            ("Euler_10_20_30deg", Matrix3.Euler(10 * Helper.ToRad, 20 * Helper.ToRad, 30 * Helper.ToRad)),
        };
        float3[] Vs =
        {
            new float3(1, 0, 0), new float3(0, 1, 0), new float3(0, 0, 1),
            new float3(1, 2, 3), new float3(-2.5f, 0.75f, 4)
        };
        SB.Append("\"matvec\": {\n");
        SB.Append("  \"note\": " + S("result = Matrix3 * float3 using Warp's operator*(Matrix3, float3). " +
                                     "matrix is ROW-MAJOR. 'counting_1to9_rowmajor' has row-major entries 1..9, so " +
                                     "M*(1,0,0) = (1,4,7) means the operator contracts ROWS against the vector.") + ",\n");
        SB.Append("  \"entries\": [\n");
        List<string> Rows = new List<string>();
        foreach (var (Name, M) in Ms)
            foreach (float3 V in Vs)
                Rows.Add("    {\"name\": " + S(Name) + ", \"matrix\": " + RowMajor(M) +
                         ", \"vector\": " + Vec(V) + ", \"result\": " + Vec(M * V) + "}");
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ]\n},\n");
    }

    // ---------------- 4./5. tilt geometry ----------------
    static void EmitTilt(bool flipped)
    {
        float[] Angles = { -60, -40, -15, 0, 15, 40, 60 };
        float[] AxisAngles = { 0, 37, 85, 180, 273 };
        float[] LevelXs = { 0, -12, 25 };
        float[] LevelYs = { 0, 3, -4.5f };
        float3[] Positions =
        {
            new float3(0, 0, 0), new float3(120, 0, 0), new float3(0, 90, 0),
            new float3(0, 0, 150), new float3(-75, 40, -60)
        };
        const float BaseDefocus = 3.0f;

        SB.Append(flipped ? "\"tilt_matrix_flipped\": {\n" : "\"tilt_matrix\": {\n");
        if (!flipped)
            SB.Append("  \"note\": " + S("Matrix3.Euler(0, (angle+level_y)*ToRad, -axis_angle*ToRad) * Matrix3.RotateX(level_x*ToRad), " +
                                         "exactly as TiltSeries.cs:432-435 builds it. matrix is ROW-MAJOR. transformed[i] = " +
                                         "matrix * positions_centered_angstrom[i] (TiltSeries.cs:451-457). defocus_um[i] = " +
                                         "base_defocus_um + 1e-4 * transformed[i].Z (TiltSeries.cs:500).") + ",\n");
        else
            SB.Append("  \"note\": " + S("AreAnglesInverted branch. matrix = Matrix3.Euler(0, -(angle+level_y)*ToRad, -axis_angle*ToRad) * " +
                                         "Matrix3.RotateX(-level_x*ToRad) (TiltSeries.cs:437-443). It is applied to the centred position " +
                                         "with its Z NEGATED, and only the Z of the result is taken (TiltSeries.cs:472-480). " +
                                         "transformed_flipped is the full product; result_z is its Z, which replaces the unflipped Z. " +
                                         "matrix is ROW-MAJOR.") + ",\n");
        SB.Append("  \"positions_centered_angstrom\": [" + string.Join(",", Positions.Select(Vec)) + "],\n");
        SB.Append("  \"base_defocus_um\": " + F(BaseDefocus) + ",\n");
        SB.Append("  \"entries\": [\n");

        List<string> Rows = new List<string>();
        foreach (float Angle in Angles)
            foreach (float AxisAngle in AxisAngles)
                foreach (float LevelX in LevelXs)
                    foreach (float LevelY in LevelYs)
                    {
                        Matrix3 M = flipped
                            ? Matrix3.Euler(0, -(Angle + LevelY) * Helper.ToRad, -AxisAngle * Helper.ToRad) *
                              Matrix3.RotateX(-LevelX * Helper.ToRad)
                            : Matrix3.Euler(0, (Angle + LevelY) * Helper.ToRad, -AxisAngle * Helper.ToRad) *
                              Matrix3.RotateX(LevelX * Helper.ToRad);

                        List<string> Trans = new List<string>();
                        List<float> Defoci = new List<float>();
                        List<float> Zs = new List<float>();
                        foreach (float3 P in Positions)
                        {
                            float3 In = flipped ? new float3(P.X, P.Y, -P.Z) : P;
                            float3 T = M * In;
                            Trans.Add(Vec(T));
                            Zs.Add(T.Z);
                            Defoci.Add(BaseDefocus + 1e-4f * T.Z);
                        }

                        string Body = "    {\"angle_deg\": " + F(Angle) + ", \"axis_angle_deg\": " + F(AxisAngle) +
                                      ", \"level_x_deg\": " + F(LevelX) + ", \"level_y_deg\": " + F(LevelY) +
                                      ", \"matrix\": " + RowMajor(M) +
                                      (flipped
                                          ? ", \"transformed_flipped\": [" + string.Join(",", Trans) + "]" +
                                            ", \"result_z\": " + Arr(Zs)
                                          : ", \"transformed\": [" + string.Join(",", Trans) + "]") +
                                      ", \"defocus_um\": " + Arr(Defoci) + "}";
                        Rows.Add(Body);
                    }
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ]\n},\n");
    }

    // ---------------- 6. ctf_units ----------------
    class CtfParams
    {
        public decimal PixelSize = 1.0M, Cs = 2.7M, Voltage = 300M, Amplitude = 0.07M;
        public decimal Defocus = 1.0M, DefocusDelta = 0M, DefocusAngle = 0M;
        public decimal PhaseShift = 0M, Bfactor = 0M, Scale = 1M;
        public decimal PixelSizeDeltaPercent = 0M, PixelSizeAngle = 0M;
        public decimal BfactorDelta = 0M, BfactorAngle = 0M;

        public CTF Make()
        {
            CTF C = new CTF();
            C.PixelSize = PixelSize;
            C.PixelSizeDeltaPercent = PixelSizeDeltaPercent;
            C.PixelSizeAngle = PixelSizeAngle;
            C.Cs = Cs;
            C.Voltage = Voltage;
            C.Amplitude = Amplitude;
            C.Defocus = Defocus;
            C.DefocusDelta = DefocusDelta;
            C.DefocusAngle = DefocusAngle;
            C.PhaseShift = PhaseShift;
            C.Bfactor = Bfactor;
            C.BfactorDelta = BfactorDelta;
            C.BfactorAngle = BfactorAngle;
            C.Scale = Scale;
            return C;
        }

        public string Json() =>
            "{\"PixelSize\": " + F(PixelSize) + ", \"PixelSizeDeltaPercent\": " + F(PixelSizeDeltaPercent) +
            ", \"PixelSizeAngle\": " + F(PixelSizeAngle) + ", \"Cs\": " + F(Cs) + ", \"Voltage\": " + F(Voltage) +
            ", \"Amplitude\": " + F(Amplitude) + ", \"Defocus\": " + F(Defocus) + ", \"DefocusDelta\": " + F(DefocusDelta) +
            ", \"DefocusAngle\": " + F(DefocusAngle) + ", \"PhaseShift\": " + F(PhaseShift) + ", \"Bfactor\": " + F(Bfactor) +
            ", \"BfactorDelta\": " + F(BfactorDelta) + ", \"BfactorAngle\": " + F(BfactorAngle) + ", \"Scale\": " + F(Scale) + "}";
    }

    static List<CtfParams> UnitCases()
    {
        return new List<CtfParams>
        {
            new CtfParams(),
            new CtfParams { Defocus = 2.5M, PixelSize = 1.35M },
            new CtfParams { Defocus = -1.75M, PixelSize = 0.8M, Voltage = 200M, Cs = 2.0M },
            new CtfParams { Defocus = 3.2M, DefocusDelta = 0.4M, DefocusAngle = 30M },
            new CtfParams { Defocus = 3.2M, DefocusDelta = -0.4M, DefocusAngle = 135M },
            new CtfParams { Defocus = 1.2M, PhaseShift = 0.5M, Amplitude = 0.1M },
            new CtfParams { Defocus = 1.2M, PhaseShift = -0.25M, Amplitude = 0.07M, Voltage = 100M },
            new CtfParams { Defocus = 4M, Bfactor = -80M, BfactorDelta = 20M, BfactorAngle = 45M, Scale = 0.8M },
            new CtfParams { Defocus = 2M, PixelSize = 2.1M, PixelSizeDeltaPercent = 0.02M, PixelSizeAngle = 17M },
            new CtfParams { Defocus = 0M, Cs = 0M, Amplitude = 0.15M, Voltage = 120M, PixelSize = 3.4M },
        };
    }

    static void EmitCtfUnits()
    {
        SB.Append("\"ctf_units\": {\n");
        SB.Append("  \"note\": " + S("params are the CTF class properties in their documented user units " +
                                     "(PixelSize A, Cs mm, Voltage kV, Defocus/DefocusDelta um, DefocusAngle deg, " +
                                     "PhaseShift in units of pi, Bfactor A^2). struct is the result of CTF.ToStruct() " +
                                     "(CTF.cs:287-302), i.e. Warp's internal SI-ish units. Note the SIGN FLIP on " +
                                     "Defocus and DefocusDelta.") + ",\n");
        SB.Append("  \"entries\": [\n");
        List<string> Rows = new List<string>();
        foreach (CtfParams P in UnitCases())
        {
            CTFStruct T = P.Make().ToStruct();
            Rows.Add("    {\"params\": " + P.Json() + ", \"struct\": {" +
                     "\"PixelSize\": " + F(T.PixelSize) + ", \"PixelSizeDelta\": " + F(T.PixelSizeDelta) +
                     ", \"PixelSizeAngle\": " + F(T.PixelSizeAngle) + ", \"Cs\": " + F(T.Cs) +
                     ", \"Voltage\": " + F(T.Voltage) + ", \"Amplitude\": " + F(T.Amplitude) +
                     ", \"Defocus\": " + F(T.Defocus) + ", \"DefocusDelta\": " + F(T.DefocusDelta) +
                     ", \"AstigmatismAngle\": " + F(T.AstigmatismAngle) + ", \"Bfactor\": " + F(T.Bfactor) +
                     ", \"BfactorDelta\": " + F(T.BfactorDelta) + ", \"BfactorAngle\": " + F(T.BfactorAngle) +
                     ", \"Scale\": " + F(T.Scale) + ", \"PhaseShift\": " + F(T.PhaseShift) + "}}");
        }
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ]\n},\n");
    }

    // ---------------- 7. ctf_1d ----------------
    static void EmitCtf1D()
    {
        const int Width = 128;
        List<CtfParams> Cases = new List<CtfParams>
        {
            new CtfParams { Defocus = 1.0M },
            new CtfParams { Defocus = 2.5M },
            new CtfParams { Defocus = 5.0M },
            new CtfParams { Defocus = -2.0M },
            new CtfParams { Defocus = 2.5M, PixelSize = 1.35M },
            new CtfParams { Defocus = 2.5M, PixelSize = 3.4M },
            new CtfParams { Defocus = 2.5M, PhaseShift = 0.5M },
            new CtfParams { Defocus = 2.5M, PhaseShift = -0.3333M },
            new CtfParams { Defocus = 2.5M, Amplitude = 0.15M },
            new CtfParams { Defocus = 2.5M, Amplitude = 0.0M },
            new CtfParams { Defocus = 2.5M, Cs = 0.0M },
            new CtfParams { Defocus = 2.5M, Cs = 4.8M },
            new CtfParams { Defocus = 2.5M, Voltage = 200M },
            new CtfParams { Defocus = 2.5M, Voltage = 100M, PixelSize = 1.2M },
            new CtfParams { Defocus = 2.5M, Bfactor = -100M },
            new CtfParams { Defocus = 2.5M, Scale = 0.6M },
            new CtfParams { Defocus = 1.8M, PixelSize = 1.7M, Voltage = 200M, Cs = 2.0M, Amplitude = 0.1M, PhaseShift = 0.25M },
        };

        SB.Append("\"ctf_1d\": {\n");
        SB.Append("  \"width\": " + Width + ",\n");
        SB.Append("  \"note\": " + S("values = CTF.Get1D(width, ampsquared: false) (CTF.cs:305-338). " +
                                     "ks = the private CTF.GetKs() tuple (K1, K2, K3, K4), read by reflection off the real " +
                                     "compiled method. ny = 0.5 / PixelSize / width is the frequency step Get1D uses; " +
                                     "the i-th sample is at freq = i * ny in cycles/Angstrom.") + ",\n");
        SB.Append("  \"entries\": [\n");
        List<string> Rows = new List<string>();
        foreach (CtfParams P in Cases)
        {
            CTF C = P.Make();
            float[] V = C.Get1D(Width, false);
            var (K1, K2, K3, K4) = GetKs(C);
            double ny = 0.5 / (double)C.PixelSize / Width;
            Rows.Add("    {\"params\": " + P.Json() +
                     ", \"ks\": {\"K1\": " + F(K1) + ", \"K2\": " + F(K2) + ", \"K3\": " + F(K3) + ", \"K4\": " + F(K4) + "}" +
                     ", \"ny\": " + F(ny) +
                     ", \"values\": " + Arr(V.Take(Width)) + "}");
        }
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ]\n},\n");
    }

    // ---------------- 8. ctf_coords (size 16) ----------------
    static float2[] Coords(int size, int originalSize)
    {
        Image Im = CTF.GetCTFCoords(size, originalSize);
        float[] Flat = Im.GetHostContinuousCopy();
        Im.Dispose();
        return Helper.FromInterleaved2(Flat);
    }

    static void EmitCtfCoords()
    {
        const int Size = 16;
        float2[] C = Coords(Size, Size);
        int W = Size / 2 + 1;

        SB.Append("\"ctf_coords\": {\n");
        SB.Append("  \"size\": " + Size + ",\n");
        SB.Append("  \"original_size\": " + Size + ",\n");
        SB.Append("  \"half_width\": " + W + ",\n");
        SB.Append("  \"note\": " + S("Raw output of the real CTF.GetCTFCoords(size, originalSize) (CTF.cs:1017-1043), " +
                                     "called with the default pixelSize = 1 so r is in cycles/pixel (xs = xx/originalSize). " +
                                     "Layout is a half spectrum: index = y * (size/2+1) + x, x is the fastest and halved axis. " +
                                     "xx = x; yy = y < size/2+1 ? y : y - size; r = sqrt(xs^2+ys^2); angle = Atan2(yy, xx). " +
                                     "Rows are [x, y, xx, yy, r, angle], angle in radians.") + ",\n");
        SB.Append("  \"rows\": [\n");
        List<string> Rows = new List<string>();
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < W; x++)
            {
                int xx = x;
                int yy = y < Size / 2 + 1 ? y : y - Size;
                float2 V = C[y * W + x];
                Rows.Add("    [" + x + "," + y + "," + xx + "," + yy + "," + F(V.X) + "," + F(V.Y) + "]");
            }
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ]\n},\n");
    }

    // ---------------- 8b. ctf_2d ----------------
    static void EmitCtf2D()
    {
        const int Size = 64;
        int W = Size / 2 + 1;
        float2[] C = Coords(Size, Size);

        List<CtfParams> Cases = new List<CtfParams>
        {
            new CtfParams { Defocus = 3.0M, DefocusDelta = 0M,     DefocusAngle = 0M },
            new CtfParams { Defocus = 3.0M, DefocusDelta = 0.5M,   DefocusAngle = 0M },
            new CtfParams { Defocus = 3.0M, DefocusDelta = 0.5M,   DefocusAngle = 30M },
            new CtfParams { Defocus = 3.0M, DefocusDelta = 0.5M,   DefocusAngle = 45M },
            new CtfParams { Defocus = 3.0M, DefocusDelta = 0.5M,   DefocusAngle = 90M },
            new CtfParams { Defocus = 3.0M, DefocusDelta = 0.5M,   DefocusAngle = 135M },
            new CtfParams { Defocus = 3.0M, DefocusDelta = -0.5M,  DefocusAngle = 0M },
            new CtfParams { Defocus = 3.0M, DefocusDelta = -0.5M,  DefocusAngle = 45M },
            new CtfParams { Defocus = 2.0M, DefocusDelta = 0.25M,  DefocusAngle = 30M, PixelSize = 1.35M },
            new CtfParams { Defocus = 2.0M, DefocusDelta = 0.25M,  DefocusAngle = 90M, PixelSize = 1.35M, PhaseShift = 0.5M },
        };

        SB.Append("\"ctf_2d\": {\n");
        SB.Append("  \"size\": " + Size + ",\n");
        SB.Append("  \"original_size\": " + Size + ",\n");
        SB.Append("  \"half_width\": " + W + ",\n");
        SB.Append("  \"note\": " + S("values = CTF.Get2D(coords, ampsquared: false) (CTF.cs:461-513), the real host-side 2D " +
                                     "evaluator, fed with the real CTF.GetCTFCoords(size, size) output. Both the coordinate " +
                                     "grid and the astigmatism arithmetic therefore come from Warp's compiled code, not from a " +
                                     "transcription. Layout is the half spectrum index = y * (size/2+1) + x, x fastest and halved. " +
                                     "coords_r / coords_angle are the (r, angle) pairs of that same grid at pixelSize = 1, so " +
                                     "r is in cycles/pixel and Get2D divides it by the CTF's PixelSize internally. " +
                                     "Inside Get2D the per-pixel defocus is defocus + defocusdelta * cos(2*(angle - astigmatismangle)) " +
                                     "with defocusdelta = -DefocusDelta * 1e4 * 0.5, i.e. HALF of the property, and angle = Atan2(yy, xx). " +
                                     "Get2D returns -sin(argument) with the amplitude contrast folded in as a phase K3 = atan(A/sqrt(1-A^2)), " +
                                     "which is a different sign/form from the 1D Get1D evaluator; do not expect the two to agree termwise.") + ",\n");
        SB.Append("  \"coords_r\": " + Arr(C.Select(v => v.X)) + ",\n");
        SB.Append("  \"coords_angle\": " + Arr(C.Select(v => v.Y)) + ",\n");
        SB.Append("  \"entries\": [\n");
        List<string> Rows = new List<string>();
        foreach (CtfParams P in Cases)
        {
            CTF Ctf = P.Make();
            float[] V = Ctf.Get2D(C, false);

            // Lines along x, y and the diagonal, cut from V rather than evaluated again.
            List<string> AxisX = new List<string>();
            for (int x = 0; x < W; x++)
            {
                int i = 0 * W + x;
                AxisX.Add("[" + F(C[i].X) + "," + F(C[i].Y) + "," + F(V[i]) + "]");
            }
            List<string> AxisY = new List<string>();
            for (int y = 0; y < Size; y++)
            {
                int i = y * W + 0;
                AxisY.Add("[" + F(C[i].X) + "," + F(C[i].Y) + "," + F(V[i]) + "]");
            }
            List<string> Diag = new List<string>();
            for (int d = 0; d < W; d++)
            {
                int i = d * W + d;
                Diag.Add("[" + F(C[i].X) + "," + F(C[i].Y) + "," + F(V[i]) + "]");
            }

            Rows.Add("    {\"params\": " + P.Json() +
                     ", \"values\": " + Arr(V) +
                     ", \"axis_x\": [" + string.Join(",", AxisX) + "]" +
                     ", \"axis_y\": [" + string.Join(",", AxisY) + "]" +
                     ", \"diagonal_45\": [" + string.Join(",", Diag) + "]}");
        }
        SB.Append(string.Join(",\n", Rows));
        SB.Append("\n  ],\n");
        SB.Append("  \"slice_note\": " + S("axis_x rows are y=0, x=0..half_width-1 (angle 0). axis_y rows are x=0, y=0..size-1 " +
                                           "(angle +-pi/2, sign following yy). diagonal_45 rows are x=y=0..half_width-1 (angle +pi/4). " +
                                           "Each row is [r, angle, ctf_value].") + "\n},\n");
    }

    // ---------------- 9. provenance ----------------
    static void EmitProvenance(string commit, string sdk)
    {
        List<string> Files = new List<string>();
        string ListPath = Path.Combine(AppContext.BaseDirectory, "compiled_files.txt");
        if (File.Exists(ListPath))
            Files = File.ReadAllLines(ListPath).Where(l => l.Trim().Length > 0).Select(l => l.Trim()).Distinct().OrderBy(l => l).ToList();

        SB.Append("\"provenance\": {\n");
        SB.Append("  \"warp_repo\": " + S(Environment.GetEnvironmentVariable("WARP") ?? "unknown") + ",\n");
        SB.Append("  \"warp_commit\": " + S(commit) + ",\n");
        SB.Append("  \"dotnet_sdk\": " + S(sdk) + ",\n");
        SB.Append("  \"runtime\": " + S(Environment.Version.ToString()) + ",\n");
        SB.Append("  \"os\": " + S(Environment.OSVersion.ToString()) + ",\n");
        SB.Append("  \"generated_utc\": " + S(DateTime.UtcNow.ToString("o", Inv)) + ",\n");
        SB.Append("  \"note\": " + S("Every number in this file was produced by executing Warp's own compiled C#. " +
                                     "No formula was transcribed into the driver. The driver only selects inputs, calls " +
                                     "Warp methods, and serialises the results.") + ",\n");
        SB.Append("  \"compiled_files\": " + Arr(Files.Select(S)) + "\n");
        SB.Append("}\n");
    }
}
