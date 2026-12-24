namespace Grove.Backends.Cuda;

/// <summary>Scaling for 8-bit floating point.</summary>
public static class Fp8 {
    /// <summary>One scale per tensor maps its largest value onto the fp8 range. E4M3 tops out at 448, E5M2 at 57344.</summary>
    /// <param name="values">Values that will be cast to fp8.</param>
    /// <param name="fp8Max">Largest value the fp8 format can hold.</param>
    /// <returns>The factor that fits the values into the 8-bit range.</returns>
    public static float Scale(ReadOnlySpan<float> values, float fp8Max = 448f) {
        float largest = 0;
        foreach (float value in values) {
            largest = Math.Max(largest, Math.Abs(value));
        }
        return largest is 0 ? 1 : largest / fp8Max;
    }
}
