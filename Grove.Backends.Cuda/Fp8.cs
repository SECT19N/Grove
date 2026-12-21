namespace Grove.Backends.Cuda;

public static class Fp8 {
    /// <summary>One scale per tensor maps its largest value onto the fp8 range. E4M3 tops out at 448, E5M2 at 57344.</summary>
    public static float Scale(ReadOnlySpan<float> values, float fp8Max = 448f) {
        float largest = 0;
        foreach (var value in values) largest = Math.Max(largest, Math.Abs(value));
        return largest == 0 ? 1 : largest / fp8Max;
    }
}
