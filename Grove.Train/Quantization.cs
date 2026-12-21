namespace Grove.Train;

public static class Quantization {
    /// <summary>Closest codebook entry, used for NF4: divide a weight by its block's largest value, then look up the nearest code.</summary>
    public static byte NearestCode(float value, float[] codebook) {
        int best = 0;
        for (int i = 1; i < codebook.Length; i++)
            if (Math.Abs(codebook[i] - value) < Math.Abs(codebook[best] - value)) best = i;
        return (byte) best;
    }

    public static (int[] Codes, float Scale) QuantSym(ReadOnlySpan<float> weights, int bits) {
        int maxCode = (1 << (bits - 1)) - 1, minCode = -(1 << (bits - 1));
        float largest = 0;
        foreach (var weight in weights) largest = Math.Max(largest, Math.Abs(weight));
        float scale = largest == 0 ? 1 : largest / maxCode;
        var codes = new int[weights.Length];
        for (int i = 0; i < weights.Length; i++) codes[i] = Math.Clamp((int) MathF.Round(weights[i] / scale), minCode, maxCode);
        return (codes, scale);
    }

    public static (int[] Codes, float Scale, int ZeroPoint) QuantAsym(ReadOnlySpan<float> weights, int bits) {
        int maxCode = (1 << bits) - 1;
        float lowest = float.MaxValue, highest = float.MinValue;
        foreach (var weight in weights) { lowest = Math.Min(lowest, weight); highest = Math.Max(highest, weight); }
        float scale = highest > lowest ? (highest - lowest) / maxCode : 1;
        int zeroPoint = (int) MathF.Round(-lowest / scale);
        var codes = new int[weights.Length];
        for (int i = 0; i < weights.Length; i++) codes[i] = Math.Clamp((int) MathF.Round(weights[i] / scale) + zeroPoint, 0, maxCode);
        return (codes, scale, zeroPoint);
    }
}
