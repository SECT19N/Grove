namespace Grove.Train;

/// <summary>Storing numbers in fewer bits.</summary>
public static class Quantization {
    /// <summary>Closest codebook entry, used for NF4: divide a weight by its block's largest value, then look up the nearest code.</summary>
    /// <param name="value">Value to encode.</param>
    /// <param name="codebook">The allowed values.</param>
    /// <returns>Index of the closest table entry.</returns>
    public static byte NearestCode(float value, float[] codebook) {
        int best = 0;
        for (int i = 1; i < codebook.Length; i++) {
            if (Math.Abs(codebook[i] - value) < Math.Abs(codebook[best] - value)) {
                best = i;
            }
        }
        return (byte) best;
    }

    /// <summary>Quantizes around zero with one scale.</summary>
    /// <param name="weights">Values to quantize.</param>
    /// <param name="bits">Bits per code.</param>
    /// <returns>The integer codes and the scale.</returns>
    public static (int[] Codes, float Scale) QuantSym(ReadOnlySpan<float> weights, int bits) {
        int maxCode = (1 << (bits - 1)) - 1, minCode = -(1 << (bits - 1));
        float largest = 0;
        foreach (float weight in weights) {
            largest = Math.Max(largest, Math.Abs(weight));
        }
        float scale = largest is 0 ? 1 : largest / maxCode;
        int[] codes = new int[weights.Length];
        for (int i = 0; i < weights.Length; i++) {
            codes[i] = Math.Clamp((int) MathF.Round(weights[i] / scale), minCode, maxCode);
        }
        return (codes, scale);
    }

    /// <summary>Quantizes the full range with a scale and a zero point.</summary>
    /// <param name="weights">Values to quantize.</param>
    /// <param name="bits">Bits per code.</param>
    /// <returns>The integer codes, the scale and the zero point.</returns>
    public static (int[] Codes, float Scale, int ZeroPoint) QuantAsym(ReadOnlySpan<float> weights, int bits) {
        int maxCode = (1 << bits) - 1;
        float lowest = float.MaxValue, highest = float.MinValue;
        foreach (float weight in weights) { lowest = Math.Min(lowest, weight); highest = Math.Max(highest, weight); }
        float scale = highest > lowest ? (highest - lowest) / maxCode : 1;
        int zeroPoint = (int) MathF.Round(-lowest / scale);
        int[] codes = new int[weights.Length];
        for (int i = 0; i < weights.Length; i++) {
            codes[i] = Math.Clamp((int) MathF.Round(weights[i] / scale) + zeroPoint, 0, maxCode);
        }
        return (codes, scale, zeroPoint);
    }
}
