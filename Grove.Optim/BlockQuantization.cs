namespace Grove.Optim;

/// <summary>The int8 storage for 8-bit Adam state: blocks of 2048, one linear scale per block.</summary>
public static class BlockQuantization {
    public static (sbyte[] Codes, float[] Scales) QuantizeBlockwise(float[] values, int blockSize = 2048) {
        var codes = new sbyte[values.Length];
        var scales = new float[(values.Length + blockSize - 1) / blockSize];
        for (int block = 0; block < scales.Length; block++) {
            int start = block * blockSize, end = Math.Min(start + blockSize, values.Length);
            float largest = 0;
            for (int i = start; i < end; i++) largest = Math.Max(largest, Math.Abs(values[i]));
            scales[block] = largest;
            for (int i = start; i < end; i++) codes[i] = (sbyte) (largest == 0 ? 0 : MathF.Round(127 * values[i] / largest));
        }
        return (codes, scales);
    }

    public static float[] DequantizeBlockwise(sbyte[] codes, float[] scales, int blockSize = 2048) {
        var values = new float[codes.Length];
        for (int i = 0; i < codes.Length; i++) values[i] = scales[i / blockSize] * codes[i] / 127f;
        return values;
    }
}
