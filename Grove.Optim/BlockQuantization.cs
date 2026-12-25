using Grove.Core;

namespace Grove.Optim;

/// <summary>An optimizer moment held as 8-bit codes with one scale per block.</summary>
public sealed class QuantizedState {
    private readonly sbyte[] codes;
    private readonly float[] scales;

    /// <summary>Wraps compressed data.</summary>
    /// <param name="codes">8-bit codes.</param>
    /// <param name="scales">One scale per block.</param>
    private QuantizedState(sbyte[] codes, float[] scales) {
        this.codes = codes;
        this.scales = scales;
    }

    /// <summary>The codes and scales as tensors, for saving.</summary>
    internal (Tensor Codes, Tensor Scales) Stored => (Tensor.FromArray(Array.ConvertAll(codes, code => (float) code), codes.Length), Tensor.FromArray(scales, scales.Length));

    /// <summary>Restores a saved state.</summary>
    /// <param name="codes">Saved codes.</param>
    /// <param name="scales">Saved scales.</param>
    /// <returns>The state.</returns>
    internal static QuantizedState Restore(Tensor codes, Tensor scales) => new(Array.ConvertAll(codes.ToArray(), code => (sbyte) code), scales.ToArray());

    /// <summary>Compresses a tensor.</summary>
    /// <param name="values">Tensor to compress.</param>
    /// <returns>The compressed copy.</returns>
    public static QuantizedState From(Tensor values) {
        (sbyte[] codes, float[] scales) = BlockQuantization.QuantizeBlockwise(values.ToArray());
        return new QuantizedState(codes, scales);
    }

    /// <summary>Expands back to a tensor.</summary>
    /// <param name="shape">Shape of the result.</param>
    /// <returns>The restored tensor, with rounding error.</returns>
    public Tensor ToTensor(int[] shape) => Tensor.FromArray(BlockQuantization.DequantizeBlockwise(codes, scales), shape);
}

/// <summary>The int8 storage for 8-bit Adam state: blocks of 2048, one linear scale per block.</summary>
public static class BlockQuantization {
    /// <summary>Stores values as int8 with one scale per block.</summary>
    /// <param name="values">Values to compress.</param>
    /// <param name="blockSize">Values that share a scale.</param>
    /// <returns>The codes and one scale per block.</returns>
    public static (sbyte[] Codes, float[] Scales) QuantizeBlockwise(float[] values, int blockSize = 2048) {
        sbyte[] codes = new sbyte[values.Length];
        float[] scales = new float[(values.Length + blockSize - 1) / blockSize];
        for (int block = 0; block < scales.Length; block++) {
            int start = block * blockSize, end = Math.Min(start + blockSize, values.Length);
            float largest = 0;
            for (int i = start; i < end; i++) {
                largest = Math.Max(largest, Math.Abs(values[i]));
            }
            scales[block] = largest;
            for (int i = start; i < end; i++) {
                codes[i] = (sbyte) (largest is 0 ? 0 : MathF.Round(127 * values[i] / largest));
            }
        }
        return (codes, scales);
    }

    /// <summary>Restores values from int8 codes and block scales.</summary>
    /// <param name="codes">The int8 codes.</param>
    /// <param name="scales">One scale per block.</param>
    /// <param name="blockSize">Values that share a scale.</param>
    /// <returns>The restored values.</returns>
    public static float[] DequantizeBlockwise(sbyte[] codes, float[] scales, int blockSize = 2048) {
        float[] values = new float[codes.Length];
        for (int i = 0; i < codes.Length; i++) {
            values[i] = scales[i / blockSize] * codes[i] / 127f;
        }
        return values;
    }
}
