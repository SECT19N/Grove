using Grove.Core;

namespace Grove.Nn;

public static class Initializers {
    /// <summary>A Dense weight is [outFeatures, inFeatures]. A conv weight is [outChannels, inChannels, kernelHeight, kernelWidth].</summary>
    public static (int FanIn, int FanOut) Fans(int[] shape) {
        int receptiveField = 1;
        for (int dim = 2; dim < shape.Length; dim++) receptiveField *= shape[dim];
        return (shape[1] * receptiveField, shape[0] * receptiveField);
    }

    public static Tensor Uniform(int[] shape, float low, float high) => low + (high - low) * Tensor.Rand(shape);
    public static Tensor Normal(int[] shape, float mean, float standardDeviation) => mean + standardDeviation * Tensor.Randn(shape);

    /// <summary>Redraws until the value lands in [low, high].</summary>
    public static float TruncatedNormal(Random random, float mean, float standardDeviation, float low, float high) {
        while (true) {
            float value = mean + standardDeviation * RandomOps.Normal(random);
            if (value >= low && value <= high) return value;
        }
    }

    public static Tensor XavierUniform(int[] shape, float gain = 1f) {
        var (fanIn, fanOut) = Fans(shape);
        float limit = gain * MathF.Sqrt(6f / (fanIn + fanOut));
        return Uniform(shape, -limit, limit);
    }

    public static Tensor XavierNormal(int[] shape, float gain = 1f) {
        var (fanIn, fanOut) = Fans(shape);
        return Normal(shape, 0, gain * MathF.Sqrt(2f / (fanIn + fanOut)));
    }

    public static Tensor HeUniform(int[] shape, float gain = 1.41421356f) {
        float limit = gain * MathF.Sqrt(3f / Fans(shape).FanIn);
        return Uniform(shape, -limit, limit);
    }

    public static Tensor HeNormal(int[] shape, float gain = 1.41421356f)
        => Normal(shape, 0, gain / MathF.Sqrt(Fans(shape).FanIn));

    public static Tensor Orthogonal(int rows, int columns, float gain = 1f) {
        bool wide = rows < columns;
        var tallRandom = Tensor.Randn(wide ? columns : rows, wide ? rows : columns);
        var (orthogonal, triangular) = Linalg.Qr(tallRandom);
        orthogonal = orthogonal * Linalg.Diagonal(triangular).Sign().Unsqueeze(0);
        return gain * (wide ? orthogonal.T : orthogonal);
    }
}
