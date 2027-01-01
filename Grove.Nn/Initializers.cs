using Grove.Core;

namespace Grove.Nn;

/// <summary>Starting values for weights.</summary>
public static class Initializers {
    /// <summary>Input and output connection counts of a weight.</summary>
    /// <param name="shape">Shape of the weight.</param>
    /// <returns>The number of inputs and outputs of each unit.</returns>
    public static (int FanIn, int FanOut) Fans(int[] shape) {
        int receptiveField = 1;
        for (int dim = 2; dim < shape.Length; dim++) {
            receptiveField *= shape[dim];
        }
        return (shape[1] * receptiveField, shape[0] * receptiveField);
    }

    /// <summary>Uniform random values.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="low">Lowest value.</param>
    /// <param name="high">Highest value.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor Uniform(int[] shape, float low, float high) => Compression.LeavesEmpty ? Tensor.Zeros(shape) : low + (high - low) * Tensor.Rand(shape);

    /// <summary>Normal random values.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="mean">Center of the distribution.</param>
    /// <param name="standardDeviation">Spread of the distribution.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor Normal(int[] shape, float mean, float standardDeviation) => Compression.LeavesEmpty ? Tensor.Zeros(shape) : mean + standardDeviation * Tensor.Randn(shape);

    /// <summary>Redraws until the value lands in [low, high].</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="mean">Center of the distribution.</param>
    /// <param name="standardDeviation">Spread of the distribution.</param>
    /// <param name="low">Lowest value.</param>
    /// <param name="high">Highest value.</param>
    /// <returns>One value inside the range.</returns>
    public static float TruncatedNormal(Random random, float mean, float standardDeviation, float low, float high) {
        while (true) {
            float value = mean + standardDeviation * RandomOps.Normal(random);
            if (value >= low && value <= high) {
                return value;
            }
        }
    }

    /// <summary>Uniform values scaled by fan-in plus fan-out.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="gain">Extra multiplier.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor XavierUniform(int[] shape, float gain = 1f) {
        (int fanIn, int fanOut) = Fans(shape);
        float limit = gain * MathF.Sqrt(6f / (fanIn + fanOut));
        return Uniform(shape, -limit, limit);
    }

    /// <summary>Normal values scaled by fan-in plus fan-out.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="gain">Extra multiplier.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor XavierNormal(int[] shape, float gain = 1f) {
        (int fanIn, int fanOut) = Fans(shape);
        return Normal(shape, 0, gain * MathF.Sqrt(2f / (fanIn + fanOut)));
    }

    /// <summary>Uniform values scaled by fan-in.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="gain">Extra multiplier.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor HeUniform(int[] shape, float gain = 1.41421356f) {
        float limit = gain * MathF.Sqrt(3f / Fans(shape).FanIn);
        return Uniform(shape, -limit, limit);
    }

    /// <summary>Normal values scaled by fan-in.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="gain">Extra multiplier.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor HeNormal(int[] shape, float gain = 1.41421356f)
        => Normal(shape, 0, gain / MathF.Sqrt(Fans(shape).FanIn));

    /// <summary>Matrix with orthogonal rows or columns.</summary>
    /// <param name="rows">Number of rows.</param>
    /// <param name="columns">Number of columns.</param>
    /// <param name="gain">Extra multiplier.</param>
    /// <returns>A matrix with orthogonal rows or columns.</returns>
    public static Tensor Orthogonal(int rows, int columns, float gain = 1f) {
        bool wide = rows < columns;
        Tensor tallRandom = Tensor.Randn(wide ? columns : rows, wide ? rows : columns);
        (Tensor? orthogonal, Tensor? triangular) = Linalg.Qr(tallRandom);
        orthogonal = orthogonal * Linalg.Diagonal(triangular).Sign().Unsqueeze(0);
        return gain * (wide ? orthogonal.T : orthogonal);
    }

    /// <summary>Normal values with variance 1 / fan-in.</summary>
    /// <param name="shape">Shape of the weights.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor LecunNormal(int[] shape) => Normal(shape, 0, 1f / MathF.Sqrt(Fans(shape).FanIn));

    /// <summary>Uniform values with variance 1 / fan-in.</summary>
    /// <param name="shape">Shape of the weights.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor LecunUniform(int[] shape) {
        float limit = MathF.Sqrt(3f / Fans(shape).FanIn);
        return Uniform(shape, -limit, limit);
    }

    /// <summary>A tensor of normal values, redrawn until they fall inside the range.</summary>
    /// <param name="shape">Shape of the result.</param>
    /// <param name="mean">Center of the distribution.</param>
    /// <param name="standardDeviation">Spread of the distribution.</param>
    /// <param name="low">Smallest allowed value.</param>
    /// <param name="high">Largest allowed value.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The starting weights.</returns>
    public static Tensor TruncatedNormal(int[] shape, float mean, float standardDeviation, float low, float high, Random random) {
        int count = 1;
        foreach (int size in shape) {
            count *= size;
        }
        float[] values = new float[count];
        for (int i = 0; i < count; i++) {
            values[i] = TruncatedNormal(random, mean, standardDeviation, low, high);
        }
        return Tensor.FromArray(values, shape);
    }
}
