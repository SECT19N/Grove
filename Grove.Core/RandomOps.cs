namespace Grove.Core;

/// <summary>Random sampling.</summary>
/// <remarks>Use it to draw from chances. For tensors full of random numbers, use <c>Tensor.Randn</c> or <c>Tensor.Rand</c>.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="RandomOps" /></example>
public static class RandomOps {
    /// <summary>Box-Muller turns two uniforms into a normal.</summary>
    /// <param name="random">Random number source.</param>
    /// <returns>A sample with mean 0 and variance 1.</returns>
    public static float Normal(Random random) {
        double first = 1.0 - random.NextDouble(), second = random.NextDouble();   // first is in (0, 1]
        return (float) (Math.Sqrt(-2 * Math.Log(first)) * Math.Cos(2 * Math.PI * second));
    }

    /// <summary>The first index whose running sum passes a uniform draw.</summary>
    /// <param name="probabilities">Probability of each index.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The chosen index.</returns>
    public static int Multinomial(ReadOnlySpan<float> probabilities, Random random) {
        double draw = random.NextDouble(), runningSum = 0;
        int lastPossible = 0;
        for (int i = 0; i < probabilities.Length; i++) {
            if (probabilities[i] <= 0) {
                continue;          // never pick a zero-probability index
            }
            runningSum += probabilities[i];
            lastPossible = i;
            if (runningSum > draw) {
                return i;
            }
        }
        return lastPossible;                              // rounding can leave the sum just under the draw
    }

    /// <summary>A sample from the gamma distribution with scale 1, by the method of Marsaglia and Tsang.</summary>
    /// <param name="shape">Shape parameter, above 0. It is also the mean.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The sample.</returns>
    public static double Gamma(double shape, Random random) {
        if (shape < 1) {
            return Gamma(shape + 1, random) * Math.Pow(1 - random.NextDouble(), 1 / shape);
        }
        double d = shape - 1.0 / 3, c = 1 / Math.Sqrt(9 * d);
        while (true) {
            double normal = Normal(random), root = 1 + c * normal;
            double cube = root * root * root;
            if (root > 0 && Math.Log(1 - random.NextDouble()) < 0.5 * normal * normal + d - d * cube + d * Math.Log(cube)) {
                return d * cube;
            }
        }
    }

    /// <summary>A sample between 0 and 1 from the beta distribution.</summary>
    /// <param name="a">First shape parameter, above 0. Larger values push toward 1.</param>
    /// <param name="b">Second shape parameter, above 0. Larger values push toward 0.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The sample.</returns>
    public static float Beta(double a, double b, Random random) {
        double first = Gamma(a, random), second = Gamma(b, random);
        return first + second is 0 ? 0.5f : (float) (first / (first + second));
    }
}
