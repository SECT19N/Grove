namespace Grove.Core;

public static class RandomOps {
    /// <summary>Box-Muller turns two uniforms into a normal.</summary>
    public static float Normal(Random random) {
        double first = 1.0 - random.NextDouble(), second = random.NextDouble();   // first is in (0, 1]
        return (float) (Math.Sqrt(-2 * Math.Log(first)) * Math.Cos(2 * Math.PI * second));
    }

    /// <summary>The first index whose running sum passes a uniform draw.</summary>
    public static int Multinomial(ReadOnlySpan<float> probabilities, Random random) {
        double draw = random.NextDouble(), runningSum = 0;
        int lastPossible = 0;
        for (int i = 0; i < probabilities.Length; i++) {
            if (probabilities[i] <= 0) continue;          // never pick a zero-probability index
            runningSum += probabilities[i];
            lastPossible = i;
            if (runningSum > draw) return i;
        }
        return lastPossible;                              // rounding can leave the sum just under the draw
    }
}
