namespace Grove.Generate;

/// <summary>Picking the next token from logits.</summary>
/// <remarks>Use it if you write your own loop. <see cref="Generator"/> does all of it. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="Sampling" /></example>
public static class Sampling {
    /// <summary>Temperature, then top-k, then top-p on what is left. Temperature 0 is greedy.</summary>
    /// <param name="logits">Score of each token.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="temperature">Higher is more random.</param>
    /// <param name="topK">Keep only this many best tokens. 0 keeps all.</param>
    /// <param name="topP">Keep the best tokens up to this total probability.</param>
    /// <returns>The chosen token id.</returns>
    public static int Sample(float[] logits, Random random, float temperature = 1f, int topK = 0, float topP = 1f) {
        if (temperature <= 0) {
            return Array.IndexOf(logits, logits.Max());
        }
        int vocabularySize = logits.Length;
        int[] ranked = Enumerable.Range(0, vocabularySize).OrderByDescending(token => logits[token]).ToArray();
        int candidateCount = topK > 0 ? Math.Min(topK, vocabularySize) : vocabularySize;
        double largestLogit = logits[ranked[0]], total = 0;
        double[] probabilities = new double[candidateCount];
        for (int rank = 0; rank < candidateCount; rank++) {
            probabilities[rank] = Math.Exp((logits[ranked[rank]] - largestLogit) / temperature);
            total += probabilities[rank];
        }
        double cumulative = 0;
        int keptCount = candidateCount;
        for (int rank = 0; rank < candidateCount; rank++) {
            probabilities[rank] /= total;
            cumulative += probabilities[rank];
            if (cumulative >= topP) { keptCount = rank + 1; break; }
        }
        double draw = random.NextDouble() * probabilities.Take(keptCount).Sum(), runningSum = 0;
        for (int rank = 0; rank < keptCount; rank++) {
            runningSum += probabilities[rank];
            if (runningSum > draw) {
                return ranked[rank];
            }
        }
        return ranked[keptCount - 1];
    }
}
