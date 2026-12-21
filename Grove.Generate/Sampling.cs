namespace Grove.Generate;

public static class Sampling {
    /// <summary>Temperature, then top-k, then top-p on what is left. Temperature 0 is greedy.</summary>
    public static int Sample(float[] logits, Random random, float temperature = 1f, int topK = 0, float topP = 1f) {
        if (temperature <= 0) return Array.IndexOf(logits, logits.Max());
        int vocabularySize = logits.Length;
        var ranked = Enumerable.Range(0, vocabularySize).OrderByDescending(token => logits[token]).ToArray();
        int candidateCount = topK > 0 ? Math.Min(topK, vocabularySize) : vocabularySize;
        double largestLogit = logits[ranked[0]], total = 0;
        var probabilities = new double[candidateCount];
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
            if (runningSum > draw) return ranked[rank];
        }
        return ranked[keptCount - 1];
    }
}
