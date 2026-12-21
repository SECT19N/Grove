using Grove.Core;
using Grove.Nn;

namespace Grove.Metrics;

public static class LanguageMetrics {
    /// <summary>logits [tokens, vocabularySize].</summary>
    public static float Perplexity(Tensor logits, Tensor targets) => MathF.Exp(Losses.CrossEntropy(logits, targets).Item());

    public static Dictionary<string, int> NGrams(string[] words, int size) {
        var counts = new Dictionary<string, int>();
        for (int start = 0; start + size <= words.Length; start++) {
            var gram = string.Join(" ", words, start, size);
            counts[gram] = counts.GetValueOrDefault(gram) + 1;
        }
        return counts;
    }

    /// <summary>Against one reference.</summary>
    public static double Bleu(string[] candidate, string[] reference, int maxSize = 4) {
        double logSum = 0;
        for (int size = 1; size <= maxSize; size++) {
            var candidateCounts = NGrams(candidate, size); var referenceCounts = NGrams(reference, size);
            int matches = candidateCounts.Sum(pair => Math.Min(pair.Value, referenceCounts.GetValueOrDefault(pair.Key)));
            if (matches == 0) return 0;
            logSum += Math.Log((double) matches / candidateCounts.Values.Sum()) / maxSize;
        }
        double brevityPenalty = candidate.Length > reference.Length ? 1 : Math.Exp(1 - (double) reference.Length / candidate.Length);
        return brevityPenalty * Math.Exp(logSum);
    }

    /// <summary>n-gram recall.</summary>
    public static double RougeN(string[] candidate, string[] reference, int size) {
        var candidateCounts = NGrams(candidate, size); var referenceCounts = NGrams(reference, size);
        int matches = referenceCounts.Sum(pair => Math.Min(pair.Value, candidateCounts.GetValueOrDefault(pair.Key)));
        return (double) matches / Math.Max(referenceCounts.Values.Sum(), 1);
    }

    /// <summary>Longest common subsequence.</summary>
    public static int Lcs(string[] first, string[] second) {
        var lengths = new int[first.Length + 1, second.Length + 1];
        for (int i = 1; i <= first.Length; i++)
            for (int j = 1; j <= second.Length; j++)
                lengths[i, j] = first[i - 1] == second[j - 1] ? lengths[i - 1, j - 1] + 1 : Math.Max(lengths[i - 1, j], lengths[i, j - 1]);
        return lengths[first.Length, second.Length];
    }

    public static double RougeL(string[] candidate, string[] reference) {
        double commonLength = Lcs(candidate, reference);
        if (commonLength == 0) return 0;
        double recall = commonLength / reference.Length, precision = commonLength / candidate.Length;
        return 2 * precision * recall / (precision + recall);
    }
}
