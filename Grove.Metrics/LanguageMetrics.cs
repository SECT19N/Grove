using Grove.Core;
using Grove.Nn;

namespace Grove.Metrics;

/// <summary>Scores for generated text.</summary>
/// <remarks>Use ROUGE for summaries and BLEU for translations. Both only count shared words, so also read some texts yourself. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="LanguageMetrics" /></example>
public static class LanguageMetrics {
    /// <summary>logits [tokens, vocabularySize].</summary>
    /// <param name="logits">Raw scores, before softmax or sigmoid.</param>
    /// <param name="targets">True token ids.</param>
    /// <returns>The perplexity. Lower is better.</returns>
    public static float Perplexity(Tensor logits, Tensor targets) => MathF.Exp(Losses.CrossEntropy(logits, targets).Item());

    /// <summary>Counts each run of consecutive words.</summary>
    /// <param name="words">Text split into words.</param>
    /// <param name="size">Words per run.</param>
    /// <returns>How often each n-gram occurs.</returns>
    public static Dictionary<string, int> NGrams(string[] words, int size) {
        Dictionary<string, int> counts = [];
        for (int start = 0; start + size <= words.Length; start++) {
            string gram = string.Join(" ", words, start, size);
            counts[gram] = counts.GetValueOrDefault(gram) + 1;
        }
        return counts;
    }

    /// <summary>Against one reference.</summary>
    /// <param name="candidate">Words of the generated text.</param>
    /// <param name="reference">Words of the correct text.</param>
    /// <param name="maxSize">Longest run of words compared.</param>
    /// <returns>Score from 0 to 1.</returns>
    public static double Bleu(string[] candidate, string[] reference, int maxSize = 4) {
        double logSum = 0;
        for (int size = 1; size <= maxSize; size++) {
            Dictionary<string, int> candidateCounts = NGrams(candidate, size); Dictionary<string, int> referenceCounts = NGrams(reference, size);
            int matches = candidateCounts.Sum(pair => Math.Min(pair.Value, referenceCounts.GetValueOrDefault(pair.Key)));
            if (matches is 0) {
                return 0;
            }
            logSum += Math.Log((double) matches / candidateCounts.Values.Sum()) / maxSize;
        }
        double brevityPenalty = candidate.Length > reference.Length ? 1 : Math.Exp(1 - (double) reference.Length / candidate.Length);
        return brevityPenalty * Math.Exp(logSum);
    }

    /// <summary>n-gram recall.</summary>
    /// <param name="candidate">Words of the generated text.</param>
    /// <param name="reference">Words of the correct text.</param>
    /// <param name="size">Words per run.</param>
    /// <returns>Score from 0 to 1.</returns>
    public static double RougeN(string[] candidate, string[] reference, int size) {
        Dictionary<string, int> candidateCounts = NGrams(candidate, size); Dictionary<string, int> referenceCounts = NGrams(reference, size);
        int matches = referenceCounts.Sum(pair => Math.Min(pair.Value, candidateCounts.GetValueOrDefault(pair.Key)));
        return (double) matches / Math.Max(referenceCounts.Values.Sum(), 1);
    }

    /// <summary>Longest common subsequence.</summary>
    /// <param name="first">First word list.</param>
    /// <param name="second">Second word list.</param>
    /// <returns>Length of the longest common subsequence.</returns>
    public static int Lcs(string[] first, string[] second) {
        int[,] lengths = new int[first.Length + 1, second.Length + 1];
        for (int i = 1; i <= first.Length; i++) {
            for (int j = 1; j <= second.Length; j++) {
                lengths[i, j] = first[i - 1] == second[j - 1] ? lengths[i - 1, j - 1] + 1 : Math.Max(lengths[i - 1, j], lengths[i, j - 1]);
            }
        }
        return lengths[first.Length, second.Length];
    }

    /// <summary>ROUGE score from the longest common subsequence.</summary>
    /// <param name="candidate">Words of the generated text.</param>
    /// <param name="reference">Words of the correct text.</param>
    /// <returns>Score from 0 to 1.</returns>
    public static double RougeL(string[] candidate, string[] reference) {
        double commonLength = Lcs(candidate, reference);
        if (commonLength is 0) {
            return 0;
        }
        double recall = commonLength / reference.Length, precision = commonLength / candidate.Length;
        return 2 * precision * recall / (precision + recall);
    }
}
