namespace Grove.Metrics;

/// <summary>Scores for speech recognition and synthesis.</summary>
/// <remarks>Use <c>Wer</c> to compare speech recognition. 0 is perfect, and it can be above 1. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="SpeechMetrics" /></example>
public static class SpeechMetrics {
    /// <summary>Edit distance.</summary>
    /// <param name="source">Sequence to change.</param>
    /// <param name="target">Sequence to reach.</param>
    /// <returns>Number of edits needed.</returns>
    public static int Levenshtein<T>(IReadOnlyList<T> source, IReadOnlyList<T> target) {
        int[] previousRow = new int[target.Count + 1]; int[] currentRow = new int[target.Count + 1];
        for (int j = 0; j <= target.Count; j++) {
            previousRow[j] = j;
        }
        for (int i = 1; i <= source.Count; i++) {
            currentRow[0] = i;
            for (int j = 1; j <= target.Count; j++) {
                int substitutionCost = EqualityComparer<T>.Default.Equals(source[i - 1], target[j - 1]) ? 0 : 1;
                currentRow[j] = Math.Min(Math.Min(previousRow[j] + 1, currentRow[j - 1] + 1), previousRow[j - 1] + substitutionCost);
            }
            (previousRow, currentRow) = (currentRow, previousRow);
        }
        return previousRow[target.Count];
    }

    /// <summary>Word error rate.</summary>
    /// <param name="hypothesis">Recognized text.</param>
    /// <param name="reference">Correct text.</param>
    /// <returns>Word error rate.</returns>
    public static double Wer(string hypothesis, string reference) {
        string[] hypothesisWords = hypothesis.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        string[] referenceWords = reference.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        return (double) Levenshtein(hypothesisWords, referenceWords) / referenceWords.Length;
    }

    /// <summary>Character error rate.</summary>
    /// <param name="hypothesis">Recognized text.</param>
    /// <param name="reference">Correct text.</param>
    /// <returns>Character error rate.</returns>
    public static double Cer(string hypothesis, string reference)
        => (double) Levenshtein(hypothesis.ToCharArray(), reference.ToCharArray()) / reference.Length;

    /// <summary>Mel-cepstral distortion over aligned frames [frames, coefficients]. Column 0 is left out.</summary>
    /// <param name="reference">Correct coefficients.</param>
    /// <param name="predicted">Generated coefficients.</param>
    /// <returns>Distortion in decibels.</returns>
    public static double Mcd(float[,] reference, float[,] predicted) {
        int frameCount = reference.GetLength(0), coefficientCount = reference.GetLength(1);
        double total = 0;
        for (int frame = 0; frame < frameCount; frame++) {
            double sumOfSquares = 0;
            for (int coefficient = 1; coefficient < coefficientCount; coefficient++) {
                double difference = reference[frame, coefficient] - predicted[frame, coefficient];
                sumOfSquares += difference * difference;
            }
            total += Math.Sqrt(2 * sumOfSquares);
        }
        return 10 / Math.Log(10) * total / frameCount;
    }
}
