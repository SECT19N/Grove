namespace Grove.Metrics;

public static class SpeechMetrics {
    /// <summary>Edit distance.</summary>
    public static int Levenshtein<T>(IReadOnlyList<T> source, IReadOnlyList<T> target) {
        var previousRow = new int[target.Count + 1]; var currentRow = new int[target.Count + 1];
        for (int j = 0; j <= target.Count; j++) previousRow[j] = j;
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

    public static double Wer(string hypothesis, string reference) {
        var hypothesisWords = hypothesis.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var referenceWords = reference.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        return (double) Levenshtein(hypothesisWords, referenceWords) / referenceWords.Length;
    }

    public static double Cer(string hypothesis, string reference)
        => (double) Levenshtein(hypothesis.ToCharArray(), reference.ToCharArray()) / reference.Length;

    /// <summary>Mel-cepstral distortion over aligned frames [frames, coefficients]. Column 0 is left out.</summary>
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
