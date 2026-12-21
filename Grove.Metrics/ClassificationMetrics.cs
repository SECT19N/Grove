using Grove.Core;

namespace Grove.Metrics;

public static class ClassificationMetrics {
    public static float Accuracy(Tensor logits, Tensor labels) => logits.Argmax(-1).Eq(labels).Mean().Item();

    public static float TopKAccuracy(Tensor logits, Tensor labels, int topCount)
        => logits.TopK(topCount, -1).Indices.Eq(labels.Unsqueeze(1)).Sum(-1).Mean().Item();

    /// <summary>Rows are true classes, columns predicted classes.</summary>
    public static int[,] Confusion(int[] labels, int[] predictions, int classCount) {
        var confusion = new int[classCount, classCount];
        for (int i = 0; i < labels.Length; i++) confusion[labels[i], predictions[i]]++;
        return confusion;
    }

    /// <summary>Precision, recall and F1 of one class.</summary>
    public static (double Precision, double Recall, double F1) Prf(int[,] confusion, int classIndex) {
        int classCount = confusion.GetLength(0), truePositives = confusion[classIndex, classIndex], falsePositives = 0, falseNegatives = 0;
        for (int other = 0; other < classCount; other++)
            if (other != classIndex) { falsePositives += confusion[other, classIndex]; falseNegatives += confusion[classIndex, other]; }
        double precision = truePositives + falsePositives == 0 ? 0 : (double) truePositives / (truePositives + falsePositives);
        double recall = truePositives + falseNegatives == 0 ? 0 : (double) truePositives / (truePositives + falseNegatives);
        double f1 = precision + recall == 0 ? 0 : 2 * precision * recall / (precision + recall);
        return (precision, recall, f1);
    }

    /// <summary>The chance that a random positive scores above a random negative. Simple quadratic-time reference.</summary>
    public static double Auc(float[] scores, bool[] isPositive) {
        double wins = 0;
        long positiveCount = 0, negativeCount = 0;
        for (int i = 0; i < scores.Length; i++) {
            if (!isPositive[i]) { negativeCount++; continue; }
            positiveCount++;
            for (int other = 0; other < scores.Length; other++)
                if (!isPositive[other]) wins += scores[i] > scores[other] ? 1 : scores[i] == scores[other] ? 0.5 : 0;
        }
        return wins / (positiveCount * negativeCount);
    }
}
