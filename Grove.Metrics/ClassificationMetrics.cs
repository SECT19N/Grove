using Grove.Core;

namespace Grove.Metrics;

/// <summary>Scores for classifiers.</summary>
public static class ClassificationMetrics {
    /// <summary>Share of samples whose top class is correct.</summary>
    /// <param name="logits">Raw scores, before softmax or sigmoid.</param>
    /// <param name="labels">True class ids.</param>
    /// <returns>Fraction of correct predictions.</returns>
    public static float Accuracy(Tensor logits, Tensor labels) => logits.Argmax(-1).Eq(labels).Mean().Item();

    /// <summary>Share of samples with the true class among the top guesses.</summary>
    /// <param name="logits">Raw scores, before softmax or sigmoid.</param>
    /// <param name="labels">True class ids.</param>
    /// <param name="topCount">Number of guesses allowed.</param>
    /// <returns>Fraction of targets found among the k best scores.</returns>
    public static float TopKAccuracy(Tensor logits, Tensor labels, int topCount)
        => logits.TopK(topCount, -1).Indices.Eq(labels.Unsqueeze(1)).Sum(-1).Mean().Item();

    /// <summary>Rows are true classes, columns predicted classes.</summary>
    /// <param name="labels">True class of each sample.</param>
    /// <param name="predictions">Predicted class of each sample.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>Counts indexed [true class, predicted class].</returns>
    public static int[,] Confusion(int[] labels, int[] predictions, int classCount) {
        int[,] confusion = new int[classCount, classCount];
        for (int i = 0; i < labels.Length; i++) {
            confusion[labels[i], predictions[i]]++;
        }
        return confusion;
    }

    /// <summary>Precision, recall and F1 of one class.</summary>
    /// <param name="confusion">Confusion matrix.</param>
    /// <param name="classIndex">Class to score.</param>
    /// <returns>Precision, recall and F1 score of the class.</returns>
    public static (double Precision, double Recall, double F1) Prf(int[,] confusion, int classIndex) {
        int classCount = confusion.GetLength(0), truePositives = confusion[classIndex, classIndex], falsePositives = 0, falseNegatives = 0;
        for (int other = 0; other < classCount; other++) {
            if (other != classIndex) { falsePositives += confusion[other, classIndex]; falseNegatives += confusion[classIndex, other]; }
        }
        double precision = truePositives + falsePositives is 0 ? 0 : (double) truePositives / (truePositives + falsePositives);
        double recall = truePositives + falseNegatives is 0 ? 0 : (double) truePositives / (truePositives + falseNegatives);
        double f1 = precision + recall is 0 ? 0 : 2 * precision * recall / (precision + recall);
        return (precision, recall, f1);
    }

    /// <summary>The chance that a random positive scores above a random negative. Simple quadratic-time reference.</summary>
    /// <param name="scores">Score of each sample.</param>
    /// <param name="isPositive">Whether each sample is a positive.</param>
    /// <returns>Area under the ROC curve.</returns>
    public static double Auc(float[] scores, bool[] isPositive) {
        double wins = 0;
        long positiveCount = 0, negativeCount = 0;
        for (int i = 0; i < scores.Length; i++) {
            if (!isPositive[i]) { negativeCount++; continue; }
            positiveCount++;
            for (int other = 0; other < scores.Length; other++) {
                if (!isPositive[other]) {
                    wins += scores[i] > scores[other] ? 1 : scores[i] == scores[other] ? 0.5 : 0;
                }
            }
        }
        return wins / (positiveCount * negativeCount);
    }

    /// <summary>Mean F1 of all classes. Rare classes count as much as common ones.</summary>
    /// <param name="confusion">Confusion matrix.</param>
    /// <returns>Score from 0 to 1.</returns>
    public static double MacroF1(int[,] confusion) => Enumerable.Range(0, confusion.GetLength(0)).Average(index => Prf(confusion, index).F1);

    /// <summary>F1 over all samples together. With one label per sample it equals the accuracy.</summary>
    /// <param name="confusion">Confusion matrix.</param>
    /// <returns>Score from 0 to 1.</returns>
    public static double MicroF1(int[,] confusion)
        => Enumerable.Range(0, confusion.GetLength(0)).Sum(index => (double) confusion[index, index]) / confusion.Cast<int>().Sum(count => (double) count);

    /// <summary>Matthews correlation coefficient. It stays honest when classes differ a lot in size.</summary>
    /// <param name="confusion">Confusion matrix.</param>
    /// <returns>1 for perfect, 0 for random and below 0 for worse than random predictions.</returns>
    public static double Mcc(int[,] confusion) {
        int classCount = confusion.GetLength(0);
        double total = 0, correct = 0, products = 0, trueSquares = 0, predictedSquares = 0;
        for (int index = 0; index < classCount; index++) {
            double trueCount = 0, predictedCount = 0;
            for (int other = 0; other < classCount; other++) {
                trueCount += confusion[index, other];
                predictedCount += confusion[other, index];
            }
            total += trueCount;
            correct += confusion[index, index];
            products += trueCount * predictedCount;
            trueSquares += trueCount * trueCount;
            predictedSquares += predictedCount * predictedCount;
        }
        double scale = Math.Sqrt((total * total - predictedSquares) * (total * total - trueSquares));
        return scale is 0 ? 0 : (correct * total - products) / scale;
    }

    /// <summary>Mean overlap of predicted and true areas, for segmentation. Classes that never appear are skipped.</summary>
    /// <param name="confusion">Confusion matrix over pixels.</param>
    /// <returns>Overlap from 0 to 1.</returns>
    public static double MeanIou(int[,] confusion) {
        List<double> overlaps = [];
        for (int index = 0; index < confusion.GetLength(0); index++) {
            double union = -confusion[index, index];
            for (int other = 0; other < confusion.GetLength(0); other++) {
                union += confusion[index, other] + (double) confusion[other, index];
            }
            if (union > 0) {
                overlaps.Add(confusion[index, index] / union);
            }
        }
        return overlaps.Count is 0 ? 0 : overlaps.Average();
    }

    /// <summary>Points of the ROC curve, from the strictest to the loosest limit.</summary>
    /// <param name="scores">Score of each sample.</param>
    /// <param name="isPositive">Whether each sample is a positive.</param>
    /// <returns>False and true positive rates, starting at (0, 0).</returns>
    public static (double FalsePositiveRate, double TruePositiveRate)[] RocCurve(float[] scores, bool[] isPositive) {
        double positives = isPositive.Count(value => value), negatives = isPositive.Length - positives;
        return [(0, 0), .. CountsByLimit(scores, isPositive).Select(point => (point.FalsePositives / negatives, point.TruePositives / positives))];
    }

    /// <summary>Points of the precision and recall curve, from the strictest to the loosest limit.</summary>
    /// <param name="scores">Score of each sample.</param>
    /// <param name="isPositive">Whether each sample is a positive.</param>
    /// <returns>Precision and recall when everything at or above the limit counts as positive.</returns>
    public static (double Precision, double Recall, float Limit)[] PrecisionRecallCurve(float[] scores, bool[] isPositive) {
        double positives = isPositive.Count(value => value);
        return [.. CountsByLimit(scores, isPositive).Select(point => (point.TruePositives / (double) (point.TruePositives + point.FalsePositives), point.TruePositives / positives, point.Limit))];
    }

    /// <summary>Mean negative log probability of the true class.</summary>
    /// <param name="probabilities">Probabilities, [samples, classes].</param>
    /// <param name="labels">True class ids.</param>
    /// <returns>The loss. Lower is better.</returns>
    public static double LogLoss(Tensor probabilities, Tensor labels)
        => -(probabilities.Clamp(1e-12f, 1).Log() * labels.OneHot(probabilities.Size(-1))).Sum(-1).Mean().Item();

    /// <summary>Counts correct and wrong positives for every distinct limit. Equal scores move together.</summary>
    static List<(int TruePositives, int FalsePositives, float Limit)> CountsByLimit(float[] scores, bool[] isPositive) {
        int[] order = [.. Enumerable.Range(0, scores.Length).OrderByDescending(index => scores[index])];
        List<(int, int, float)> points = [];
        int truePositives = 0, falsePositives = 0;
        for (int i = 0; i < order.Length; i++) {
            if (isPositive[order[i]]) {
                truePositives++;
            } else {
                falsePositives++;
            }
            if (i == order.Length - 1 || scores[order[i + 1]] != scores[order[i]]) {
                points.Add((truePositives, falsePositives, scores[order[i]]));
            }
        }
        return points;
    }
}
