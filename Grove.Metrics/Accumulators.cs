using Grove.Core;

namespace Grove.Metrics;

/// <summary>A score over a whole dataset, fed one batch at a time. Averaging the scores of batches would be wrong for most metrics.</summary>
public abstract class Metric {
    /// <summary>Name in logs.</summary>
    public abstract string Name { get; }

    /// <summary>Forgets everything. Call it before each new pass over the data.</summary>
    public abstract void Reset();

    /// <summary>Adds a batch.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">True values.</param>
    public abstract void Update(Tensor prediction, Tensor target);

    /// <summary>The score of everything added since the last reset.</summary>
    /// <returns>The score.</returns>
    public abstract double Compute();
}

/// <summary>Mean of a value per sample or element.</summary>
public abstract class MeanMetric : Metric {
    private double sum;
    private long count;

    /// <inheritdoc/>
    public override void Reset() => (sum, count) = (0, 0);

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) {
        foreach (float value in Measure(prediction, target).ToArray()) {
            sum += value;
            count++;
        }
    }

    /// <inheritdoc/>
    public override double Compute() => count is 0 ? double.NaN : sum / count;

    /// <summary>The values to average.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">True values.</param>
    /// <returns>One value per sample or element.</returns>
    private protected abstract Tensor Measure(Tensor prediction, Tensor target);
}

/// <summary>Share of correct classes. Scores are [batch, classes], or [batch, classes, ...] with one class per pixel. Targets are class ids or shares per class.</summary>
public sealed class Accuracy : MeanMetric {
    /// <inheritdoc/>
    public override string Name => "accuracy";

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target)
        => prediction.Argmax(1).Eq(target.Rank == prediction.Rank ? target.Argmax(1) : target);
}

/// <summary>Share of correct yes-or-no answers. A raw score above 0 means yes.</summary>
public sealed class BinaryAccuracy : MeanMetric {
    /// <inheritdoc/>
    public override string Name => "accuracy";

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) => prediction.Gt(0).Eq(target);
}

/// <summary>Share of samples whose class is among the best guesses.</summary>
public sealed class TopAccuracy : MeanMetric {
    private readonly int guesses;

    /// <summary>Creates the metric.</summary>
    /// <param name="guesses">Number of guesses.</param>
    public TopAccuracy(int guesses) => this.guesses = guesses;

    /// <inheritdoc/>
    public override string Name => $"top{guesses}";

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target)
        => prediction.TopK(guesses, -1).Indices.Eq(target.Unsqueeze(1)).Sum(-1);
}

/// <summary>Mean absolute error.</summary>
public sealed class MeanAbsoluteError : MeanMetric {
    /// <inheritdoc/>
    public override string Name => "mae";

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) => (prediction - target).Abs();
}

/// <summary>Root mean squared error.</summary>
public sealed class RootMeanSquaredError : MeanMetric {
    /// <inheritdoc/>
    public override string Name => "rmse";

    /// <inheritdoc/>
    public override double Compute() => Math.Sqrt(base.Compute());

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) => (prediction - target).Square();
}

/// <summary>Share of the variance that the predictions explain. 1 is perfect and 0 is as good as always guessing the mean.</summary>
public sealed class ExplainedVariance : Metric {
    private double errors, sum, squares;
    private long count;

    /// <inheritdoc/>
    public override string Name => "r2";

    /// <inheritdoc/>
    public override void Reset() => (errors, sum, squares, count) = (0, 0, 0, 0);

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) {
        float[] guesses = prediction.ToArray(), truths = target.ToArray();
        for (int i = 0; i < truths.Length; i++) {
            errors += Math.Pow(guesses[i] - truths[i], 2);
            sum += truths[i];
            squares += (double) truths[i] * truths[i];
            count++;
        }
    }

    /// <inheritdoc/>
    public override double Compute() => 1 - errors / (squares - sum * sum / count);
}

/// <summary>Counts which classes get mixed up, and derives a score from the counts.</summary>
public sealed class ConfusionMetric : Metric {
    private readonly Func<int[,], double> score;
    private int[,] counts;

    /// <summary>Creates the metric.</summary>
    /// <param name="name">Name in logs.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="score">Turns the counts into a score.</param>
    public ConfusionMetric(string name, int classCount, Func<int[,], double> score) {
        Name = name;
        this.score = score;
        counts = new int[classCount, classCount];
    }

    /// <summary>Mean F1 of all classes. Rare classes count as much as common ones.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>The metric.</returns>
    public static ConfusionMetric MacroF1(int classCount) => new("f1", classCount, ClassificationMetrics.MacroF1);

    /// <summary>Mean overlap of predicted and true areas, for segmentation.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>The metric.</returns>
    public static ConfusionMetric MeanIou(int classCount) => new("iou", classCount, ClassificationMetrics.MeanIou);

    /// <inheritdoc/>
    public override string Name { get; }

    /// <summary>Counts indexed [true class, predicted class].</summary>
    public int[,] Counts => (int[,]) counts.Clone();

    /// <inheritdoc/>
    public override void Reset() => counts = new int[counts.GetLength(0), counts.GetLength(1)];

    /// <summary>Adds a batch. Targets outside the class range, such as -100, are skipped.</summary>
    /// <param name="prediction">Scores, [batch, classes, ...].</param>
    /// <param name="target">Class ids, [batch, ...].</param>
    public override void Update(Tensor prediction, Tensor target) {
        float[] guesses = prediction.Argmax(1).ToArray(), truths = target.ToArray();
        for (int i = 0; i < truths.Length; i++) {
            if (truths[i] >= 0 && truths[i] < counts.GetLength(0)) {
                counts[(int) truths[i], (int) guesses[i]]++;
            }
        }
    }

    /// <inheritdoc/>
    public override double Compute() => score(counts);
}

/// <summary>Area under the ROC curve for yes-or-no answers. It keeps all scores in memory.</summary>
public sealed class AreaUnderCurve : Metric {
    private readonly List<float> scores = [];
    private readonly List<bool> isPositive = [];

    /// <inheritdoc/>
    public override string Name => "auc";

    /// <inheritdoc/>
    public override void Reset() {
        scores.Clear();
        isPositive.Clear();
    }

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) {
        scores.AddRange(prediction.ToArray());
        isPositive.AddRange(target.ToArray().Select(value => value > 0.5f));
    }

    /// <inheritdoc/>
    public override double Compute() {
        double area = 0;
        (double FalsePositiveRate, double TruePositiveRate)[] curve = ClassificationMetrics.RocCurve([.. scores], [.. isPositive]);
        for (int i = 1; i < curve.Length; i++) {
            area += (curve[i].FalsePositiveRate - curve[i - 1].FalsePositiveRate) * (curve[i].TruePositiveRate + curve[i - 1].TruePositiveRate) / 2;
        }
        return area;
    }
}
