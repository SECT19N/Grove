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

/// <summary>A score that sees all outputs of a model with several, and all targets at once.</summary>
/// <remarks>Derive from it if a score needs more than one output. To score a single one, wrap a usual metric in an <see cref="OutputMetric"/>.</remarks>
public abstract class NamedMetric : Metric {
    /// <summary>Adds a batch.</summary>
    /// <param name="predictions">Model outputs by name.</param>
    /// <param name="targets">True values by name.</param>
    public abstract void Update(IReadOnlyDictionary<string, Tensor> predictions, IReadOnlyDictionary<string, Tensor> targets);

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) => throw new NotSupportedException($"The metric '{Name}' needs a model with named outputs.");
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

/// <summary>Share of correct classes. Scores are [batch, classes], or [batch, classes, ...] with one class per pixel. Targets are class ids or shares per class. Padding is skipped.</summary>
/// <remarks>Easy to explain, but misleading if one class is much more frequent. Then use <see cref="ConfusionMetric"/> as well. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="Accuracy" /></example>
public sealed class Accuracy : MeanMetric {
    private readonly int classDimension, ignoreIndex;

    /// <summary>Creates the metric.</summary>
    /// <param name="classDimension">Where the scores of the classes are: 1 for images, and -1 for a class per token, [batch, time, classes].</param>
    /// <param name="ignoreIndex">Target id that does not count, as in the loss.</param>
    public Accuracy(int classDimension = 1, int ignoreIndex = -100) => (this.classDimension, this.ignoreIndex) = (classDimension, ignoreIndex);

    /// <inheritdoc/>
    public override string Name => "accuracy";

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) {
        Tensor chosen = prediction.Argmax(classDimension);
        if (target.Rank == prediction.Rank) {
            return chosen.Eq(target.Argmax(classDimension));
        }
        float[] right = chosen.Eq(target).ToArray(), wanted = target.ToArray();
        float[] counted = [.. right.Where((_, i) => wanted[i] != ignoreIndex)];
        return Tensor.FromArray(counted, counted.Length);
    }
}

/// <summary>Share of correct yes-or-no answers. A raw score above 0 means yes.</summary>
/// <remarks>Use it with <c>BinaryCrossEntropyLoss</c>. If yes is rare, use <see cref="AreaUnderCurve"/>.</remarks>
public sealed class BinaryAccuracy : MeanMetric {
    /// <inheritdoc/>
    public override string Name => "accuracy";

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) => prediction.Gt(0).Eq(target);
}

/// <summary>Share of samples whose class is among the best guesses.</summary>
/// <remarks>Use it for many similar classes, if it is enough that the right one is among the suggestions. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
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
/// <remarks>The easiest score for numbers: how far off the model is on average, in the unit of the target. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
public sealed class MeanAbsoluteError : MeanMetric {
    /// <inheritdoc/>
    public override string Name => "mae";

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) => (prediction - target).Abs();
}

/// <summary>Root mean squared error.</summary>
/// <remarks>Use it if large mistakes are especially bad. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
public sealed class RootMeanSquaredError : MeanMetric {
    /// <inheritdoc/>
    public override string Name => "rmse";

    /// <inheritdoc/>
    public override double Compute() => Math.Sqrt(base.Compute());

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) => (prediction - target).Square();
}

/// <summary>Share of the variance that the predictions explain. 1 is perfect and 0 is as good as always guessing the mean.</summary>
/// <remarks>Use it to compare models for targets of different sizes. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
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

/// <summary>Your own metric from a function, such as new FunctionMetric("bias", (prediction, target) => prediction - target).</summary>
/// <remarks>Use it for a score that Grove does not have, if it is a mean over samples. For anything else, derive from <see cref="Metric"/>. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="FunctionMetric" /></example>
public sealed class FunctionMetric : MeanMetric {
    private readonly Func<Tensor, Tensor, Tensor> function;

    /// <summary>Creates the metric.</summary>
    /// <param name="name">Name in logs.</param>
    /// <param name="function">Gets the predictions and targets of a batch, and returns one value per sample or element. The metric is the mean of all values.</param>
    public FunctionMetric(string name, Func<Tensor, Tensor, Tensor> function) {
        Name = name;
        this.function = function;
    }

    /// <inheritdoc/>
    public override string Name { get; }

    /// <inheritdoc/>
    private protected override Tensor Measure(Tensor prediction, Tensor target) => function(prediction, target);
}

/// <summary>Counts which classes get mixed up, and derives a score from the counts.</summary>
/// <remarks>Use <c>MacroF1</c> if classes are not equally frequent, and <c>MeanIou</c> for segmentation. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="ConfusionMetric" /></example>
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

    /// <summary>How often a predicted class is right, averaged over the classes.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>The metric.</returns>
    public static ConfusionMetric MacroPrecision(int classCount) => new("precision", classCount, counts => MeanShare(counts, ofPredicted: true));

    /// <summary>How much of each true class is found, averaged over the classes. Also called balanced accuracy.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>The metric.</returns>
    public static ConfusionMetric MacroRecall(int classCount) => new("recall", classCount, counts => MeanShare(counts, ofPredicted: false));

    /// <summary>Mean share of right answers per predicted or per true class. Classes without any true sample are skipped, and a class that is never predicted has precision 0.</summary>
    static double MeanShare(int[,] counts, bool ofPredicted) {
        double sum = 0;
        int classes = 0;
        for (int index = 0; index < counts.GetLength(0); index++) {
            long truths = 0, guesses = 0;
            for (int other = 0; other < counts.GetLength(0); other++) {
                truths += counts[index, other];
                guesses += counts[other, index];
            }
            if (truths > 0) {
                long all = ofPredicted ? guesses : truths;
                sum += all > 0 ? (double) counts[index, index] / all : 0;
                classes++;
            }
        }
        return classes > 0 ? sum / classes : double.NaN;
    }

    /// <summary>Mean overlap of predicted and true areas, for segmentation.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>The metric.</returns>
    public static ConfusionMetric MeanIou(int classCount) => new("iou", classCount, ClassificationMetrics.MeanIou);

    /// <summary>Overlap of predicted and true areas for one class, for segmentation.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="index">The class to look at.</param>
    /// <param name="name">Name in logs, or null for "iou" and the number of the class.</param>
    /// <returns>The metric.</returns>
    public static ConfusionMetric Iou(int classCount, int index, string? name = null) => new(name ?? $"iou {index}", classCount, counts => Overlap(counts, index, twice: false));

    /// <summary>Twice the shared area divided by the sum of both areas, for one class. It is always a bit higher than <see cref="Iou"/>.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="index">The class to look at.</param>
    /// <param name="name">Name in logs, or null for "dice" and the number of the class.</param>
    /// <returns>The metric.</returns>
    public static ConfusionMetric Dice(int classCount, int index, string? name = null) => new(name ?? $"dice {index}", classCount, counts => Overlap(counts, index, twice: true));

    static double Overlap(int[,] counts, int index, bool twice) {
        double shared = counts[index, index], areas = 0;
        for (int other = 0; other < counts.GetLength(0); other++) {
            areas += counts[index, other] + (double) counts[other, index];
        }
        return areas is 0 ? double.NaN : twice ? 2 * shared / areas : shared / (areas - shared);
    }

    /// <inheritdoc/>
    public override string Name { get; }

    /// <summary>Counts indexed [true class, predicted class].</summary>
    public int[,] Counts => (int[,]) counts.Clone();

    /// <inheritdoc/>
    public override void Reset() => counts = new int[counts.GetLength(0), counts.GetLength(1)];

    /// <summary>Adds a batch. Targets outside the class range, such as -100, are skipped.</summary>
    /// <param name="prediction">Scores, [batch, classes, ...].</param>
    /// <param name="target">Class ids, [batch, ...], or a share for each class as MixUp makes them. Then the largest share counts.</param>
    public override void Update(Tensor prediction, Tensor target) {
        float[] guesses = prediction.Argmax(1).ToArray(), truths = (target.Rank == prediction.Rank ? target.Argmax(1) : target).ToArray();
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
/// <remarks>Use it for yes or no if the limit between them is decided later, as in medicine or fraud.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="AreaUnderCurve" /></example>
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
