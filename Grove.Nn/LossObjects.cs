using Grove.Core;

namespace Grove.Nn;

/// <summary>Measures how far predictions are from targets.</summary>
public abstract class Loss {
    /// <summary>Computes the loss.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">Wanted output.</param>
    /// <returns>A one-element tensor with the loss.</returns>
    public abstract Tensor Compute(Tensor prediction, Tensor target);
}

/// <summary>Mean squared error.</summary>
/// <remarks>The usual loss for predicting numbers. Large mistakes count very much, so use <see cref="HuberLoss"/> if the data has outliers. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="HuberLoss" /></example>
public sealed class MseLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Mse(prediction, target);
}

/// <summary>Mean absolute error.</summary>
/// <remarks>Use it for numbers if all mistakes should count by their size only. It predicts the median, not the mean. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
public sealed class MaeLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Mae(prediction, target);
}

/// <summary>Cross-entropy for yes or no targets, from raw scores.</summary>
/// <remarks>Use it for yes or no, and if several labels can be true at once. For exactly one of several classes, use <see cref="CrossEntropyLoss"/>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="BinaryCrossEntropyLoss" /></example>
public sealed class BinaryCrossEntropyLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.BceWithLogits(prediction, target);
}

/// <summary>Negative log-likelihood, from log-probabilities.</summary>
/// <remarks>Use it only if the network already ends with <see cref="LogSoftmax"/>. Otherwise use <see cref="CrossEntropyLoss"/>.</remarks>
public sealed class NllLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Nll(prediction, target);
}

/// <summary>Margin loss for targets of -1 or 1.</summary>
/// <remarks>Use it for yes or no with a clear distance between the answers, as in support vector machines. For chances, use <see cref="BinaryCrossEntropyLoss"/>.</remarks>
public sealed class HingeLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Hinge(prediction, target);
}

/// <summary>Hinge loss, squared.</summary>
public sealed class SquaredHingeLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.SquaredHinge(prediction, target);
}

/// <summary>Loss for counts, from the predicted log rate.</summary>
/// <remarks>Use it for counts, such as visitors per hour. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
public sealed class PoissonLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.PoissonNll(prediction, target);
}

/// <summary>log(cosh(error)).</summary>
/// <remarks>Use it like <see cref="HuberLoss"/>, without having to choose where the curve becomes a line. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
public sealed class LogCoshLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.LogCosh(prediction, target);
}

/// <summary>KL divergence between two sets of log-probabilities.</summary>
/// <remarks>Use it to bring one set of chances closer to another, for example when a small model copies a large one.</remarks>
public sealed class KlDivergenceLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.KlDiv(prediction, target);
}

/// <summary>One minus the cosine similarity.</summary>
/// <remarks>Use it if only the direction of vectors matters, not their length.</remarks>
public sealed class CosineLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.CosineDistance(prediction, target);
}

/// <summary>Squared near zero, linear far away.</summary>
/// <remarks>A good first choice for predicting numbers: like <see cref="MseLoss"/> for small mistakes, but calm about outliers. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="HuberLoss" /></example>
public sealed class HuberLoss : Loss {
    private readonly float delta;

    /// <summary>Creates the loss.</summary>
    /// <param name="delta">Error size where the loss turns linear.</param>
    public HuberLoss(float delta = 1f) {
        this.delta = delta;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Huber(prediction, target, delta);
}

/// <summary>Cross-entropy with label smoothing.</summary>
/// <remarks>Use it instead of <see cref="CrossEntropyLoss"/> if some labels are wrong, or if the model is too sure of itself. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class SmoothedCrossEntropyLoss : Loss {
    private readonly float smoothing;

    /// <summary>Creates the loss.</summary>
    /// <param name="smoothing">Share of probability spread over all classes.</param>
    public SmoothedCrossEntropyLoss(float smoothing = 0.1f) {
        this.smoothing = smoothing;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.SmoothedCrossEntropy(prediction, target, smoothing);
}

/// <summary>Binary cross-entropy that focuses on hard examples.</summary>
/// <remarks>Use it for yes or no if one answer is very rare, for example a defect in one of a thousand parts. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class FocalLoss : Loss {
    private readonly float alpha;
    private readonly float gamma;

    /// <summary>Creates the loss.</summary>
    /// <param name="alpha">Weight of the positive class.</param>
    /// <param name="gamma">How strongly easy examples are turned down.</param>
    public FocalLoss(float alpha = 0.25f, float gamma = 2f) {
        this.alpha = alpha;
        this.gamma = gamma;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.FocalBinary(prediction, target, alpha, gamma);
}

/// <summary>Overlap loss for segmentation.</summary>
/// <remarks>Use it for segmentation of small areas. <see cref="PixelOverlapLoss"/> combines it with cross-entropy, which learns more steadily. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class DiceCoefficientLoss : Loss {
    private readonly float smoothing;

    /// <summary>Creates the loss.</summary>
    /// <param name="smoothing">Keeps the ratio defined for empty masks.</param>
    public DiceCoefficientLoss(float smoothing = 1f) {
        this.smoothing = smoothing;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.DiceLoss(prediction, target, smoothing);
}

/// <summary>Intersection over union loss.</summary>
public sealed class IntersectionOverUnionLoss : Loss {
    private readonly float smoothing;

    /// <summary>Creates the loss.</summary>
    /// <param name="smoothing">Keeps the ratio defined for empty masks.</param>
    public IntersectionOverUnionLoss(float smoothing = 1f) {
        this.smoothing = smoothing;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.IouLoss(prediction, target, smoothing);
}

/// <summary>Cross-entropy for class ids, from raw scores. Padding is skipped.</summary>
/// <remarks>The loss for picking exactly one of several classes. The network must end with raw scores, without softmax. If several answers can be right at once, use <see cref="BinaryCrossEntropyLoss"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="CrossEntropyLoss" /></example>
public sealed class CrossEntropyLoss : Loss {
    private readonly Tensor? classWeights;

    /// <summary>Target id that does not count.</summary>
    public int IgnoreIndex { get; }

    /// <summary>Creates the loss.</summary>
    /// <param name="ignoreIndex">Target id that does not count.</param>
    /// <param name="classWeights">One weight per class, or null to weigh all the same.</param>
    public CrossEntropyLoss(int ignoreIndex = -100, Tensor? classWeights = null) {
        IgnoreIndex = ignoreIndex;
        this.classWeights = classWeights;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target)
        => Losses.MaskedCrossEntropy(prediction, target, IgnoreIndex, classWeights);
}

/// <summary>Cross-entropy for segmentation: scores are [batch, classes, height, width] and targets hold a class id per pixel.</summary>
/// <remarks>Use it for segmentation if all classes cover large areas. For small objects, <see cref="PixelOverlapLoss"/> is better. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class PixelCrossEntropyLoss : Loss {
    private readonly int ignoreIndex;
    private readonly Tensor? classWeights;

    /// <summary>Creates the loss.</summary>
    /// <param name="ignoreIndex">Target id that does not count.</param>
    /// <param name="classWeights">One weight per class, or null to weigh all the same.</param>
    public PixelCrossEntropyLoss(int ignoreIndex = -100, Tensor? classWeights = null) {
        this.ignoreIndex = ignoreIndex;
        this.classWeights = classWeights;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target)
        => Losses.MaskedCrossEntropy(prediction.Permute(0, 2, 3, 1), target, ignoreIndex, classWeights);
}

/// <summary>Cross-entropy together with the overlap of the areas (Dice), for segmentation. It works better than cross-entropy alone when the objects are small.</summary>
/// <remarks>A good first choice for segmentation, also if objects are small. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="PixelOverlapLoss" /></example>
public sealed class PixelOverlapLoss : Loss {
    private readonly float diceShare;
    private readonly int ignoreIndex;
    private readonly Tensor? classWeights;

    /// <summary>Creates the loss. Scores are [batch, classes, height, width] and targets hold a class id per pixel.</summary>
    /// <param name="diceShare">Weight of the overlap, from 0 to 1. The rest belongs to cross-entropy.</param>
    /// <param name="ignoreIndex">Target id that does not count.</param>
    /// <param name="classWeights">One weight per class for cross-entropy, or null to weigh all the same.</param>
    public PixelOverlapLoss(float diceShare = 0.5f, int ignoreIndex = -100, Tensor? classWeights = null) {
        this.diceShare = diceShare;
        this.ignoreIndex = ignoreIndex;
        this.classWeights = classWeights;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target)
        => (1 - diceShare) * Losses.MaskedCrossEntropy(prediction.Permute(0, 2, 3, 1), target, ignoreIndex, classWeights) + diceShare * Losses.PixelDice(prediction, target, ignoreIndex);
}
