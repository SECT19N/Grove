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
public sealed class MseLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Mse(prediction, target);
}

/// <summary>Mean absolute error.</summary>
public sealed class MaeLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Mae(prediction, target);
}

/// <summary>Cross-entropy for yes or no targets, from raw scores.</summary>
public sealed class BinaryCrossEntropyLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.BceWithLogits(prediction, target);
}

/// <summary>Negative log-likelihood, from log-probabilities.</summary>
public sealed class NllLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.Nll(prediction, target);
}

/// <summary>Margin loss for targets of -1 or 1.</summary>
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
public sealed class PoissonLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.PoissonNll(prediction, target);
}

/// <summary>log(cosh(error)).</summary>
public sealed class LogCoshLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.LogCosh(prediction, target);
}

/// <summary>KL divergence between two sets of log-probabilities.</summary>
public sealed class KlDivergenceLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.KlDiv(prediction, target);
}

/// <summary>One minus the cosine similarity.</summary>
public sealed class CosineLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.CosineDistance(prediction, target);
}

/// <summary>Squared near zero, linear far away.</summary>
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
public sealed class CrossEntropyLoss : Loss {
    private readonly int ignoreIndex;
    private readonly Tensor? classWeights;

    /// <summary>Creates the loss.</summary>
    /// <param name="ignoreIndex">Target id that does not count.</param>
    /// <param name="classWeights">One weight per class, or null to weigh all the same.</param>
    public CrossEntropyLoss(int ignoreIndex = -100, Tensor? classWeights = null) {
        this.ignoreIndex = ignoreIndex;
        this.classWeights = classWeights;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target)
        => Losses.MaskedCrossEntropy(prediction, target, ignoreIndex, classWeights);
}

/// <summary>Cross-entropy for segmentation: scores are [batch, classes, height, width] and targets hold a class id per pixel.</summary>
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
