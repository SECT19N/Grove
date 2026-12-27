using Grove.Core;

namespace Grove.Nn;

/// <summary>Which overlap measure a box loss uses.</summary>
public enum BoxOverlap {
    /// <summary>Also counts the empty space around both boxes, so boxes that do not touch still get a gradient.</summary>
    Generalized,

    /// <summary>Also counts the distance between the centers.</summary>
    Distance,

    /// <summary>Also counts the distance between the centers and the difference in proportions.</summary>
    Complete
}

/// <summary>Losses for overlap, embeddings, generators and intervals.</summary>
public static class MetricLosses {
    /// <summary>Overlap loss that weighs missed and extra pixels differently.</summary>
    /// <param name="prediction">Predicted probabilities.</param>
    /// <param name="target">1 for the object, 0 elsewhere.</param>
    /// <param name="extraWeight">Cost of pixels that should be empty.</param>
    /// <param name="missedWeight">Cost of pixels that were missed.</param>
    /// <param name="smoothing">Keeps the ratio defined for empty masks.</param>
    /// <returns>The loss.</returns>
    public static Tensor Tversky(Tensor prediction, Tensor target, float extraWeight = 0.3f, float missedWeight = 0.7f, float smoothing = 1f) {
        Tensor hit = (prediction * target).Sum(), extra = (prediction * (1f - target)).Sum(), missed = ((1f - prediction) * target).Sum();
        return 1f - (hit + smoothing) / (hit + extraWeight * extra + missedWeight * missed + smoothing);
    }

    /// <summary>Teaches the model to predict a quantile instead of the mean.</summary>
    /// <param name="prediction">Predicted values.</param>
    /// <param name="target">Real values.</param>
    /// <param name="quantile">Share of real values that should lie below the prediction.</param>
    /// <returns>The loss.</returns>
    public static Tensor Quantile(Tensor prediction, Tensor target, float quantile) {
        Tensor error = target - prediction;
        return (quantile * error).Maximum((quantile - 1f) * error).Mean();
    }

    /// <summary>Critic loss of a Wasserstein GAN. Clip the critic's weights after each step.</summary>
    /// <param name="realScores">Critic output for real samples.</param>
    /// <param name="fakeScores">Critic output for generated samples.</param>
    /// <returns>The loss.</returns>
    public static Tensor WassersteinCritic(Tensor realScores, Tensor fakeScores) => fakeScores.Mean() - realScores.Mean();

    /// <summary>Generator loss of a Wasserstein GAN.</summary>
    /// <param name="fakeScores">Critic output for generated samples.</param>
    /// <returns>The loss.</returns>
    public static Tensor WassersteinGenerator(Tensor fakeScores) => -fakeScores.Mean();

    /// <summary>Classification by angle, with an extra margin for the right class. Used for face recognition.</summary>
    /// <param name="features">Embeddings shaped [batch, features].</param>
    /// <param name="classWeights">One direction per class, [classes, features].</param>
    /// <param name="target">Class ids.</param>
    /// <param name="margin">Extra angle in radians.</param>
    /// <param name="scale">Multiplies the cosines before the softmax.</param>
    /// <returns>The loss.</returns>
    public static Tensor ArcFace(Tensor features, Tensor classWeights, Tensor target, float margin = 0.5f, float scale = 64f) {
        // Staying just inside -1..1 keeps the slope of the sine finite.
        Tensor cosine = UnitLength(features).MatMul(UnitLength(classWeights).T).Clamp(-1 + 1e-6f, 1 - 1e-6f);
        Tensor sine = (1f - cosine.Square()).Sqrt();
        Tensor shifted = cosine * MathF.Cos(margin) - sine * MathF.Sin(margin);
        return Losses.CrossEntropy(scale * Tensor.Where(target.OneHot(classWeights.Size(0)), shifted, cosine), target);
    }

    /// <summary>Pulls together all samples of the same class and pushes the others away.</summary>
    /// <param name="features">Embeddings shaped [batch, features].</param>
    /// <param name="labels">Class ids.</param>
    /// <param name="temperature">Lower values focus on the hardest pairs.</param>
    /// <returns>The mean loss over samples that have a partner.</returns>
    public static Tensor SupervisedContrastive(Tensor features, Tensor labels, float temperature = 0.1f) {
        Tensor unit = UnitLength(features), itself = Tensor.Eye(features.Size(0));
        Tensor similarity = (unit.MatMul(unit.T) / temperature).MaskedFill(itself, -1e9f);
        Tensor partners = labels.Unsqueeze(1).Eq(labels.Unsqueeze(0)) * (1f - itself);
        Tensor partnerCount = partners.Sum(1);
        Tensor perSample = (Activations.LogSoftmax(similarity) * partners).Sum(1) / partnerCount.Clamp(1, float.PositiveInfinity);
        return -perSample.Sum() / partnerCount.Gt(0).Sum().Clamp(1, float.PositiveInfinity);
    }

    /// <summary>Keeps the hidden values of a variational autoencoder close to a normal distribution.</summary>
    /// <param name="mean">Predicted means, [batch, features].</param>
    /// <param name="logVariance">Predicted log-variances, [batch, features].</param>
    /// <returns>The mean divergence per sample.</returns>
    public static Tensor VaeKl(Tensor mean, Tensor logVariance)
        => (-0.5f * (1f + logVariance - mean.Square() - logVariance.Exp())).Sum(-1).Mean();

    /// <summary>One minus the overlap of box pairs.</summary>
    /// <param name="prediction">Predicted boxes as left, top, right, bottom, shaped [count, 4].</param>
    /// <param name="target">Real boxes in the same form.</param>
    /// <param name="overlap">Which measure to use.</param>
    /// <returns>The mean loss.</returns>
    public static Tensor Box(Tensor prediction, Tensor target, BoxOverlap overlap = BoxOverlap.Complete) {
        const float Tiny = 1e-7f;
        Tensor[] p = prediction.Split(1, 1, 1, 1, 1), t = target.Split(1, 1, 1, 1, 1);
        Tensor predictedWidth = p[2] - p[0], predictedHeight = p[3] - p[1], targetWidth = t[2] - t[0], targetHeight = t[3] - t[1];
        Tensor shared = Activations.Relu(p[2].Minimum(t[2]) - p[0].Maximum(t[0])) * Activations.Relu(p[3].Minimum(t[3]) - p[1].Maximum(t[1]));
        Tensor union = predictedWidth * predictedHeight + targetWidth * targetHeight - shared + Tiny;
        Tensor ratio = shared / union;
        Tensor outerWidth = p[2].Maximum(t[2]) - p[0].Minimum(t[0]), outerHeight = p[3].Maximum(t[3]) - p[1].Minimum(t[1]);
        if (overlap is BoxOverlap.Generalized) {
            Tensor outerArea = outerWidth * outerHeight + Tiny;
            return (1f - ratio + (outerArea - union) / outerArea).Mean();
        }
        Tensor centerDistance = ((p[0] + p[2] - t[0] - t[2]).Square() + (p[1] + p[3] - t[1] - t[3]).Square()) / 4f;
        Tensor loss = 1f - ratio + centerDistance / (outerWidth.Square() + outerHeight.Square() + Tiny);
        if (overlap is BoxOverlap.Complete) {
            Tensor angle = Tensor.Atan2(targetWidth, targetHeight) - Tensor.Atan2(predictedWidth, predictedHeight);
            Tensor proportions = 4f / (MathF.PI * MathF.PI) * angle.Square();
            Tensor weight = (proportions / (1f - ratio + proportions + Tiny)).Detach();
            loss = loss + weight * proportions;
        }
        return loss.Mean();
    }

    /// <summary>Cross-entropy against a share per class, as MixUp and CutMix produce.</summary>
    /// <param name="logits">Raw scores, [batch, classes].</param>
    /// <param name="shares">Wanted probabilities, [batch, classes].</param>
    /// <returns>The mean loss.</returns>
    public static Tensor SoftCrossEntropy(Tensor logits, Tensor shares) => -(shares * Activations.LogSoftmax(logits)).Sum(-1).Mean();

    static Tensor UnitLength(Tensor vectors) => vectors / (vectors.Square().Sum(-1, keepDim: true).Sqrt() + 1e-8f);
}

/// <summary>Overlap loss that weighs missed and extra pixels differently.</summary>
/// <remarks>Use it for segmentation if missing something is worse than marking too much, or the other way round. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class TverskyLoss : Loss {
    private readonly float extraWeight;
    private readonly float missedWeight;

    /// <summary>Creates the loss.</summary>
    /// <param name="extraWeight">Cost of pixels that should be empty.</param>
    /// <param name="missedWeight">Cost of pixels that were missed.</param>
    public TverskyLoss(float extraWeight = 0.3f, float missedWeight = 0.7f) {
        this.extraWeight = extraWeight;
        this.missedWeight = missedWeight;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => MetricLosses.Tversky(prediction, target, extraWeight, missedWeight);
}

/// <summary>Teaches the model to predict a quantile.</summary>
/// <remarks>Use it if you need a range or a safe upper limit, such as how much to keep in stock. For series, <c>Forecaster</c> gives the range by itself. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="QuantileLoss" /></example>
public sealed class QuantileLoss : Loss {
    private readonly float quantile;

    /// <summary>Creates the loss.</summary>
    /// <param name="quantile">Share of real values that should lie below the prediction.</param>
    public QuantileLoss(float quantile) => this.quantile = quantile;

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => MetricLosses.Quantile(prediction, target, quantile);
}

/// <summary>Overlap loss for boxes given as left, top, right, bottom.</summary>
public sealed class BoxLoss : Loss {
    private readonly BoxOverlap overlap;

    /// <summary>Creates the loss.</summary>
    /// <param name="overlap">Which measure to use.</param>
    public BoxLoss(BoxOverlap overlap = BoxOverlap.Complete) => this.overlap = overlap;

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => MetricLosses.Box(prediction, target, overlap);
}

/// <summary>Matches each query with the key in the same row.</summary>
/// <remarks>Use it to learn vectors, so that things that belong together lie close, for example for a search. Large batches help. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="ContrastiveLoss" /></example>
public sealed class ContrastiveLoss : Loss {
    private readonly float temperature;

    /// <summary>Creates the loss.</summary>
    /// <param name="temperature">Lower values focus on the hardest pairs.</param>
    public ContrastiveLoss(float temperature = 0.07f) => this.temperature = temperature;

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Losses.InfoNce(prediction, target, temperature);
}

/// <summary>Asks of every image and every text in the batch whether they belong together, as SigLIP does. The predictions are scores shaped [images, texts].
/// The targets are ids: image and text belong together if they have the same id, so a caption may appear several times in a batch.</summary>
/// <remarks>Use it to train a model for images and texts. It works with smaller batches than <see cref="ContrastiveLoss"/>. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
public sealed class PairLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) {
        if (prediction.Shape is not [int images, int texts] || images != texts || target.Shape.Aggregate(1, (product, size) => product * size) != images) {
            throw new ArgumentException($"The loss needs square scores and one id per row, not [{string.Join(", ", prediction.Shape)}] and [{string.Join(", ", target.Shape)}].", nameof(prediction));
        }
        Tensor together = target.Reshape(images, 1).Eq(target.Reshape(1, images));
        return Activations.Softplus(prediction * (1f - 2f * together)).Sum() / images;
    }
}

/// <summary>Pulls together embeddings of the same class. The targets are class ids.</summary>
public sealed class SupervisedContrastiveLoss : Loss {
    private readonly float temperature;

    /// <summary>Creates the loss.</summary>
    /// <param name="temperature">Lower values focus on the hardest pairs.</param>
    public SupervisedContrastiveLoss(float temperature = 0.1f) => this.temperature = temperature;

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => MetricLosses.SupervisedContrastive(prediction, target, temperature);
}

/// <summary>CTC for a batch: log-probabilities [batch, time, classes] and labels [batch, length], padded with negative numbers. Samples with more labels than the time steps can hold are skipped.</summary>
/// <remarks>Use it for speech and handwriting, where the text is known but not when each letter comes. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</remarks>
public sealed class CtcLoss : Loss {
    private readonly int blank;

    /// <summary>Creates the loss.</summary>
    /// <param name="blank">Class that means "no label".</param>
    public CtcLoss(int blank = 0) => this.blank = blank;

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) {
        int batch = prediction.Size(0), length = target.Size(1);
        float[] labels = target.ToArray();
        Tensor[] losses = new Tensor[batch];
        for (int sample = 0; sample < batch; sample++) {
            int[] own = [.. labels.Skip(sample * length).Take(length).Where(label => label >= 0).Select(label => (int) label)];
            int needed = own.Length + own.Zip(own.Skip(1)).Count(pair => pair.First == pair.Second);         // equal neighbours need a gap between them
            losses[sample] = needed > prediction.Size(1) ? Tensor.Full(0) : SequenceLosses.Ctc(prediction.Slice(0, sample, sample + 1).Squeeze(0), own, blank);
        }
        return Tensor.Stack(0, losses).Mean();
    }
}

/// <summary>Cross-entropy against a share per class, as MixUp and CutMix produce. Plain class ids work too, so validation data needs no mixing.</summary>
/// <remarks>Use it if a target is a mix of classes, as with <c>MixUp</c> and <c>CutMix</c>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="SoftCrossEntropyLoss" /></example>
public sealed class SoftCrossEntropyLoss : Loss {
    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target)
        => MetricLosses.SoftCrossEntropy(prediction, target.Rank < prediction.Rank ? target.OneHot(prediction.Size(-1)) : target);
}
