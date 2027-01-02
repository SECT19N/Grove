using Grove.Core;

namespace Grove.Nn;

/// <summary>Every loss is a mean over the batch unless noted.</summary>
public static class Losses {
    /// <summary>Mean squared error.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">The true values.</param>
    /// <returns>The loss.</returns>
    public static Tensor Mse(Tensor prediction, Tensor target) => (prediction - target).Square().Mean();

    /// <summary>Mean absolute error.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">The true values.</param>
    /// <returns>The loss.</returns>
    public static Tensor Mae(Tensor prediction, Tensor target) => (prediction - target).Abs().Mean();

    /// <summary>Squared loss for small errors, absolute loss for large ones.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">The true values.</param>
    /// <param name="delta">Error size where it switches.</param>
    /// <returns>The loss.</returns>
    public static Tensor Huber(Tensor prediction, Tensor target, float delta = 1f) {
        Tensor error = (prediction - target).Abs();
        return Tensor.Where(error.Le(delta), 0.5f * error.Square(), delta * (error - 0.5f * delta)).Mean();
    }

    /// <summary>Negative log-likelihood.</summary>
    /// <param name="logProbabilities">Log-probability of each class.</param>
    /// <param name="target">True class ids.</param>
    /// <returns>The loss.</returns>
    public static Tensor Nll(Tensor logProbabilities, Tensor target)
        => -logProbabilities.Gather(1, target.Unsqueeze(1)).Mean();

    /// <summary>Cross-entropy on raw logits.</summary>
    /// <param name="logits">Raw scores, before softmax or sigmoid.</param>
    /// <param name="target">True class ids.</param>
    /// <returns>The loss.</returns>
    public static Tensor CrossEntropy(Tensor logits, Tensor target) {
        bool isOneStep = Tensor.CanCombine && logits.Rank is 2 && target.Rank is 1 && target.Size(0) == logits.Size(0) && !logits.Shape.Contains(0);
        return isOneStep ? Tensor.CrossEntropyOfRows(logits, target, null) : Nll(Activations.LogSoftmax(logits, -1), target);
    }

    /// <summary>The logits form, which is the stable one.</summary>
    /// <param name="logits">Raw scores, before softmax or sigmoid.</param>
    /// <param name="target">0 or 1 for each element.</param>
    /// <returns>The loss.</returns>
    public static Tensor BceWithLogits(Tensor logits, Tensor target)
        => (logits.Softplus() - logits * target).Mean();

    /// <summary>Binary loss that down-weights easy examples.</summary>
    /// <param name="logits">Raw scores, before softmax or sigmoid.</param>
    /// <param name="target">0 or 1 for each element.</param>
    /// <param name="alpha">Weight of the positive class.</param>
    /// <param name="gamma">How strongly easy examples are down-weighted.</param>
    /// <returns>The loss.</returns>
    public static Tensor FocalBinary(Tensor logits, Tensor target, float alpha = 0.25f, float gamma = 2f) {
        Tensor probability = logits.Sigmoid();
        Tensor probabilityOfTruth = target * probability + (1f - target) * (1f - probability);
        Tensor classWeight = target * alpha + (1f - target) * (1 - alpha);
        Tensor negativeLogLikelihood = logits.Softplus() - logits * target;
        return (classWeight * (1f - probabilityOfTruth).Pow(gamma) * negativeLogLikelihood).Mean();
    }

    /// <summary>Binary loss for wanted values between 0 and 1. Elements that are already close to their goal count little.</summary>
    /// <param name="logits">Raw scores, before sigmoid.</param>
    /// <param name="target">Wanted probability of each element.</param>
    /// <returns>One loss per element.</returns>
    public static Tensor QualityFocal(Tensor logits, Tensor target) => (target - logits.Sigmoid()).Square() * (logits.Softplus() - logits * target);

    /// <summary>Cross-entropy with label smoothing.</summary>
    /// <param name="logits">Raw scores, before softmax or sigmoid.</param>
    /// <param name="target">True class ids.</param>
    /// <param name="smoothing">Share of probability spread over all classes.</param>
    /// <returns>The loss.</returns>
    public static Tensor SmoothedCrossEntropy(Tensor logits, Tensor target, float smoothing = 0.1f) {
        int classCount = logits.Size(-1);
        Tensor logProbabilities = Activations.LogSoftmax(logits, -1);
        Tensor oneHot = target.Unsqueeze(1).Eq(Tensor.Arange(classCount));
        Tensor smoothedTarget = (1 - smoothing) * oneHot + smoothing / classCount;
        return -(smoothedTarget * logProbabilities).Sum(-1).Mean();
    }

    /// <summary>Takes log-probabilities over the last dim.</summary>
    /// <param name="logP">Log-probabilities of the true distribution.</param>
    /// <param name="logQ">Log-probabilities of the approximation.</param>
    /// <returns>The loss.</returns>
    public static Tensor KlDiv(Tensor logP, Tensor logQ) => (logP.Exp() * (logP - logQ)).Sum(-1).Mean();

    /// <summary>log(exp(first) + exp(second)) without overflow.</summary>
    /// <param name="first">First log value.</param>
    /// <param name="second">Second log value.</param>
    /// <returns>log(exp(first) + exp(second)).</returns>
    public static float LogAdd(float first, float second) {
        if (float.IsNegativeInfinity(first)) {
            return second;
        }
        if (float.IsNegativeInfinity(second)) {
            return first;
        }
        float max = MathF.Max(first, second);
        return max + MathF.Log(MathF.Exp(first - max) + MathF.Exp(second - max));
    }

    /// <summary>Connectionist temporal classification loss.</summary>
    /// <param name="logProbabilities">Log-probability of each symbol at each time step.</param>
    /// <param name="labels">Target symbol ids.</param>
    /// <param name="blank">Id of the blank symbol.</param>
    /// <returns>The loss.</returns>
    public static float CtcLoss(float[,] logProbabilities, int[] labels, int blank = 0) {
        int timeSteps = logProbabilities.GetLength(0), stateCount = 2 * labels.Length + 1;
        int[] labelsWithBlanks = new int[stateCount];
        for (int state = 0; state < stateCount; state++) {
            labelsWithBlanks[state] = state % 2 is 0 ? blank : labels[state / 2];
        }
        float[] forward = new float[stateCount];
        Array.Fill(forward, float.NegativeInfinity);
        forward[0] = logProbabilities[0, blank];
        if (stateCount > 1) {
            forward[1] = logProbabilities[0, labelsWithBlanks[1]];
        }
        for (int time = 1; time < timeSteps; time++) {
            float[] next = new float[stateCount];
            for (int state = 0; state < stateCount; state++) {
                float total = forward[state];
                if (state >= 1) {
                    total = LogAdd(total, forward[state - 1]);
                }
                bool canSkipBlank = state >= 2 && labelsWithBlanks[state] != blank && labelsWithBlanks[state] != labelsWithBlanks[state - 2];
                if (canSkipBlank) {
                    total = LogAdd(total, forward[state - 2]);
                }
                next[state] = total + logProbabilities[time, labelsWithBlanks[state]];
            }
            forward = next;
        }
        return -(stateCount > 1 ? LogAdd(forward[stateCount - 1], forward[stateCount - 2]) : forward[stateCount - 1]);
    }

    /// <summary>RNN-T. blankLogProbabilities [time, labelCount + 1]; emitLogProbabilities [time, labelCount], where [time, emitted] is the log-probability of label number emitted + 1 at that point.</summary>
    /// <param name="blankLogProbabilities">Log-probability of emitting nothing at each point.</param>
    /// <param name="emitLogProbabilities">Log-probability of emitting the next label at each point.</param>
    /// <returns>The loss.</returns>
    public static float RnntLoss(float[,] blankLogProbabilities, float[,] emitLogProbabilities) {
        int timeSteps = blankLogProbabilities.GetLength(0), labelCount = emitLogProbabilities.GetLength(1);
        float[,] forward = new float[timeSteps, labelCount + 1];
        for (int time = 0; time < timeSteps; time++) {
            for (int emitted = 0; emitted <= labelCount; emitted++) {
                if (time is 0 && emitted is 0) { forward[0, 0] = 0; continue; }
                float fromBlank = time > 0 ? forward[time - 1, emitted] + blankLogProbabilities[time - 1, emitted] : float.NegativeInfinity;
                float fromLabel = emitted > 0 ? forward[time, emitted - 1] + emitLogProbabilities[time, emitted - 1] : float.NegativeInfinity;
                forward[time, emitted] = LogAdd(fromBlank, fromLabel);
            }
        }
        return -(forward[timeSteps - 1, labelCount] + blankLogProbabilities[timeSteps - 1, labelCount]);
    }

    /// <summary>queries and keys are [batch, features]. Matching pairs sit on the diagonal.</summary>
    /// <param name="queries">One embedding per sample.</param>
    /// <param name="keys">The matching embeddings.</param>
    /// <param name="temperature">Lower values sharpen the comparison.</param>
    /// <param name="ignored">1 for every query and key that are no pair, but would also fit, so that they do not count as wrong. [batch, batch], or null if there are none.</param>
    /// <returns>The loss.</returns>
    public static Tensor InfoNce(Tensor queries, Tensor keys, float temperature = 0.07f, Tensor? ignored = null) {
        queries = queries / MathOps.Norm(queries, 2, -1, keepDim: true);
        keys = keys / MathOps.Norm(keys, 2, -1, keepDim: true);
        Tensor scores = queries.MatMul(keys.T) / temperature;
        return CrossEntropy(ignored is null ? scores : scores.MaskedFill(ignored, -1e9f), Tensor.Arange(queries.Size(0)));
    }

    /// <summary>Pulls the positive closer to the anchor than the negative.</summary>
    /// <param name="anchor">Reference embeddings.</param>
    /// <param name="positive">Embeddings that should be close.</param>
    /// <param name="negative">Embeddings that should be far.</param>
    /// <param name="margin">Required gap between the two distances.</param>
    /// <returns>The loss.</returns>
    public static Tensor Triplet(Tensor anchor, Tensor positive, Tensor negative, float margin = 1f) {
        Tensor positiveDistance = MathOps.Norm(anchor - positive, 2, -1);
        Tensor negativeDistance = MathOps.Norm(anchor - negative, 2, -1);
        return (positiveDistance - negativeDistance + margin).Clamp(0, float.PositiveInfinity).Mean();
    }

    /// <summary>Soft Dice on predicted probabilities and ground truth.</summary>
    /// <param name="prediction">Predicted probabilities.</param>
    /// <param name="target">Ground-truth mask.</param>
    /// <param name="smoothing">Avoids dividing by zero.</param>
    /// <returns>The loss.</returns>
    public static Tensor DiceLoss(Tensor prediction, Tensor target, float smoothing = 1f)
        => 1f - (2f * (prediction * target).Sum() + smoothing) / (prediction.Sum() + target.Sum() + smoothing);

    /// <summary>Soft Dice for several classes, from raw scores. Small classes count as much as large ones.</summary>
    /// <param name="scores">Scores shaped [batch, classes, height, width].</param>
    /// <param name="target">Class of each pixel, [batch, height, width].</param>
    /// <param name="ignoreIndex">Pixels of this class do not count.</param>
    /// <param name="smoothing">Avoids dividing by zero.</param>
    /// <returns>The loss, from 0 for perfect to 1.</returns>
    public static Tensor PixelDice(Tensor scores, Tensor target, int ignoreIndex = -100, float smoothing = 1f) {
        int classCount = scores.Size(1);
        Tensor flat = target.Reshape(-1), keep = 1f - flat.Eq((float) ignoreIndex);
        Tensor truth = (flat * keep).OneHot(classCount) * keep.Unsqueeze(1);
        Tensor chances = Activations.Softmax(scores.Permute(0, 2, 3, 1).Reshape(-1, classCount), 1) * keep.Unsqueeze(1);
        return 1f - ((2f * (chances * truth).Sum(0) + smoothing) / (chances.Sum(0) + truth.Sum(0) + smoothing)).Mean();
    }

    /// <summary>Soft intersection-over-union loss.</summary>
    /// <param name="prediction">Predicted probabilities.</param>
    /// <param name="target">Ground-truth mask.</param>
    /// <param name="smoothing">Avoids dividing by zero.</param>
    /// <returns>The loss.</returns>
    public static Tensor IouLoss(Tensor prediction, Tensor target, float smoothing = 1f) {
        Tensor intersection = (prediction * target).Sum();
        return 1f - (intersection + smoothing) / (prediction.Sum() + target.Sum() - intersection + smoothing);
    }

    /// <summary>GAN discriminator loss. Takes discriminator logits.</summary>
    /// <param name="realLogits">Discriminator scores for real data.</param>
    /// <param name="fakeLogits">Discriminator scores for generated data.</param>
    /// <returns>The discriminator loss.</returns>
    public static Tensor DLoss(Tensor realLogits, Tensor fakeLogits)
        => BceWithLogits(realLogits, Tensor.Ones(realLogits.Shape)) + BceWithLogits(fakeLogits, Tensor.Zeros(fakeLogits.Shape));

    /// <summary>Non-saturating GAN generator loss.</summary>
    /// <param name="fakeLogits">Discriminator scores for generated data.</param>
    /// <returns>The generator loss.</returns>
    public static Tensor GLoss(Tensor fakeLogits) => BceWithLogits(fakeLogits, Tensor.Ones(fakeLogits.Shape));

    /// <summary>Error in predicting the noise that was added.</summary>
    /// <param name="cleanImages">Images without noise.</param>
    /// <param name="alphaBar">Share of the signal kept.</param>
    /// <param name="timesteps">Noise step of each sample.</param>
    /// <param name="model">Predicts the noise from noisy images and timesteps.</param>
    /// <returns>The loss.</returns>
    public static Tensor DiffusionLoss(Tensor cleanImages, Tensor alphaBar, Tensor timesteps, Func<Tensor, Tensor, Tensor> model) {
        Tensor noise = Tensor.Randn(cleanImages.Shape);
        Tensor noisyImages = alphaBar.Sqrt() * cleanImages + (1f - alphaBar).Sqrt() * noise;
        return Mse(model(noisyImages, timesteps), noise);
    }

    /// <summary>Compares two images through the features of a network.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">Image to match.</param>
    /// <param name="featureLayers">Feature extractors.</param>
    /// <param name="layerWeights">Weight of each layer.</param>
    /// <returns>The loss.</returns>
    public static Tensor Perceptual(Tensor prediction, Tensor target, Func<Tensor, Tensor>[] featureLayers, float[] layerWeights) {
        Tensor loss = Tensor.Zeros(1);
        for (int layer = 0; layer < featureLayers.Length; layer++) {
            loss = loss + layerWeights[layer] * Mse(featureLayers[layer](prediction), featureLayers[layer](target).Detach());
        }
        return loss;
    }

    /// <summary>Direct preference optimization loss.</summary>
    /// <param name="policyChosen">Policy score of the preferred answer.</param>
    /// <param name="policyRejected">Policy score of the rejected answer.</param>
    /// <param name="referenceChosen">Reference score of the preferred answer.</param>
    /// <param name="referenceRejected">Reference score of the rejected answer.</param>
    /// <param name="beta">Strength of the preference signal.</param>
    /// <returns>The loss.</returns>
    public static Tensor Dpo(Tensor policyChosen, Tensor policyRejected, Tensor referenceChosen, Tensor referenceRejected, float beta = 0.1f) {
        Tensor margin = beta * ((policyChosen - referenceChosen) - (policyRejected - referenceRejected));
        return (-margin).Softplus().Mean();         // -log sigmoid(margin)
    }

    /// <summary>Margin loss for targets of -1 or 1.</summary>
    /// <param name="prediction">Raw model scores.</param>
    /// <param name="target">-1 or 1 for each score.</param>
    /// <returns>The loss.</returns>
    public static Tensor Hinge(Tensor prediction, Tensor target) => Activations.Relu(1f - target * prediction).Mean();

    /// <summary>Hinge loss with the margin error squared.</summary>
    /// <param name="prediction">Raw model scores.</param>
    /// <param name="target">-1 or 1 for each score.</param>
    /// <returns>The loss.</returns>
    public static Tensor SquaredHinge(Tensor prediction, Tensor target)
        => Activations.Relu(1f - target * prediction).Square().Mean();

    /// <summary>Negative log-likelihood of counts, without the constant term.</summary>
    /// <param name="logRate">Predicted logarithm of the rate.</param>
    /// <param name="target">Observed counts.</param>
    /// <returns>The loss.</returns>
    public static Tensor PoissonNll(Tensor logRate, Tensor target) => (logRate.Exp() - target * logRate).Mean();

    /// <summary>Negative log-likelihood under a normal distribution, without the constant term.</summary>
    /// <param name="mean">Predicted mean.</param>
    /// <param name="target">Observed values.</param>
    /// <param name="variance">Predicted variance, above zero.</param>
    /// <returns>The loss.</returns>
    public static Tensor GaussianNll(Tensor mean, Tensor target, Tensor variance)
        => (0.5f * (variance.Log() + (mean - target).Square() / variance)).Mean();

    /// <summary>log(cosh(error)): squared near zero, linear far away.</summary>
    /// <param name="prediction">Predicted values.</param>
    /// <param name="target">True values.</param>
    /// <returns>The loss.</returns>
    public static Tensor LogCosh(Tensor prediction, Tensor target) {
        Tensor error = prediction - target;
        return (error + Activations.Softplus(-2f * error) - MathF.Log(2)).Mean();
    }

    /// <summary>Asks the preferred item of each pair to score higher by a margin.</summary>
    /// <param name="first">Scores of the first items.</param>
    /// <param name="second">Scores of the second items.</param>
    /// <param name="target">1 if the first item should rank higher, -1 if the second should.</param>
    /// <param name="margin">Wanted gap between the scores.</param>
    /// <returns>The loss.</returns>
    public static Tensor MarginRanking(Tensor first, Tensor second, Tensor target, float margin = 0f)
        => Activations.Relu(margin - target * (first - second)).Mean();

    /// <summary>One minus the cosine of the angle between prediction and target.</summary>
    /// <param name="prediction">Predicted vectors.</param>
    /// <param name="target">True vectors.</param>
    /// <param name="dim">Dimension that holds each vector.</param>
    /// <returns>The loss.</returns>
    public static Tensor CosineDistance(Tensor prediction, Tensor target, int dim = -1) {
        Tensor dot = (prediction * target).Sum(dim);
        Tensor lengths = prediction.Square().Sum(dim).Sqrt() * target.Square().Sum(dim).Sqrt();
        return (1f - dot / (lengths + 1e-8f)).Mean();
    }

    /// <summary>Cross-entropy that skips padding and can weigh classes.</summary>
    /// <param name="logits">Scores shaped [..., classes].</param>
    /// <param name="targets">True class ids, one for each row of scores.</param>
    /// <param name="ignoreIndex">Target id that does not count.</param>
    /// <param name="classWeights">One weight per class, or null to weigh all the same.</param>
    /// <returns>The weighted mean loss, or 0 when every target is ignored.</returns>
    public static Tensor MaskedCrossEntropy(Tensor logits, Tensor targets, int ignoreIndex = -100, Tensor? classWeights = null) {
        int classCount = logits.Size(-1);
        Tensor flatTargets = targets.Reshape(-1);
        Tensor keep = 1f - flatTargets.Eq((float) ignoreIndex);
        Tensor safeTargets = flatTargets * keep;   // ignored rows point at class 0 and get weight 0
        Tensor rows = logits.Reshape(-1, classCount), weights = classWeights is null ? keep : classWeights.IndexSelect(0, safeTargets) * keep;
        if (Tensor.CanCombine && !weights.RequiresGrad && rows.Size(0) == weights.Size(0) && !rows.Shape.Contains(0)) {
            return Tensor.CrossEntropyOfRows(rows, safeTargets, weights);
        }
        Tensor logProbabilities = Activations.LogSoftmax(rows, -1);
        Tensor picked = logProbabilities.Gather(1, safeTargets.Unsqueeze(1)).Squeeze(1);
        return -(picked * weights).Sum() / weights.Sum().Clamp(1e-12f, float.PositiveInfinity);
    }
}
