using Grove.Core;

namespace Grove.Nn;

/// <summary>Every loss is a mean over the batch unless noted.</summary>
public static class Losses {
    public static Tensor Mse(Tensor prediction, Tensor target) => (prediction - target).Square().Mean();
    public static Tensor Mae(Tensor prediction, Tensor target) => (prediction - target).Abs().Mean();

    public static Tensor Huber(Tensor prediction, Tensor target, float delta = 1f) {
        var error = (prediction - target).Abs();
        return Tensor.Where(error.Le(delta), 0.5f * error.Square(), delta * (error - 0.5f * delta)).Mean();
    }

    /// <summary>logProbabilities [batch, classes], target [batch] class ids.</summary>
    public static Tensor Nll(Tensor logProbabilities, Tensor target)
        => -logProbabilities.Gather(1, target.Unsqueeze(1)).Mean();

    public static Tensor CrossEntropy(Tensor logits, Tensor target) => Nll(Activations.LogSoftmax(logits, -1), target);

    /// <summary>The logits form, which is the stable one.</summary>
    public static Tensor BceWithLogits(Tensor logits, Tensor target)
        => (logits.Clamp(0, float.PositiveInfinity) - logits * target + (1f + (-logits.Abs()).Exp()).Log()).Mean();

    public static Tensor FocalBinary(Tensor logits, Tensor target, float alpha = 0.25f, float gamma = 2f) {
        var probability = logits.Sigmoid();
        var probabilityOfTruth = target * probability + (1f - target) * (1f - probability);
        var classWeight = target * alpha + (1f - target) * (1 - alpha);
        var negativeLogLikelihood = logits.Clamp(0, float.PositiveInfinity) - logits * target + (1f + (-logits.Abs()).Exp()).Log();
        return (classWeight * (1f - probabilityOfTruth).Pow(gamma) * negativeLogLikelihood).Mean();
    }

    public static Tensor SmoothedCrossEntropy(Tensor logits, Tensor target, float smoothing = 0.1f) {
        int classCount = logits.Size(-1);
        var logProbabilities = Activations.LogSoftmax(logits, -1);
        var oneHot = target.Unsqueeze(1).Eq(Tensor.Arange(classCount));
        var smoothedTarget = (1 - smoothing) * oneHot + smoothing / classCount;
        return -(smoothedTarget * logProbabilities).Sum(-1).Mean();
    }

    /// <summary>Takes log-probabilities over the last dim.</summary>
    public static Tensor KlDiv(Tensor logP, Tensor logQ) => (logP.Exp() * (logP - logQ)).Sum(-1).Mean();

    /// <summary>log(exp(first) + exp(second)) without overflow.</summary>
    public static float LogAdd(float first, float second) {
        if (float.IsNegativeInfinity(first)) return second;
        if (float.IsNegativeInfinity(second)) return first;
        float max = MathF.Max(first, second);
        return max + MathF.Log(MathF.Exp(first - max) + MathF.Exp(second - max));
    }

    /// <summary>logProbabilities [time, symbols] log-softmax outputs; labels hold no blanks.</summary>
    public static float CtcLoss(float[,] logProbabilities, int[] labels, int blank = 0) {
        int timeSteps = logProbabilities.GetLength(0), stateCount = 2 * labels.Length + 1;
        var labelsWithBlanks = new int[stateCount];
        for (int state = 0; state < stateCount; state++) labelsWithBlanks[state] = state % 2 == 0 ? blank : labels[state / 2];
        var forward = new float[stateCount];
        Array.Fill(forward, float.NegativeInfinity);
        forward[0] = logProbabilities[0, blank];
        if (stateCount > 1) forward[1] = logProbabilities[0, labelsWithBlanks[1]];
        for (int time = 1; time < timeSteps; time++) {
            var next = new float[stateCount];
            for (int state = 0; state < stateCount; state++) {
                float total = forward[state];
                if (state >= 1) total = LogAdd(total, forward[state - 1]);
                bool canSkipBlank = state >= 2 && labelsWithBlanks[state] != blank && labelsWithBlanks[state] != labelsWithBlanks[state - 2];
                if (canSkipBlank) total = LogAdd(total, forward[state - 2]);
                next[state] = total + logProbabilities[time, labelsWithBlanks[state]];
            }
            forward = next;
        }
        return -(stateCount > 1 ? LogAdd(forward[stateCount - 1], forward[stateCount - 2]) : forward[stateCount - 1]);
    }

    /// <summary>
    /// RNN-T. blankLogProbabilities [time, labelCount + 1]; emitLogProbabilities [time, labelCount],
    /// where [time, emitted] is the log-probability of label number emitted + 1 at that point.
    /// </summary>
    public static float RnntLoss(float[,] blankLogProbabilities, float[,] emitLogProbabilities) {
        int timeSteps = blankLogProbabilities.GetLength(0), labelCount = emitLogProbabilities.GetLength(1);
        var forward = new float[timeSteps, labelCount + 1];
        for (int time = 0; time < timeSteps; time++)
            for (int emitted = 0; emitted <= labelCount; emitted++) {
                if (time == 0 && emitted == 0) { forward[0, 0] = 0; continue; }
                float fromBlank = time > 0 ? forward[time - 1, emitted] + blankLogProbabilities[time - 1, emitted] : float.NegativeInfinity;
                float fromLabel = emitted > 0 ? forward[time, emitted - 1] + emitLogProbabilities[time, emitted - 1] : float.NegativeInfinity;
                forward[time, emitted] = LogAdd(fromBlank, fromLabel);
            }
        return -(forward[timeSteps - 1, labelCount] + blankLogProbabilities[timeSteps - 1, labelCount]);
    }

    /// <summary>queries and keys are [batch, features]. Matching pairs sit on the diagonal.</summary>
    public static Tensor InfoNce(Tensor queries, Tensor keys, float temperature = 0.07f) {
        queries = queries / MathOps.Norm(queries, 2, -1, keepDim: true);
        keys = keys / MathOps.Norm(keys, 2, -1, keepDim: true);
        return CrossEntropy(queries.MatMul(keys.T) / temperature, Tensor.Arange(queries.Size(0)));
    }

    public static Tensor Triplet(Tensor anchor, Tensor positive, Tensor negative, float margin = 1f) {
        var positiveDistance = MathOps.Norm(anchor - positive, 2, -1);
        var negativeDistance = MathOps.Norm(anchor - negative, 2, -1);
        return (positiveDistance - negativeDistance + margin).Clamp(0, float.PositiveInfinity).Mean();
    }

    /// <summary>Soft Dice on predicted probabilities and ground truth.</summary>
    public static Tensor DiceLoss(Tensor prediction, Tensor target, float smoothing = 1f)
        => 1f - (2f * (prediction * target).Sum() + smoothing) / (prediction.Sum() + target.Sum() + smoothing);

    public static Tensor IouLoss(Tensor prediction, Tensor target, float smoothing = 1f) {
        var intersection = (prediction * target).Sum();
        return 1f - (intersection + smoothing) / (prediction.Sum() + target.Sum() - intersection + smoothing);
    }

    /// <summary>GAN discriminator loss. Takes discriminator logits.</summary>
    public static Tensor DLoss(Tensor realLogits, Tensor fakeLogits)
        => BceWithLogits(realLogits, Tensor.Ones(realLogits.Shape)) + BceWithLogits(fakeLogits, Tensor.Zeros(fakeLogits.Shape));

    /// <summary>Non-saturating GAN generator loss.</summary>
    public static Tensor GLoss(Tensor fakeLogits) => BceWithLogits(fakeLogits, Tensor.Ones(fakeLogits.Shape));

    /// <summary>alphaBar [batch, 1, 1, 1] is picked per sample from the noise schedule at its timestep.</summary>
    public static Tensor DiffusionLoss(Tensor cleanImages, Tensor alphaBar, Tensor timesteps, Func<Tensor, Tensor, Tensor> model) {
        var noise = Tensor.Randn(cleanImages.Shape);
        var noisyImages = alphaBar.Sqrt() * cleanImages + (1f - alphaBar).Sqrt() * noise;
        return Mse(model(noisyImages, timesteps), noise);
    }

    /// <summary>featureLayers are layers of a frozen network.</summary>
    public static Tensor Perceptual(Tensor prediction, Tensor target, Func<Tensor, Tensor>[] featureLayers, float[] layerWeights) {
        var loss = Tensor.Zeros(1);
        for (int layer = 0; layer < featureLayers.Length; layer++)
            loss = loss + layerWeights[layer] * Mse(featureLayers[layer](prediction), featureLayers[layer](target).Detach());
        return loss;
    }

    /// <summary>Each argument is the summed token log-probability of a full response, under the policy or the reference model.</summary>
    public static Tensor Dpo(Tensor policyChosen, Tensor policyRejected, Tensor referenceChosen, Tensor referenceRejected, float beta = 0.1f) {
        var margin = beta * ((policyChosen - referenceChosen) - (policyRejected - referenceRejected));
        return (1f + (-margin).Exp()).Log().Mean();         // -log sigmoid(margin)
    }
}
