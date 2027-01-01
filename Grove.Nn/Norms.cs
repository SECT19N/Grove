using Grove.Core;

namespace Grove.Nn;

/// <summary>Normalization functions.</summary>
public static class Norms {
    /// <summary>Normalizes each channel over the batch.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="scale">Learned multiplier per channel.</param>
    /// <param name="shift">Learned offset per channel.</param>
    /// <param name="runningMean">Running mean, updated in training.</param>
    /// <param name="runningVariance">Running variance, updated in training.</param>
    /// <param name="training">True while training, false for evaluation.</param>
    /// <param name="momentum">Share of the new batch in the running statistics.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <returns>The normalized tensor.</returns>
    public static Tensor BatchNorm2d(Tensor input, Tensor scale, Tensor shift, ref Tensor runningMean, ref Tensor runningVariance,
                                     bool training, float momentum = 0.1f, float epsilon = 1e-5f) {
        return BatchNorm(input, scale, shift, ref runningMean, ref runningVariance, training, momentum, epsilon);
    }

    /// <summary>Whether a norm can run as one step. A network that is being written down keeps the single steps, which other programs know.</summary>
    private static bool IsOneStep(Tensor input) => !OperationTrace.IsOn && input.Rank > 0 && !input.Shape.Contains(0);

    /// <summary>Normalizes each token over its last dimension.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="scale">Learned multiplier.</param>
    /// <param name="shift">Learned offset.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <returns>The normalized tensor.</returns>
    public static Tensor LayerNorm(Tensor input, Tensor scale, Tensor shift, float epsilon = 1e-5f) {
        if (IsOneStep(input)) {
            return scale * Tensor.NormalizeRows(input, input.Size(-1), isCentered: true, epsilon, "LayerNormalization") + shift;
        }
        Tensor mean = input.Mean(-1, keepDim: true);
        Tensor variance = (input - mean).Square().Mean(-1, keepDim: true);
        return scale * (input - mean) / (variance + epsilon).Sqrt() + shift;
    }

    /// <summary>Divides by the root mean square over the last dimension.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="scale">Learned multiplier.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <returns>The normalized tensor.</returns>
    public static Tensor RmsNorm(Tensor input, Tensor scale, float epsilon = 1e-6f)
        => IsOneStep(input) ? scale * Tensor.NormalizeRows(input, input.Size(-1), isCentered: false, epsilon, "RmsNormalization") : scale * input / (input.Square().Mean(-1, keepDim: true) + epsilon).Sqrt();

    /// <summary>Normalizes groups of channels within each sample.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="scale">Learned multiplier per channel.</param>
    /// <param name="shift">Learned offset per channel.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <returns>The normalized tensor.</returns>
    public static Tensor GroupNorm(Tensor input, int groups, Tensor scale, Tensor shift, float epsilon = 1e-5f) {
        int batch = input.Size(0);
        if (IsOneStep(input) && input.Size(1) % groups is 0) {
            return scale * Tensor.NormalizeRows(input, input.Shape.Aggregate(1, (count, size) => count * size) / (batch * groups), isCentered: true, epsilon, "GroupNormalization") + shift;
        }
        Tensor grouped = input.Reshape(batch, groups, -1);
        Tensor mean = grouped.Mean(-1, keepDim: true);
        Tensor variance = (grouped - mean).Square().Mean(-1, keepDim: true);
        Tensor normalized = ((grouped - mean) / (variance + epsilon).Sqrt()).Reshape(input.Shape);
        return scale * normalized + shift;
    }

    /// <summary>Normalizes each channel of each sample on its own.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="scale">Learned multiplier per channel.</param>
    /// <param name="shift">Learned offset per channel.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <returns>The normalized tensor.</returns>
    public static Tensor InstanceNorm(Tensor input, Tensor scale, Tensor shift, float epsilon = 1e-5f)
        => GroupNorm(input, input.Size(1), scale, shift, epsilon);

    /// <summary>Normalizes each channel over the batch and every other dimension.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...].</param>
    /// <param name="scale">Learned multiplier, broadcast against the input.</param>
    /// <param name="shift">Learned offset, broadcast against the input.</param>
    /// <param name="runningMean">Mean used outside training. Updated during training.</param>
    /// <param name="runningVariance">Variance used outside training. Updated during training.</param>
    /// <param name="training">Use the statistics of this batch.</param>
    /// <param name="momentum">Share of this batch in the running statistics.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <returns>The normalized tensor.</returns>
    public static Tensor BatchNorm(Tensor input, Tensor scale, Tensor shift, ref Tensor runningMean, ref Tensor runningVariance,
                                   bool training, float momentum = 0.1f, float epsilon = 1e-5f) {
        if (!training) {
            return (input - runningMean) * (scale / (runningVariance + epsilon).Sqrt()) + shift;      // the small tensors first, which is much faster
        }
        (Tensor output, Tensor mean, Tensor variance) = Tensor.NormalizeBatch(input, scale, shift, epsilon);
        int count = input.Size(0);
        for (int dim = 2; dim < input.Rank; dim++) {
            count *= input.Size(dim);
        }
        float unbiasedCorrection = count > 1 ? (float) count / (count - 1) : 1f;
        runningMean = (1 - momentum) * runningMean + momentum * mean;
        runningVariance = (1 - momentum) * runningVariance + momentum * variance * unbiasedCorrection;
        return output;
    }

    /// <summary>Splits each output's weights into a direction and a learned length.</summary>
    /// <param name="direction">Weights shaped [outputs, inputs].</param>
    /// <param name="magnitude">Length of each output's weights, shaped [outputs, 1].</param>
    /// <returns>The rebuilt weights.</returns>
    public static Tensor WeightNorm(Tensor direction, Tensor magnitude)
        => magnitude * direction / direction.Square().Sum(1, keepDim: true).Sqrt();

    /// <summary>Divides the weights by their largest singular value, found by power iteration.</summary>
    /// <param name="weights">Weights shaped [outputs, ...].</param>
    /// <param name="iterations">Number of power iteration steps.</param>
    /// <returns>The rescaled weights.</returns>
    public static Tensor SpectralNorm(Tensor weights, int iterations = 1) {
        Tensor matrix = weights.Reshape(weights.Size(0), -1);
        Tensor frozen = matrix.Detach();
        Tensor left = UnitLength(Tensor.Randn(matrix.Size(0), 1));
        Tensor right = UnitLength(frozen.T.MatMul(left));
        for (int iteration = 0; iteration < iterations; iteration++) {
            left = UnitLength(frozen.MatMul(right));
            right = UnitLength(frozen.T.MatMul(left));
        }
        Tensor largest = left.T.MatMul(matrix).MatMul(right).Sum();
        return weights / largest;
    }

    /// <summary>Scales a vector to length 1.</summary>
    /// <param name="vector">Vector to scale.</param>
    /// <returns>The scaled vector.</returns>
    static Tensor UnitLength(Tensor vector) => vector / (vector.Square().Sum().Sqrt() + 1e-12f);
}
