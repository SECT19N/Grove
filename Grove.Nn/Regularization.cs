using Grove.Core;

namespace Grove.Nn;

/// <summary>Dropout, noise and weight penalties.</summary>
public static class Regularization {
    /// <summary>Inverted dropout scales at train time, so eval is the identity.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dropProbability">Chance that a value is zeroed.</param>
    /// <param name="training">True while training, false for evaluation.</param>
    /// <returns>The tensor after dropout.</returns>
    public static Tensor Dropout(Tensor input, float dropProbability, bool training) {
        if (!training || dropProbability is 0) {
            return input;
        }
        Tensor mask = Tensor.Rand(input.Shape).Ge(dropProbability);
        return input * mask / (1 - dropProbability);
    }

    /// <summary>Drops a whole residual branch for each sample. Usage: output = input + DropPath(layer(input), ...).</summary>
    /// <param name="branch">Output of the residual branch.</param>
    /// <param name="dropProbability">Chance that a sample's branch is dropped.</param>
    /// <param name="training">True while training, false for evaluation.</param>
    /// <returns>The branch after dropping.</returns>
    public static Tensor DropPath(Tensor branch, float dropProbability, bool training) {
        if (!training || dropProbability is 0) {
            return branch;
        }
        int[] maskShape = new int[branch.Rank];
        Array.Fill(maskShape, 1);
        maskShape[0] = branch.Size(0);
        Tensor mask = Tensor.Rand(maskShape).Ge(dropProbability);
        return branch * mask / (1 - dropProbability);
    }

    /// <summary>Drops whole channels instead of single values.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...].</param>
    /// <param name="dropProbability">Chance of dropping each channel.</param>
    /// <param name="training">When false the input is returned unchanged.</param>
    /// <returns>The tensor after dropout.</returns>
    public static Tensor SpatialDropout(Tensor input, float dropProbability, bool training) {
        if (!training || dropProbability is 0) {
            return input;
        }
        int[] maskShape = new int[input.Rank];
        Array.Fill(maskShape, 1);
        maskShape[0] = input.Size(0);
        maskShape[1] = input.Size(1);
        Tensor mask = Tensor.Rand(maskShape).Ge(dropProbability);
        return input * mask / (1 - dropProbability);
    }

    /// <summary>Dropout that keeps mean 0 and variance 1, for use with SELU.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dropProbability">Chance of dropping each value.</param>
    /// <param name="training">When false the input is returned unchanged.</param>
    /// <returns>The tensor after dropout.</returns>
    public static Tensor AlphaDropout(Tensor input, float dropProbability, bool training) {
        if (!training || dropProbability is 0) {
            return input;
        }
        const float droppedValue = -1.7580993408473766f;
        float keepProbability = 1 - dropProbability;
        float scale = 1f / MathF.Sqrt(keepProbability + droppedValue * droppedValue * keepProbability * dropProbability);
        float shift = -scale * dropProbability * droppedValue;
        Tensor mask = Tensor.Rand(input.Shape).Ge(dropProbability);
        return scale * Tensor.Where(mask, input, Tensor.Full(droppedValue, 1)) + shift;
    }

    /// <summary>Adds normal noise during training.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="standardDeviation">Size of the noise.</param>
    /// <param name="training">When false the input is returned unchanged.</param>
    /// <returns>The noisy tensor.</returns>
    public static Tensor GaussianNoise(Tensor input, float standardDeviation, bool training) {
        if (!training || standardDeviation is 0) {
            return input;
        }
        return input + standardDeviation * Tensor.Randn(input.Shape);
    }

    /// <summary>Multiplies by normal noise centered on 1 during training.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dropProbability">Sets the noise size to match dropout with this probability.</param>
    /// <param name="training">When false the input is returned unchanged.</param>
    /// <returns>The noisy tensor.</returns>
    public static Tensor GaussianDropout(Tensor input, float dropProbability, bool training) {
        if (!training || dropProbability is 0) {
            return input;
        }
        float standardDeviation = MathF.Sqrt(dropProbability / (1 - dropProbability));
        return input * (1f + standardDeviation * Tensor.Randn(input.Shape));
    }

    /// <summary>Sum of absolute weights, to add to a loss.</summary>
    /// <param name="weights">Tensors to penalize.</param>
    /// <param name="strength">Multiplier for the penalty.</param>
    /// <returns>A one-element tensor with the penalty.</returns>
    public static Tensor L1Penalty(IEnumerable<Tensor> weights, float strength) {
        Tensor total = Tensor.Zeros(1);
        foreach (Tensor weight in weights) {
            total = total + weight.Abs().Sum();
        }
        return strength * total;
    }

    /// <summary>Sum of squared weights, to add to a loss.</summary>
    /// <param name="weights">Tensors to penalize.</param>
    /// <param name="strength">Multiplier for the penalty.</param>
    /// <returns>A one-element tensor with the penalty.</returns>
    public static Tensor L2Penalty(IEnumerable<Tensor> weights, float strength) {
        Tensor total = Tensor.Zeros(1);
        foreach (Tensor weight in weights) {
            total = total + weight.Square().Sum();
        }
        return strength * total;
    }
}
