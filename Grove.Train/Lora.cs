using Grove.Core;

namespace Grove.Train;

/// <summary>Low-rank adapters for fine-tuning.</summary>
public static class Lora {
    /// <summary>The frozen dense layer plus a scaled low-rank update. weights is frozen; downWeights [rank, inFeatures], upWeights [outFeatures, rank].</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="weights">Frozen base weights.</param>
    /// <param name="bias">Bias added to the output.</param>
    /// <param name="downWeights">Trainable projection down to the rank.</param>
    /// <param name="upWeights">Trainable projection back up.</param>
    /// <param name="alpha">Strength of the update.</param>
    /// <param name="rank">Size of the low-rank bottleneck.</param>
    /// <returns>The layer output with the low-rank update.</returns>
    public static Tensor Dense(Tensor input, Tensor weights, Tensor bias, Tensor downWeights, Tensor upWeights, float alpha, int rank)
        => input.MatMul(weights.Detach().T) + bias + (alpha / rank) * input.MatMul(downWeights.T).MatMul(upWeights.T);
}
