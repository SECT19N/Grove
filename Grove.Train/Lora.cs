using Grove.Core;

namespace Grove.Train;

public static class Lora {
    /// <summary>
    /// The frozen dense layer plus a scaled low-rank update.
    /// weights is frozen; downWeights [rank, inFeatures], upWeights [outFeatures, rank].
    /// </summary>
    public static Tensor Dense(Tensor input, Tensor weights, Tensor bias, Tensor downWeights, Tensor upWeights, float alpha, int rank)
        => input.MatMul(weights.Detach().T) + bias + (alpha / rank) * input.MatMul(downWeights.T).MatMul(upWeights.T);
}
