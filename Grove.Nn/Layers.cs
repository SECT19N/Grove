using Grove.Core;

namespace Grove.Nn;

/// <summary>Stateless layer math.</summary>
public static class Layers {
    /// <summary>input times the transposed weights, plus bias. Weights are stored as [outFeatures, inFeatures].</summary>
    /// <param name="input">Shape [..., inFeatures].</param>
    /// <param name="weights">Weight tensor.</param>
    /// <param name="bias">Bias added to the output.</param>
    /// <returns>Tensor shaped [..., outputs].</returns>
    public static Tensor Dense(Tensor input, Tensor weights, Tensor bias) => input.MatMul(weights.T) + bias;

    /// <summary>Looks up a vector for each token id.</summary>
    /// <param name="tokenIds">Token ids.</param>
    /// <param name="weights">One row per token in the vocabulary.</param>
    /// <returns>Tensor shaped [batch, time, size].</returns>
    public static Tensor Embedding(Tensor tokenIds, Tensor weights)
        => weights.IndexSelect(0, tokenIds.Reshape(-1)).Reshape(tokenIds.Size(0), tokenIds.Size(1), weights.Size(1));

    /// <summary>[batch, channels, height, width] to [batch, channels].</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>Tensor shaped [batch, channels].</returns>
    public static Tensor GlobalAvgPool(Tensor input) => input.Mean(-1).Mean(-1);
}
