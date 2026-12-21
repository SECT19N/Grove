using Grove.Core;

namespace Grove.Nn;

public static class Layers {
    /// <summary>input times the transposed weights, plus bias. Weights are stored as [outFeatures, inFeatures].</summary>
    public static Tensor Dense(Tensor input, Tensor weights, Tensor bias) => input.MatMul(weights.T) + bias;

    /// <summary>tokenIds [batch, time], weights [vocabularySize, features].</summary>
    public static Tensor Embedding(Tensor tokenIds, Tensor weights)
        => weights.IndexSelect(0, tokenIds.Reshape(-1)).Reshape(tokenIds.Size(0), tokenIds.Size(1), weights.Size(1));

    /// <summary>[batch, channels, height, width] to [batch, channels].</summary>
    public static Tensor GlobalAvgPool(Tensor input) => input.Mean(-1).Mean(-1);
}
