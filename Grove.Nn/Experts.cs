using Grove.Core;

namespace Grove.Nn;

/// <summary>Mixture of experts.</summary>
public static class Experts {
    /// <summary>Mixture of experts. input [tokens, features]; routerWeights [features, expertCount]. Reference only: it runs every expert on every token.</summary>
    /// <param name="input">One row per token.</param>
    /// <param name="routerWeights">Scores each expert for each token.</param>
    /// <param name="experts">The expert networks.</param>
    /// <param name="topCount">Experts used per token.</param>
    /// <param name="auxiliaryWeight">Weight of the load-balancing loss.</param>
    /// <returns>The mixed output and the load balancing loss.</returns>
    public static (Tensor Output, Tensor AuxiliaryLoss) MoE(Tensor input, Tensor routerWeights, Func<Tensor, Tensor>[] experts,
                                                           int topCount, float auxiliaryWeight = 0.01f) {
        int expertCount = experts.Length;
        Tensor probabilities = Activations.Softmax(input.MatMul(routerWeights), -1);        // [tokens, expertCount]
        (Tensor? topProbabilities, Tensor? topExperts) = probabilities.TopK(topCount, -1);           // [tokens, topCount]
        topProbabilities = topProbabilities / topProbabilities.Sum(-1, keepDim: true);
        Tensor output = Tensor.Zeros(input.Shape);
        for (int expert = 0; expert < expertCount; expert++) {
            Tensor weight = (topProbabilities * topExperts.Eq(expert)).Sum(-1, keepDim: true);   // 0 where the expert is not chosen
            output = output + weight * experts[expert](input);
        }
        Tensor shareOfTokens = probabilities.Argmax(-1).Unsqueeze(-1).Eq(Tensor.Arange(expertCount)).Mean(0);
        Tensor auxiliaryLoss = auxiliaryWeight * expertCount * (shareOfTokens * probabilities.Mean(0)).Sum();
        return (output, auxiliaryLoss);
    }
}
