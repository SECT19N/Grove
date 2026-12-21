using Grove.Core;

namespace Grove.Nn;

public static class Experts {
    /// <summary>Mixture of experts. input [tokens, features]; routerWeights [features, expertCount]. Reference only: it runs every expert on every token.</summary>
    public static (Tensor Output, Tensor AuxiliaryLoss) MoE(Tensor input, Tensor routerWeights, Func<Tensor, Tensor>[] experts,
                                                           int topCount, float auxiliaryWeight = 0.01f) {
        int expertCount = experts.Length;
        var probabilities = Activations.Softmax(input.MatMul(routerWeights), -1);        // [tokens, expertCount]
        var (topProbabilities, topExperts) = probabilities.TopK(topCount, -1);           // [tokens, topCount]
        topProbabilities = topProbabilities / topProbabilities.Sum(-1, keepDim: true);
        var output = Tensor.Zeros(input.Shape);
        for (int expert = 0; expert < expertCount; expert++) {
            var weight = (topProbabilities * topExperts.Eq(expert)).Sum(-1, keepDim: true);   // 0 where the expert is not chosen
            output = output + weight * experts[expert](input);
        }
        var shareOfTokens = probabilities.Argmax(-1).Unsqueeze(-1).Eq(Tensor.Arange(expertCount)).Mean(0);
        var auxiliaryLoss = auxiliaryWeight * expertCount * (shareOfTokens * probabilities.Mean(0)).Sum();
        return (output, auxiliaryLoss);
    }
}
