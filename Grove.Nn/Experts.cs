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
    /// <param name="sharesAddToOne">Divide the shares of the chosen experts by their sum.</param>
    /// <returns>The mixed output and the load balancing loss.</returns>
    public static (Tensor Output, Tensor AuxiliaryLoss) MoE(Tensor input, Tensor routerWeights, Func<Tensor, Tensor>[] experts,
                                                           int topCount, float auxiliaryWeight = 0.01f, bool sharesAddToOne = true) {
        int expertCount = experts.Length;
        Tensor probabilities = Activations.Softmax(input.MatMul(routerWeights), -1);        // [tokens, expertCount]
        (Tensor? topProbabilities, Tensor? topExperts) = probabilities.TopK(topCount, -1);           // [tokens, topCount]
        topProbabilities = sharesAddToOne ? topProbabilities / topProbabilities.Sum(-1, keepDim: true) : topProbabilities;
        Tensor output = Tensor.Zeros(input.Shape);
        for (int expert = 0; expert < expertCount; expert++) {
            Tensor weight = (topProbabilities * topExperts.Eq(expert)).Sum(-1, keepDim: true);   // 0 where the expert is not chosen
            output = output + weight * experts[expert](input);
        }
        // Only training needs the loss, so it does not belong to the steps of a stored network.
        return (output, OperationTrace.Hidden(() => BalanceLoss(probabilities, auxiliaryWeight)));
    }

    /// <summary>The same as <see cref="MoE"/>, but each expert only gets the tokens that chose it.</summary>
    /// <param name="input">One row per token.</param>
    /// <param name="routerWeights">Scores each expert for each token.</param>
    /// <param name="experts">The expert networks. Each must work on every token alone.</param>
    /// <param name="topCount">Experts used per token.</param>
    /// <param name="auxiliaryWeight">Weight of the load-balancing loss.</param>
    /// <param name="sharesAddToOne">Divide the shares of the chosen experts by their sum.</param>
    /// <returns>The mixed output and the load balancing loss.</returns>
    public static (Tensor Output, Tensor AuxiliaryLoss) SparseMoE(Tensor input, Tensor routerWeights, Func<Tensor, Tensor>[] experts,
                                                                 int topCount, float auxiliaryWeight = 0.01f, bool sharesAddToOne = true) {
        int tokens = input.Size(0);
        Tensor probabilities = Activations.Softmax(input.MatMul(routerWeights), -1);
        (Tensor topProbabilities, Tensor topExperts) = probabilities.TopK(topCount, -1);
        topProbabilities = sharesAddToOne ? topProbabilities / topProbabilities.Sum(-1, keepDim: true) : topProbabilities;

        // Every token has the same number of places, one for each expert that it chose. The results come out sorted by expert and then go back to their places.
        int[] chosen = Array.ConvertAll(topExperts.ToArray(), expert => (int) expert);
        List<int>[] places = [.. experts.Select(_ => new List<int>())];
        for (int place = 0; place < chosen.Length; place++) {
            places[chosen[place]].Add(place);
        }
        List<Tensor> results = [];
        float[] origins = new float[chosen.Length];
        int done = 0;
        foreach ((int expert, List<int> own) in places.Index()) {
            if (own.Count is 0) {
                continue;
            }
            results.Add(experts[expert](input.IndexSelect(0, Tensor.FromArray([.. own.Select(place => (float) (place / topCount))], own.Count))));
            foreach (int place in own) {
                origins[place] = done++;
            }
        }
        Tensor output = Tensor.Cat(0, [.. results]).IndexSelect(0, Tensor.FromArray(origins, origins.Length)).Reshape(tokens, topCount, -1);
        return ((output * topProbabilities.Unsqueeze(-1)).Sum(1), BalanceLoss(probabilities, auxiliaryWeight));
    }

    static Tensor BalanceLoss(Tensor probabilities, float weight) {
        int expertCount = probabilities.Size(-1);
        Tensor shareOfTokens = probabilities.Argmax(-1).Unsqueeze(-1).Eq(Tensor.Arange(expertCount)).Mean(0);
        return weight * expertCount * (shareOfTokens * probabilities.Mean(0)).Sum();
    }
}
