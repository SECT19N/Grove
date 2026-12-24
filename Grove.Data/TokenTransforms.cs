using Grove.Core;

namespace Grove.Data;

/// <summary>Augmentation for token ids.</summary>
public static class TokenTransforms {
    /// <summary>Removes random tokens. At least one always stays.</summary>
    /// <param name="tokens">Token ids.</param>
    /// <param name="probability">Chance of removing each token.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The remaining ids.</returns>
    public static int[] Drop(int[] tokens, float probability, Random random) {
        int[] kept = [.. tokens.Where(_ => random.NextSingle() >= probability)];
        return kept.Length > 0 || tokens.Length is 0 ? kept : [tokens[random.Next(tokens.Length)]];
    }

    /// <summary>Swaps random pairs of neighbours.</summary>
    /// <param name="tokens">Token ids.</param>
    /// <param name="swaps">Number of swaps.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The ids in their new order.</returns>
    public static int[] SwapNeighbors(int[] tokens, int swaps, Random random) {
        int[] result = [.. tokens];
        for (int i = 0; i < swaps && result.Length > 1; i++) {
            int first = random.Next(result.Length - 1);
            (result[first], result[first + 1]) = (result[first + 1], result[first]);
        }
        return result;
    }

    /// <summary>Prepares a masked language model example as in BERT. Of the chosen tokens, 80% are hidden, 10% replaced and 10% kept.</summary>
    /// <param name="tokens">Token ids.</param>
    /// <param name="maskId">Id that means "hidden".</param>
    /// <param name="vocabularySize">Number of token ids.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="probability">Chance of choosing each token.</param>
    /// <param name="protectedIds">Ids that are never chosen, such as padding.</param>
    /// <returns>Changed ids as input. The target holds the original id of each chosen token and -100 elsewhere, which cross-entropy skips.</returns>
    public static Sample MaskForTraining(int[] tokens, int maskId, int vocabularySize, Random random, float probability = 0.15f, params int[] protectedIds) {
        float[] input = Array.ConvertAll(tokens, token => (float) token), target = new float[tokens.Length];
        for (int i = 0; i < tokens.Length; i++) {
            if (protectedIds.Contains(tokens[i]) || random.NextSingle() >= probability) {
                target[i] = -100;
                continue;
            }
            target[i] = tokens[i];
            float draw = random.NextSingle();
            input[i] = draw < 0.8f ? maskId : draw < 0.9f ? random.Next(vocabularySize) : tokens[i];
        }
        return new Sample(Tensor.FromArray(input, input.Length), Tensor.FromArray(target, target.Length));
    }
}
