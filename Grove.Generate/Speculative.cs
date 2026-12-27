using Grove.Core;
using Grove.Models;

namespace Grove.Generate;

/// <summary>Faster generation: a small draft model proposes tokens and a large one checks them.</summary>
/// <remarks>Use it if a small and a large model share the same tokens. The result follows the large one, only faster. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
public static class Speculative {
    /// <summary>A draft model proposes a token and the target model checks it. The output follows the target exactly.</summary>
    /// <param name="proposedToken">Token the draft model chose.</param>
    /// <param name="targetProbabilities">Probabilities from the target model.</param>
    /// <param name="draftProbabilities">Probabilities from the draft model.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The token to emit: the drafted one if accepted, else a replacement.</returns>
    public static int VerifyToken(int proposedToken, float[] targetProbabilities, float[] draftProbabilities, Random random) {
        double acceptance = Math.Min(1.0, targetProbabilities[proposedToken] / draftProbabilities[proposedToken]);
        if (random.NextDouble() < acceptance) {
            return proposedToken;
        }
        float[] residual = new float[targetProbabilities.Length];
        float total = 0;
        for (int i = 0; i < residual.Length; i++) {
            residual[i] = Math.Max(0, targetProbabilities[i] - draftProbabilities[i]);
            total += residual[i];
        }
        for (int i = 0; i < residual.Length; i++) {
            residual[i] /= total;
        }
        return RandomOps.Multinomial(residual, random);
    }

    /// <summary>Continues a text. The result follows the target model exactly, however bad the draft model is.</summary>
    /// <param name="target">Large model that decides.</param>
    /// <param name="draft">Small model with the same vocabulary.</param>
    /// <param name="prompt">Token ids to continue. At least one.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="maxTokens">Largest number of new tokens. Together with the prompt they must fit in both models.</param>
    /// <param name="proposals">Tokens proposed at a time.</param>
    /// <param name="temperature">Higher is more random. 0 always takes the best token.</param>
    /// <param name="stopTokens">Tokens that end the text, or null. They are not returned.</param>
    /// <returns>The new tokens.</returns>
    public static int[] Generate(Gpt target, Gpt draft, IReadOnlyList<int> prompt, Random random, int maxTokens = 100, int proposals = 4, float temperature = 1,
                                 IReadOnlyCollection<int>? stopTokens = null) {
        ModelReader.CheckPrompt(prompt);
        if (target.VocabularySize != draft.VocabularySize) {
            throw new ArgumentException("Both models need the same vocabulary.", nameof(draft));
        }
        int end = prompt.Count + maxTokens;
        if (end > Math.Min(target.MaxLength, draft.MaxLength)) {
            throw new ArgumentException($"Prompt and new tokens need {end} positions, but the models have {target.MaxLength} and {draft.MaxLength}.", nameof(maxTokens));
        }
        List<int> tokens = [.. prompt];
        ModelReader targetReader = new(target), draftReader = new(draft);
        while (tokens.Count < end) {
            int known = tokens.Count, count = Math.Min(proposals, end - known - 1);
            float[][] draftProbabilities = new float[count][];
            for (int i = 0; i < count; i++) {
                draftProbabilities[i] = Probabilities(draftReader.Read(tokens, 1)[0], temperature);
                tokens.Add(RandomOps.Multinomial(draftProbabilities[i], random));
            }
            float[][] targetProbabilities = [.. targetReader.Read(tokens, count + 1).Select(logits => Probabilities(logits, temperature))];
            int accepted = 0;
            int? replacement = null;
            while (accepted < count && replacement is null) {
                int proposed = tokens[known + accepted], chosen = VerifyToken(proposed, targetProbabilities[accepted], draftProbabilities[accepted], random);
                if (chosen == proposed) {
                    accepted++;
                } else {
                    replacement = chosen;
                }
            }
            // The target already looked one step further, so a fully accepted round gives a free token.
            tokens.RemoveRange(known + accepted, count - accepted);
            targetReader.Forget(tokens.Count);
            draftReader.Forget(tokens.Count);
            tokens.Add(replacement ?? RandomOps.Multinomial(targetProbabilities[count], random));
            int stop = stopTokens is null ? -1 : tokens.FindIndex(known, stopTokens.Contains);
            if (stop >= 0) {
                return [.. tokens[prompt.Count..stop]];
            }
        }
        return [.. tokens[prompt.Count..]];
    }

    /// <summary>Probability of each token. Temperature 0 puts everything on the best one.</summary>
    static float[] Probabilities(float[] logits, float temperature) {
        float largest = logits.Max();
        if (temperature <= 0) {
            float[] certain = new float[logits.Length];
            certain[Array.IndexOf(logits, largest)] = 1;
            return certain;
        }
        double[] weights = Array.ConvertAll(logits, logit => Math.Exp((logit - largest) / temperature));
        double total = weights.Sum();
        return Array.ConvertAll(weights, weight => (float) (weight / total));
    }
}
