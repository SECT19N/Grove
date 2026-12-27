using Grove.Core;
using Grove.Models;
using Grove.Nn;

namespace Grove.Generate;

/// <summary>Follows several likely answers at once and returns the best whole one.</summary>
/// <remarks>Use it for translations and other tasks with one right answer. For free writing it tends to give dull texts. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="BeamSearch" /></example>
public static class BeamSearch {
    /// <summary>Score of a partial answer in beam search.</summary>
    /// <param name="sumLogProbability">Total log-probability of its tokens.</param>
    /// <param name="length">Number of tokens.</param>
    /// <param name="penaltyPower">Strength of the length penalty.</param>
    /// <returns>The score used to rank beams.</returns>
    public static double Score(double sumLogProbability, int length, double penaltyPower = 0.6)
        => sumLogProbability / Math.Pow((5.0 + length) / 6.0, penaltyPower);

    /// <summary>Searches the best continuation of a language model.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="prompt">Token ids to continue. At least one.</param>
    /// <param name="endId">Token that ends an answer.</param>
    /// <param name="beams">Number of answers to follow.</param>
    /// <param name="maxTokens">Largest number of new tokens.</param>
    /// <param name="penaltyPower">Strength of the length penalty.</param>
    /// <returns>The best new tokens, without the end token.</returns>
    public static int[] Search(Gpt model, IReadOnlyList<int> prompt, int endId, int beams = 4, int maxTokens = 100, double penaltyPower = 0.6) {
        ModelReader.CheckPrompt(prompt);
        return InEvaluation(model, () => Search(tokens => model.Forward(tokens.Slice(1, Math.Max(0, tokens.Size(1) - model.MaxLength), tokens.Size(1))),
                                                prompt, endId, beams, maxTokens, penaltyPower));
    }

    /// <summary>Searches the best answer to a source sequence.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="source">Source ids.</param>
    /// <param name="startId">Token that starts every answer.</param>
    /// <param name="endId">Token that ends an answer.</param>
    /// <param name="beams">Number of answers to follow. 1 always takes the best token.</param>
    /// <param name="maxTokens">Largest number of new tokens.</param>
    /// <param name="penaltyPower">Strength of the length penalty.</param>
    /// <returns>The best answer, without the start and end tokens.</returns>
    public static int[] Search(Seq2Seq model, IReadOnlyList<int> source, int startId, int endId, int beams = 4, int maxTokens = 100, double penaltyPower = 0.6)
        => InEvaluation(model, () => {
            Tensor sourceRow = Tensor.FromArray([.. source.Select(token => (float) token)], 1, source.Count), encoded = model.Encode(sourceRow);
            return Search(tokens => model.Decode(tokens, encoded.RepeatInterleave(tokens.Size(0), 0), sourceRow.RepeatInterleave(tokens.Size(0), 0)),
                          [startId], endId, beams, maxTokens, penaltyPower);
        });

    /// <summary>Searches with any model.</summary>
    /// <param name="scores">Turns token ids [beams, time] into scores [beams, time, vocabulary]. Only the last position is used.</param>
    /// <param name="prompt">Token ids to continue.</param>
    /// <param name="endId">Token that ends an answer.</param>
    /// <param name="beams">Number of answers to follow.</param>
    /// <param name="maxTokens">Largest number of new tokens.</param>
    /// <param name="penaltyPower">Strength of the length penalty.</param>
    /// <returns>The best new tokens, without the end token.</returns>
    public static int[] Search(Func<Tensor, Tensor> scores, IReadOnlyList<int> prompt, int endId, int beams, int maxTokens, double penaltyPower) {
        if (beams < 1) {
            throw new ArgumentOutOfRangeException(nameof(beams), "Beam search needs at least one beam.");
        }
        List<(int[] Tokens, double Sum)> running = [([], 0)], finished = [];
        for (int length = 1; length <= maxTokens && running.Count > 0; length++) {
            float[] ids = [.. running.SelectMany(beam => prompt.Concat(beam.Tokens)).Select(token => (float) token)];
            Tensor output = scores(Tensor.FromArray(ids, running.Count, prompt.Count + length - 1));
            Tensor last = Activations.LogSoftmax(output.Slice(1, output.Size(1) - 1, output.Size(1)).Squeeze(1), -1);
            int vocabularySize = last.Size(1);
            float[] logProbabilities = last.ToArray();
            // Twice as many as needed, because at most one candidate of each beam is an end token.
            int[] best = [.. Enumerable.Range(0, logProbabilities.Length)
                .OrderByDescending(i => running[i / vocabularySize].Sum + logProbabilities[i]).Take(2 * beams)];
            List<(int[] Tokens, double Sum)> next = [];
            foreach ((int rank, int i) in best.Index()) {
                (int[] tokens, double sum) = running[i / vocabularySize];
                sum += logProbabilities[i];
                if (i % vocabularySize == endId) {
                    if (rank < beams) {
                        finished.Add((tokens, Score(sum, length, penaltyPower)));
                    }
                } else if (next.Count < beams) {
                    next.Add(([.. tokens, i % vocabularySize], sum));
                }
            }
            running = next;
            // Sums only fall, so stop once even the longest answer could not beat the best finished one.
            if (finished.Count > 0 && (running.Count is 0 || finished.Max(answer => answer.Sum) >= Score(running[0].Sum, maxTokens, penaltyPower))) {
                running = [];
            }
        }
        foreach ((int[] tokens, double sum) in running) {
            finished.Add((tokens, Score(sum, tokens.Length, penaltyPower)));
        }
        return finished.Count is 0 ? [] : finished.MaxBy(answer => answer.Sum).Tokens;
    }

    static int[] InEvaluation(Module model, Func<int[]> search) {
        bool wasTraining = model.IsTraining;
        model.SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            return search();
        } finally {
            model.SetTraining(wasTraining);
        }
    }
}
