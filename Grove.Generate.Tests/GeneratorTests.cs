using Grove.Models;

namespace Grove.Generate.Tests;

/// <summary>Tests for the generation loops with small random models.</summary>
public class GeneratorTests {
    static readonly int[] Prompt = [3, 1, 4, 1, 5];

    static Gpt Model(int seed, bool modern = false, int maxLength = 64, int layers = 2, int? keyValueHeads = null, int? distinctLayers = null) {
        Tensor.Seed(seed);
        Gpt model = new(11, new TransformerOptions { Features = 16, Heads = 4, Layers = layers, MaxLength = maxLength, Dropout = 0.3f, DistinctLayers = distinctLayers }, modern, keyValueHeads);
        model.Build(Tensor.Zeros(1, 4));
        foreach (Parameter parameter in model.Parameters()) {
            parameter.Value = parameter.Value * 3f;           // larger scores, so that the tokens differ in probability
        }
        return model;
    }

    /// <summary>The cache never changes the text, also when the text outgrows the model.</summary>
    [Theory]
    [InlineData(false, 64, null), InlineData(true, 64, null), InlineData(true, 64, 2), InlineData(false, 8, null), InlineData(true, 7, 1), InlineData(true, 64, null, 1)]
    public void CacheGivesTheSameText(bool modern, int maxLength, int? keyValueHeads, int? distinctLayers = null) {
        Gpt model = Model(1, modern, maxLength, keyValueHeads: keyValueHeads, distinctLayers: distinctLayers);
        GenerationOptions options = new() { MaxTokens = 40, Temperature = 0.8f, TopK = 8, RepetitionPenalty = 1.1f };
        int[] cached = Generator.Generate(model, Prompt, new Random(5), options);
        Assert.Equal(40, cached.Length);
        Assert.Equal(Generator.Generate(model, Prompt, new Random(5), options with { UseCache = false }), cached);
        Assert.True(cached.Distinct().Count() > 2);
        Assert.True(model.IsTraining);
    }

    /// <summary>Generation ends before a stop token, and streaming runs only as far as it is read.</summary>
    [Fact]
    public void StopsAndStreams() {
        Gpt model = Model(2);
        int[] all = Generator.Generate(model, Prompt, new Random(1), new GenerationOptions { MaxTokens = 20 });
        int stop = all[10];
        Assert.Equal(all[..Array.IndexOf(all, stop)], Generator.Generate(model, Prompt, new Random(1), new GenerationOptions { MaxTokens = 20, StopTokens = [stop] }));
        Assert.Equal(all[..3], Generator.Stream(model, Prompt, new Random(1)).Take(3));
        Assert.Throws<ArgumentException>(() => Generator.Stream(model, [], new Random(1)));
    }

    /// <summary>The penalty lowers positive and negative scores.</summary>
    [Fact]
    public void RepetitionPenalty() {
        float[] logits = [2, -2, 1];
        Generator.PenalizeRepetition(logits, [0, 1, 1], 2);
        Assert.Equal([1, -4, 1], logits);
    }

    /// <summary>One beam is greedy, and enough beams find the best answer of all.</summary>
    [Fact]
    public void BeamSearchFindsTheBest() {
        Gpt model = Model(3);
        int[] greedy = Generator.Generate(model, Prompt, new Random(0), new GenerationOptions { MaxTokens = 12, Temperature = 0, StopTokens = [0] });
        Assert.Equal(greedy, BeamSearch.Search(model, Prompt, endId: 0, beams: 1, maxTokens: 12));

        // A tiny made-up model where the best first token leads to a worse answer. All answers are tried by hand.
        Random random = new(7);
        for (int trial = 0; trial < 30; trial++) {
            float[] table = [.. Enumerable.Range(0, 4 * 3).Select(_ => (float) (4 * random.NextDouble()))];
            Tensor Scores(Tensor tokens) => Tensor.FromArray(table, 4, 3).IndexSelect(0, tokens.Reshape(-1)).Reshape(tokens.Size(0), tokens.Size(1), 3);
            int[] found = BeamSearch.Search(Scores, [3], endId: 0, beams: 81, maxTokens: 4, penaltyPower: 0.6);
            Assert.Equal(BestByHand(table), found);
        }
    }

    static int[] BestByHand(float[] table) {
        (int[] Tokens, double Score) best = ([], double.NegativeInfinity);
        void Visit(int[] tokens, double sum) {
            int previous = tokens.Length is 0 ? 3 : tokens[^1];
            double total = Math.Log(Enumerable.Range(0, 3).Sum(token => Math.Exp(table[previous * 3 + token])));
            for (int token = 0; token < 3; token++) {
                double next = sum + table[previous * 3 + token] - total;
                int[] longer = token is 0 ? tokens : [.. tokens, token];
                if (token is 0 || longer.Length is 4) {
                    double score = BeamSearch.Score(next, tokens.Length + 1);
                    if (score > best.Score) {
                        best = (longer, score);
                    }
                } else {
                    Visit(longer, next);
                }
            }
        }
        Visit([], 0);
        return best.Tokens;
    }

    /// <summary>With temperature 0 the draft model changes only the speed.</summary>
    [Fact]
    public void SpeculativeEqualsTheTarget() {
        Gpt target = Model(4);
        int[] expected = Generator.Generate(target, Prompt, new Random(0), new GenerationOptions { MaxTokens = 30, Temperature = 0 });
        foreach (Gpt draft in new[] { target, Model(5, layers: 1), Model(6, modern: true) }) {
            for (int proposals = 1; proposals < 6; proposals++) {
                Assert.Equal(expected, Speculative.Generate(target, draft, Prompt, new Random(0), 30, proposals, temperature: 0));
            }
        }
        int stop = expected[7];
        Assert.Equal(expected[..Array.IndexOf(expected, stop)], Speculative.Generate(target, Model(5), Prompt, new Random(0), 30, temperature: 0, stopTokens: [stop]));
        Assert.Throws<ArgumentException>(() => Speculative.Generate(target, target, Prompt, new Random(0), 60));
    }

    /// <summary>With randomness, the third token is as frequent as with the target alone.</summary>
    [Fact]
    public void SpeculativeKeepsTheDistribution() {
        Gpt target = Model(8, layers: 1), draft = Model(9, layers: 1);
        const int Runs = 3000;
        double[] alone = new double[11], together = new double[11];
        Random random = new(3);
        for (int i = 0; i < Runs; i++) {
            alone[Generator.Generate(target, Prompt, random, new GenerationOptions { MaxTokens = 3 })[2]] += 1.0 / Runs;
            together[Speculative.Generate(target, draft, Prompt, random, 3, proposals: 2)[2]] += 1.0 / Runs;
        }
        for (int token = 0; token < 11; token++) {
            Assert.True(Math.Abs(alone[token] - together[token]) < 0.05, $"token {token}: {alone[token]:F3} against {together[token]:F3}");
        }
    }
}
