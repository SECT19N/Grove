using System.Text.Json;
using Grove.IO;
using Grove.Models;
using Grove.Nn;

namespace Grove.Generate.Tests;

/// <summary>A recipe from outside of Grove: the slowest pairs stop, and more of them do in longer texts.</summary>
/// <param name="Every">Tokens after which one more pair stops.</param>
public sealed record StoppingScaling(int Every) : RotaryScaling {
    /// <summary>Makes the turned numbers larger.</summary>
    public float Size { get; init; } = 1;

    /// <inheritdoc/>
    public override int Stage(int length) => length / Every;

    /// <inheritdoc/>
    public override float Growth(int length) => Size;

    /// <inheritdoc/>
    public override float[] Factors(RotaryHead head, int length) => [.. Enumerable.Range(0, head.Pairs).Select(pair => pair < head.Pairs - Stage(length) ? 1f : 0f)];
}

/// <summary>Tests for the recipes that stretch rotary positions.</summary>
public class RotaryRecipeTests {
    private static readonly TransformerOptions Small = new() { Features = 32, Heads = 2, Layers = 2, HiddenSize = 24, MaxLength = 64 };

    private static RotaryScaling? Read(object rotary, int maxLength = 64, int? original = null) {
        ModelSettings settings = new(JsonSerializer.SerializeToElement(new { max_position_embeddings = maxLength, original_max_position_embeddings = original }), "test");
        RotaryScaling? recipe = RotaryRecipes.Read(settings, JsonSerializer.SerializeToElement(rotary));
        settings.Check();
        return recipe;
    }

    private static void Same(double[] divisors, RotaryScaling recipe, RotaryHead head, int length = 1) {
        float[] factors = recipe.Factors(head, length);
        Assert.Equal(divisors.Length, factors.Length);
        for (int pair = 0; pair < divisors.Length; pair++) {
            Assert.Equal(1 / divisors[pair], factors[pair], 1e-5);
        }
    }

    /// <summary>Yarn agrees with the published code, for the settings of real models and for limits that lie outside of the head or meet.</summary>
    [Theory]
    [InlineData(128, 500000, 8, 8192, 32, 1, true), InlineData(128, 1e6, 16, 16384, 32, 1, true), InlineData(64, 150000, 32, 4096, 32, 1, false), InlineData(64, 1e6, 4, 32768, 32, 1, true), InlineData(4, 10000, 4, 64, 32, 1, true),
     InlineData(8, 10000, 2, 8, 32, 1, true), InlineData(8, 10000, 2, 2, 32, 1, true), InlineData(64, 10000, 4, 4096, 7, 7, false), InlineData(8, 100, 3, 1000000, 32, 1, true), InlineData(2, 10000, 4, 64, 32, 1, true)]
    public void YarnMatchesTheFormula(int size, double rotaryBase, double factor, int original, double fast, double slow, bool truncate) {
        YarnScaling recipe = new((float) factor) { OriginalLength = original, FastTurns = (float) fast, SlowTurns = (float) slow, WholePairs = truncate };
        Same(Formulas.YarnDivisors(size, rotaryBase, factor, original, fast, slow, truncate), recipe, new RotaryHead(size, (float) rotaryBase));
        Assert.Equal((0, (int) (original * factor)), (recipe.Stage(int.MaxValue), recipe.LongestText));
    }

    /// <summary>The size of the queries is given, follows from the stretch, or is the quotient of two strengths.</summary>
    [Fact]
    public void YarnReadsTheSizeInThreeWays() {
        Assert.Equal(1.2079441541679836, Growth(new { rope_type = "yarn", factor = 8.0, original_max_position_embeddings = 8 }), 1e-6);           // the number in the file of OLMo 3
        Assert.Equal(1.5, Growth(new { rope_type = "yarn", factor = 8.0, original_max_position_embeddings = 8, attention_factor = 1.5, mscale = 1.0, mscale_all_dim = 0.5 }), 1e-6);
        Assert.Equal(1, Growth(new { type = "yarn", factor = 16.0, original_max_position_embeddings = 8, mscale = 1.0, mscale_all_dim = 1.0 }), 1e-6);
        Assert.Equal((1 + 0.1 * Math.Log(16)) / (1 + 0.05 * Math.Log(16)), Growth(new { type = "yarn", factor = 16.0, original_max_position_embeddings = 8, mscale = 1.0, mscale_all_dim = 0.5 }), 1e-6);
        Assert.Equal(1, Growth(new { type = "yarn", factor = 1.0, original_max_position_embeddings = 8 }), 1e-6);
        YarnScaling read = Assert.IsType<YarnScaling>(Read(new { rope_type = "yarn", factor = (double?) null, original_max_position_embeddings = 16, beta_fast = 20, beta_slow = 2, truncate = false }));
        Assert.Equal(new YarnScaling(4) { OriginalLength = 16, FastTurns = 20, SlowTurns = 2, WholePairs = false }, read);                     // the factor follows from the longest text

        static double Growth(object rotary) => Read(rotary)!.Growth(1);
    }

    /// <summary>With steps of one token, the dynamic recipe is the published formula. Otherwise all lengths of a step share the stretch of the longest one.</summary>
    [Fact]
    public void DynamicMatchesTheFormula() {
        RotaryHead head = new(16, 10000);
        DynamicScaling exact = new(3) { OriginalLength = 20, Step = 1 }, steps = exact with { Step = 8 };
        foreach ((int length, int end) in new[] { (1, 20), (20, 20), (21, 28), (28, 28), (29, 36), (60, 60) }) {
            Same(Formulas.DynamicDivisors(16, 10000, 3, 20, length), exact, head, length);
            Same(Formulas.DynamicDivisors(16, 10000, 3, 20, end), steps, head, length);
            Assert.Equal(end, steps.Stage(length));
        }
        Same([1], exact, new RotaryHead(2, 10000), 50);
        Assert.Equal(60, steps.LongestText);
        Assert.Equal(int.MaxValue, steps.Stage(int.MaxValue));
        Assert.Throws<ArgumentOutOfRangeException>(() => exact with { Step = 0 });
        Assert.Equal(new DynamicScaling(3) { OriginalLength = 64 }, Read(new { type = "dynamic", factor = 3.0 }));
    }

    /// <summary>The older recipes calculate what they did when they were a single type.</summary>
    [Fact]
    public void OtherRecipesMatchTheirFormulas() {
        RotaryHead head = new(16, 5000);
        Same([.. Enumerable.Repeat(4.0, 8)], Read(new { rope_type = "linear", factor = 4.0 })!, head);
        double[] expected = [.. Enumerable.Range(0, 8).Select(pair => {
            double turns = 3000 * Math.Pow(5000, -pair / 8.0) / (2 * Math.PI), kept = turns > 4 ? 1 : turns < 1 ? 0 : (turns - 1) / 3;
            return 1 / (kept + (1 - kept) / 8);
        })];
        Same(expected, Read(new { rope_type = "llama3", factor = 8.0, low_freq_factor = 1.0, high_freq_factor = 4.0, original_max_position_embeddings = 3000 })!, head);
        ProportionalScaling part = Assert.IsType<ProportionalScaling>(Read(new { rope_type = "proportional", factor = 2.0, partial_rotary_factor = 0.45 }));
        Assert.Equal([0.5f, 0.5f, 0.5f, 0, 0, 0, 0, 0], part.Factors(head, 1));
        LongRopeScaling two = Assert.IsType<LongRopeScaling>(Read(new { type = "su", short_factor = new[] { 1, 2 }, long_factor = new[] { 3, 4 } }, original: 16));
        Same([1, 2], two, new RotaryHead(4, 10), 16);
        Same([3, 4], two, new RotaryHead(4, 10), 17);
        Assert.Equal(Math.Sqrt(1.5), two.Growth(1), 1e-6);
        Assert.Throws<ArgumentException>(() => two.Factors(head, 1));
        Assert.Equal([1f, 1f, 1 + 0.5f * MathF.Log(2), 1 + 0.5f * MathF.Log(2), 1 + 0.5f * MathF.Log(3)], new QueryGrowth(0.5f, 2).Factors(0, 5));
    }

    /// <summary>What is not known or incomplete is refused with its name. No recipe is fine.</summary>
    [Fact]
    public void UnknownRecipesAreRefused() {
        Assert.Null(Read(new { rope_type = "default", factor = 2 }));
        Assert.Null(Read(new { rope_theta = 50 }));
        foreach ((string name, object rotary) in new (string, object)[] { ("new", new { rope_type = "new", factor = 2 }), ("yarn", new { rope_type = "yarn", factor = 2 }), ("yarn", new { rope_type = "yarn", factor = 2, original_max_position_embeddings = 8, beta_fast = 1, beta_slow = 2 }),
            ("dynamic", new { rope_type = "dynamic" }), ("linear", new { rope_type = "linear", factor = -1 }), ("", new { factor = 2 }), ("longrope", new { rope_type = "longrope", short_factor = new[] { 1 }, long_factor = new[] { 1, 2 } }) }) {
            Assert.Contains($"'{name}'", Assert.Throws<NotSupportedException>(() => Read(rotary)).Message);
        }
    }

    /// <summary>Whatever the recipe does, a text with a cache gives the scores and tokens of one without, also beyond the limits where everything turns in another way.</summary>
    [Fact]
    public void CachesChangeNothing() {
        RotaryScaling[] recipes = [new YarnScaling(4) { OriginalLength = 8 }, new DynamicScaling(4) { OriginalLength = 8, Step = 5 }, new DynamicScaling(4) { OriginalLength = 8, Step = 1 }, new ProportionalScaling(0.5f), new StoppingScaling(7) { Size = 1.2f },
            new LongRopeScaling([1, 1, 1, 1, 1, 1, 1, 1], [1, 2, 3, 4, 5, 6, 7, 8]) { OriginalLength = 9 }];
        foreach (RotaryScaling recipe in recipes) {
            Tensor.Seed(4);
            Gpt network = new(30, Small with { RotaryScaling = recipe, LayerAttentions = [new LayerAttention(), new LayerAttention(5, 50) { RotaryScaling = recipe }], Details = new LayerDetails { QueryGrowth = new QueryGrowth(0.3f, 6) } }, modern: true);
            network.Build(Tensor.Zeros(1, 1));
            GenerationOptions options = new() { MaxTokens = 25, Temperature = 0 };
            foreach (int length in new[] { 1, 8, 12 }) {
                int[] prompt = [.. Enumerable.Range(3, length)];
                Assert.Equal(Generator.Generate(network, prompt, new Random(1), options with { UseCache = false }), Generator.Generate(network, prompt, new Random(1), options));
            }
            // The scores too, after the text grew and shrank across the limits.
            ModelReader cached = new(network), plain = new(network, useCache: false);
            List<int> text = [1, 2, 3, 4, 5];
            foreach (int length in new[] { 5, 6, 9, 10, 20, 21, 10, 9, 8, 15 }) {
                cached.Forget(Math.Min(length - 1, text.Count));
                text = [.. Enumerable.Range(0, length).Select(i => i % 7 + 1)];
                Check.Close(plain.Read(text, 1)[0], Tensor.FromArray(cached.Read(text, 1)[0], 30), 1e-4);
            }
        }
    }

    /// <summary>A layer uses its own recipe, that of the model, or none if it has a base of its own.</summary>
    [Fact]
    public void LayersCanHaveRecipesOfTheirOwn() {
        YarnScaling model = new(4) { OriginalLength = 8 };
        DynamicScaling own = new(2) { OriginalLength = 10 };
        TransformerOptions options = Small with { Layers = 4, RotaryScaling = model, LayerAttentions = [new LayerAttention(), new LayerAttention(RotaryBase: 50), new LayerAttention(RotaryBase: 50) { RotaryScaling = own }, new LayerAttention(Rotary: false)] };
        Gpt network = new(30, options, modern: true);
        Assert.True(network.KeepsCache(3, 10));
        Assert.False(network.KeepsCache(3, 11));
        Assert.True(new Gpt(30, options with { LayerAttentions = null }, modern: true).KeepsCache(3, 50));
        Assert.True(new Gpt(30, options with { LayerAttentions = null, RotaryScaling = own }).KeepsCache(3, 50));         // learned positions turn nothing
    }

    /// <summary>A recipe from another program can be registered, trained, and saved with the model.</summary>
    [Fact]
    public void OwnRecipesWorkEverywhere() {
        RotaryRecipes.Register("stopping", settings => settings.Real("every") is float every and >= 1 ? new StoppingScaling((int) every) { Size = settings.Factor ?? 1 } : null);
        Assert.Contains("stopping", RotaryRecipes.Names);
        RotaryScaling recipe = Read(new { rope_type = "stopping", every = 6, factor = 1.5 })!;
        Assert.Equal(new StoppingScaling(6) { Size = 1.5f }, recipe);
        Assert.Throws<NotSupportedException>(() => Read(new { rope_type = "stopping" }));

        Tensor.Seed(5);
        Gpt network = new(30, Small with { RotaryScaling = recipe }, modern: true);
        Tensor input = Tensor.Arange(14).Reshape(1, 14);
        network.Build(input);
        network.Forward(input).Square().Mean().Backward();
        Assert.All(network.Parameters(), parameter => Assert.Contains(parameter.Grad.ToArray(), value => value is not 0));
        string path = Path.GetTempFileName();
        try {
            ModelFile.Save(path, network);
            network.SetTraining(false);
            Assert.Equal(network.Forward(input).ToArray(), ModelFile.Load(path).Forward(input).ToArray());
        } finally {
            File.Delete(path);
        }
    }
}
