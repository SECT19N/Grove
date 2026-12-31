using System.Text.Json;
using Grove.IO;
using Grove.Models;

namespace Grove.Generate.Tests;

/// <summary>Tests for models that read two texts together. The last layers of each family are tested in <see cref="EncoderFamilyTests"/>.</summary>
public sealed class TextScorerTests : IDisposable {
    const int Size = 8;
    private static readonly string[] Vocabulary = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "cat", "dog", "rain", "sun", "the", "a"];
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;
    private readonly Dictionary<string, Tensor> tensors = [];

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private void Write(string name, object content) => File.WriteAllText(Path.Combine(folder, name), JsonSerializer.Serialize(content));

    /// <summary>Writes a tiny BERT with random weights.</summary>
    private void WriteModel(int classes, string? problem = null, string type = "bert", bool hasRule = true) {
        Tensor.Seed(5);
        void Add(string name, params int[] shape) => tensors[name] = 0.5f * Tensor.Randn(shape);
        void Dense(string name, int outputs, int inputs) {
            Add(name + ".weight", outputs, inputs);
            Add(name + ".bias", outputs);
        }
        tensors.Clear();
        Add("bert.embeddings.word_embeddings.weight", Vocabulary.Length, Size);
        Add("bert.embeddings.position_embeddings.weight", 12, Size);
        Add("bert.embeddings.token_type_embeddings.weight", 2, Size);
        foreach (string name in new[] { "embeddings.LayerNorm", "encoder.layer.0.attention.output.LayerNorm", "encoder.layer.0.output.LayerNorm" }) {
            tensors[$"bert.{name}.weight"] = Tensor.Rand(Size) + 0.5f;
            Add($"bert.{name}.bias", Size);
        }
        foreach (string name in new[] { "attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense" }) {
            Dense("bert.encoder.layer.0." + name, Size, Size);
        }
        Dense("bert.encoder.layer.0.intermediate.dense", 12, Size);
        Dense("bert.encoder.layer.0.output.dense", Size, 12);
        Dense("bert.pooler.dense", Size, Size);
        Dense("classifier", classes, Size);
        Safetensors.Save(Path.Combine(folder, "model.safetensors"), tensors);
        Write("config.json", new { model_type = type, hidden_size = Size, num_attention_heads = 2, num_hidden_layers = 1, intermediate_size = 12, max_position_embeddings = 12, vocab_size = Vocabulary.Length, hidden_act = "gelu", pad_token_id = 0, problem_type = problem });
        Write("tokenizer.json", new {
            added_tokens = Vocabulary[..4].Index().Select(entry => new { id = entry.Index, content = entry.Item, special = true }), normalizer = new { type = "BertNormalizer", lowercase = true }, pre_tokenizer = new { type = "BertPreTokenizer" },
            post_processor = hasRule ? new { type = "BertProcessing", sep = new object[] { "[SEP]", 2 }, cls = new object[] { "[CLS]", 1 } } : null,
            model = new { type = "WordPiece", unk_token = "[UNK]", continuing_subword_prefix = "##", vocab = Vocabulary.Index().ToDictionary(entry => entry.Item, entry => entry.Index) }
        });
    }

    /// <summary>The model sees both texts, and knows which token belongs to which. Neither the other texts nor the size of a batch change a score.</summary>
    [Fact]
    public void ScoresPairs() {
        WriteModel(classes: 1);
        TextScorer scorer = TextScorer.Load(folder);
        Assert.Equal(["0"], scorer.Labels);
        string[] texts = ["the dog", "sun", "a cat the rain", "rain"];
        float[] scores = scorer.Score("the cat", texts);

        Bert network = Assert.IsType<Bert>(scorer.Network);
        float[] expected = [.. texts.Select(text => {
            int[] second = scorer.Tokenizer.Encode(text), tokens = [1, 8, 4, 2, .. second, 2], segments = [0, 0, 0, 0, .. second.Select(_ => 1), 1];
            double[] first = [.. network.Encode(Of(tokens), Of(segments)).ToArray()[..Size].Select(value => (double) value)];
            double[][] row = Formulas.Map(Formulas.Dense([first], tensors["bert.pooler.dense.weight"], tensors["bert.pooler.dense.bias"]), Math.Tanh);
            return (float) Formulas.Dense(row, tensors["classifier.weight"], tensors["classifier.bias"])[0][0];
        })];
        Check.Close(expected, Of(scores), 1e-5);
        Check.Close(expected, Of(scorer.Score("the cat", texts, batchSize: 1)), 1e-5);
        Assert.NotEqual(scorer.Score("the dog", ["the cat"])[0], scores[0]);
        Assert.Single(scorer.Score("the cat", [string.Join(' ', Enumerable.Repeat("rain", 100))]));
        Assert.Contains("Score", Assert.Throws<InvalidOperationException>(() => scorer.Classify(["cat"])).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => scorer.Score("cat", []));

        static Tensor Of<T>(T[] values) where T : struct => Tensor.FromArray([.. values.Select(value => Convert.ToSingle(value))], 1, values.Length);
    }

    /// <summary>The chances of a text add up to 1, unless several classes can be true at once.</summary>
    [Theory]
    [InlineData(null), InlineData("multi_label_classification")]
    public void SortsIntoClasses(string? problem) {
        WriteModel(classes: 3, problem);
        TextScorer scorer = TextScorer.Load(folder);
        Tensor alone = scorer.Classify(["the dog", "a cat the rain"]), pairs = scorer.Classify(["the dog", "sun"], ["a cat", "rain"]);
        Assert.Equal([2, 3], alone.Shape);
        Assert.NotEqual(alone.ToArray()[..3], pairs.ToArray()[..3]);
        Assert.All(alone.ToArray(), chance => Assert.InRange(chance, 0, 1));
        Assert.Equal(problem is null, alone.ToArray().Chunk(3).All(row => Math.Abs(row.Sum() - 1) < 1e-5));
        Assert.Contains("Classify", Assert.Throws<InvalidOperationException>(() => scorer.Score("cat", ["dog"])).Message);
        Assert.Throws<ArgumentException>(() => scorer.Classify(["cat"], ["dog", "sun"]));
    }

    /// <summary>What is missing or unknown is named.</summary>
    [Fact]
    public void RefusesOtherModels() {
        WriteModel(1, type: "mpnet");
        Assert.Contains("mpnet", Assert.Throws<NotSupportedException>(() => TextScorer.Load(folder)).Message);
        WriteModel(1, problem: "ranking");
        Assert.Contains("problem_type", Assert.Throws<NotSupportedException>(() => TextScorer.Load(folder)).Message);
        WriteModel(1, hasRule: false);
        Assert.Contains("two texts", Assert.Throws<NotSupportedException>(() => TextScorer.Load(folder).Score("cat", ["dog"])).Message);
        WriteModel(1);
        tensors.Remove("classifier.weight");
        Safetensors.Save(Path.Combine(folder, "model.safetensors"), tensors);
        Assert.Contains("classifier.weight", Assert.Throws<InvalidDataException>(() => TextScorer.Load(folder)).Message);
    }
}
