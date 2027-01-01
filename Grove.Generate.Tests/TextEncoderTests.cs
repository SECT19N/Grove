using System.Text.Json;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Generate.Tests;

/// <summary>Tests for loading published text encoders, with a tiny made-up one in the same file format.</summary>
public sealed class TextEncoderTests : IDisposable {
    private static readonly string[] Vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "cat", "dog", "##s", "rain", "sun", "the", "a", "."];
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private void Write(string name, object content) => File.WriteAllText(Path.Combine(folder, name), JsonSerializer.Serialize(content));

    private void WriteConfig(string type = "bert", string activation = "gelu") => Write("config.json", new {
        model_type = type, hidden_size = 8, num_attention_heads = 2, num_hidden_layers = 2, intermediate_size = 12, max_position_embeddings = 10, vocab_size = Vocabulary.Length, layer_norm_eps = 1e-12, hidden_act = activation, pad_token_id = 0
    });

    private void WritePooling(string mode) {
        Directory.CreateDirectory(Path.Combine(folder, "1_Pooling"));
        Write("modules.json", new[] { new { path = "", type = "sentence_transformers.models.Transformer" }, new { path = "1_Pooling", type = "sentence_transformers.models.Pooling" } });
        Write("1_Pooling/config.json", new Dictionary<string, object> { ["word_embedding_dimension"] = 8, [mode] = true });
    }

    private Dictionary<string, Tensor> WriteModel(string prefix = "") {
        WriteConfig();
        Write("tokenizer.json", new {
            added_tokens = Vocabulary[..4].Index().Select(entry => new { id = entry.Index, content = entry.Item, special = true }), normalizer = new { type = "BertNormalizer", lowercase = true }, pre_tokenizer = new { type = "BertPreTokenizer" },
            model = new { type = "WordPiece", unk_token = "[UNK]", continuing_subword_prefix = "##", vocab = Vocabulary.Index().ToDictionary(entry => entry.Item, entry => entry.Index) }
        });
        Tensor.Seed(5);
        Dictionary<string, Tensor> tensors = [];
        void Add(string name, params int[] shape) => tensors[name] = 0.5f * Tensor.Randn(shape);
        Add("embeddings.word_embeddings.weight", Vocabulary.Length, 8);
        Add("embeddings.position_embeddings.weight", 10, 8);
        Add("embeddings.token_type_embeddings.weight", 2, 8);
        Norm("embeddings.LayerNorm");
        Add("pooler.dense.weight", 8, 8);
        for (int layer = 0; layer < 2; layer++) {
            string start = $"encoder.layer.{layer}.";
            foreach ((string name, int outputs, int inputs) in new[] { ("attention.self.query", 8, 8), ("attention.self.key", 8, 8), ("attention.self.value", 8, 8), ("attention.output.dense", 8, 8), ("intermediate.dense", 12, 8), ("output.dense", 8, 12) }) {
                Add($"{start}{name}.weight", outputs, inputs);
                Add($"{start}{name}.bias", outputs);
            }
            Norm(start + "attention.output.LayerNorm");
            Norm(start + "output.LayerNorm");
        }
        Safetensors.Save(Path.Combine(folder, "model.safetensors"), tensors.ToDictionary(entry => prefix + entry.Key, entry => entry.Value));
        return tensors;

        void Norm(string name) {
            tensors[name + ".weight"] = Tensor.Rand(8) + 0.5f;
            Add(name + ".bias", 8);
        }
    }

    /// <summary>The published calculation for one text, written with plain loops.</summary>
    static double[][] Vectors(Dictionary<string, Tensor> tensors, int[] tokens) {
        const int Size = 8, Heads = 2, HeadSize = 4;
        double[][] x = [.. tokens.Select((token, time) => Enumerable.Range(0, Size).Select(i => At("embeddings.word_embeddings.weight", token, i) + At("embeddings.position_embeddings.weight", time, i) + At("embeddings.token_type_embeddings.weight", 0, i)).ToArray())];
        x = Norm(x, "embeddings.LayerNorm");
        for (int layer = 0; layer < 2; layer++) {
            string start = $"encoder.layer.{layer}.";
            double[][] queries = Dense(x, start + "attention.self.query"), keys = Dense(x, start + "attention.self.key"), values = Dense(x, start + "attention.self.value"), joined = [.. x.Select(_ => new double[Size])];
            for (int head = 0; head < Heads; head++) {
                for (int time = 0; time < x.Length; time++) {
                    double[] weights = [.. keys.Select(key => Math.Exp(Enumerable.Range(head * HeadSize, HeadSize).Sum(i => queries[time][i] * key[i]) / Math.Sqrt(HeadSize)))];
                    for (int i = head * HeadSize; i < (head + 1) * HeadSize; i++) {
                        joined[time][i] = weights.Select((weight, other) => weight * values[other][i]).Sum() / weights.Sum();
                    }
                }
            }
            x = Norm(Add(x, Dense(joined, start + "attention.output.dense")), start + "attention.output.LayerNorm");
            double[][] hidden = [.. Dense(x, start + "intermediate.dense").Select(row => row.Select(Gelu).ToArray())];
            x = Norm(Add(x, Dense(hidden, start + "output.dense")), start + "output.LayerNorm");
        }
        return x;

        double At(string name, int row, int column) => tensors[name].ToArray()[row * tensors[name].Size(1) + column];
        double[][] Dense(double[][] rows, string name) => [.. rows.Select(row => Enumerable.Range(0, tensors[name + ".bias"].Size(0)).Select(output => row.Select((value, input) => value * At(name + ".weight", output, input)).Sum() + tensors[name + ".bias"].ToArray()[output]).ToArray())];
        double[][] Norm(double[][] rows, string name) => [.. rows.Select(row => {
            double mean = row.Average(), spread = Math.Sqrt(row.Average(value => (value - mean) * (value - mean)));
            return row.Select((value, i) => (value - mean) / spread * tensors[name + ".weight"].ToArray()[i] + tensors[name + ".bias"].ToArray()[i]).ToArray();
        })];
        static double[][] Add(double[][] a, double[][] b) => [.. a.Zip(b, (c, d) => c.Zip(d, (e, f) => e + f).ToArray())];
        // The normal distribution, added up in small steps.
        static double Gelu(double value) => value * (0.5 + Enumerable.Range(0, 2000).Sum(step => Math.Exp(-Math.Pow(value * (step + 0.5) / 2000, 2) / 2)) * value / 2000 / Math.Sqrt(2 * Math.PI));
    }

    /// <summary>Vectors are those of the published formulas, whatever other texts are in the batch, for both ways to join them and both ways to name the weights.</summary>
    [Theory]
    [InlineData(TextPooling.Mean, ""), InlineData(TextPooling.First, "bert."), InlineData(TextPooling.Last, ""), InlineData(TextPooling.Max, "")]
    public void MatchesTheFormulas(TextPooling pooling, string prefix) {
        Dictionary<string, Tensor> tensors = WriteModel(prefix);
        WritePooling(pooling switch { TextPooling.Mean => "pooling_mode_mean_tokens", TextPooling.First => "pooling_mode_cls_token", TextPooling.Last => "pooling_mode_lasttoken", _ => "pooling_mode_max_tokens" });
        TextEncoder encoder = TextEncoder.Load(folder);
        Assert.Equal((pooling, false, 10), (encoder.Pooling, encoder.Normalizes, encoder.MaxLength));
        int[] tokens = encoder.Encode("The dogs.");
        Assert.Equal([2, 9, 5, 6, 11, 3], tokens);
        double[][] expected = Vectors(tensors, tokens);
        double[] joined = pooling is TextPooling.First ? expected[0] : pooling is TextPooling.Last ? expected[^1] : [.. Enumerable.Range(0, 8).Select(i => pooling is TextPooling.Max ? expected.Max(row => row[i]) : expected.Average(row => row[i]))];
        Tensor found = encoder.Embed(["a cat the cat the cat", "The dogs.", "sun"], batchSize: 2);
        Assert.Equal([3, 8], found.Shape);
        Check.Close([.. joined.Select(value => (float) value)], found.Slice(0, 1, 2), 1e-4);
        Assert.Equal(10, encoder.Encode(string.Join(' ', Enumerable.Repeat("sun", 50))).Length);
    }

    /// <summary>Without further files, vectors are averages of length 1. Packed weights change them only a little.</summary>
    [Fact]
    public void MakesUnitVectors() {
        WriteModel();
        string[] texts = ["the cat", "a dog", "rain"];
        Tensor vectors = TextEncoder.Load(folder).Embed(texts), similar = TextEncoder.Similarity(vectors, vectors);
        Check.Close([1, 1, 1], vectors.Square().Sum(1), 1e-4);
        Check.Close([1, 1, 1], Tensor.FromArray([similar.ToArray()[0], similar.ToArray()[4], similar.ToArray()[8]], 3), 1e-4);
        Check.Close(vectors.ToArray(), TextEncoder.Load(folder, NumberType.Int8).Embed(texts), 0.1);
    }

    /// <summary>Only the large matrices are packed, and everything else can still be trained.</summary>
    [Fact]
    public void PacksWhileLoading() {
        WriteModel();
        (string Name, Parameter Value)[] exact = [.. TextEncoder.Load(folder).Network.NamedParameters()], packed = [.. TextEncoder.Load(folder, NumberType.Int8).Network.NamedParameters()];
        Assert.Equal(exact.Select(weight => weight.Name), packed.Select(weight => weight.Name));
        Assert.All(packed, weight => Assert.Equal(weight.Value.Packed is null, weight.Value.IsTrainable));
        Assert.Contains(packed, weight => weight.Value.Packed is not null);
        foreach (((_, Parameter own), (_, Parameter other)) in packed.Zip(exact)) {
            Check.Close(other.Value.ToArray(), own.Value, own.Packed is null ? 0 : 0.05);
        }
        Dense later = new(3);
        later.Build(Tensor.Ones(1, 2));
        Assert.NotEqual(0, later.Parameters().First().Value.Abs().Sum().Item());             // later networks start with random weights again
    }

    /// <summary>The loaded network can be trained further as a classifier.</summary>
    [Fact]
    public void LearnsClasses() {
        WriteModel();
        TextEncoder encoder = TextEncoder.Load(folder);
        TextClassifier model = new(encoder.Network, 2, dropout: 0);
        Tensor tokens = encoder.Tokens(["the cat", "a dog", "rain", "the sun"]), classes = Check.Of([0, 0, 1, 1], 4);
        AdamW optimizer = new(0.01f);
        for (int step = 0; step < 60; step++) {
            model.ZeroGrad();
            Losses.CrossEntropy(model.Forward(tokens), classes).Backward();
            optimizer.Step(model.Parameters());
        }
        Assert.Equal(classes.ToArray(), model.Forward(tokens).Argmax(1).ToArray());
    }

    /// <summary>The instruction that the files call the usual one is used if nothing else is asked for.</summary>
    [Fact]
    public void UsesTheUsualPrompt() {
        WriteModel();
        float[] expected = TextEncoder.Load(folder).Embed(["the dog"]).ToArray();
        Write("config_sentence_transformers.json", new { prompts = new { front = "the ", none = "" }, default_prompt_name = "front" });
        TextEncoder encoder = TextEncoder.Load(folder);
        Assert.Equal(expected, encoder.Embed(["dog"]).ToArray());
        Assert.Equal(expected, encoder.Embed(["the dog"], prompt: "none").ToArray());
    }

    /// <summary>What cannot be calculated correctly is named instead of ignored.</summary>
    [Fact]
    public void RefusesUnknownSettings() {
        WriteModel();
        WritePooling("pooling_mode_weightedmean_tokens");
        Assert.Contains("weightedmean_tokens", Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);
        WritePooling("pooling_mode_mean_tokens");
        Write("config_sentence_transformers.json", new { default_prompt_name = "query" });
        Assert.Contains("query", Assert.Throws<InvalidDataException>(() => TextEncoder.Load(folder)).Message);
        Write("1_Pooling/config.json", new { pooling_mode_mean_tokens = true, include_prompt = false });
        Assert.Contains("include_prompt", Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);
        Write("modules.json", new[] { new { path = "", type = "sentence_transformers.models.Transformer" }, new { path = "1_Normalize", type = "sentence_transformers.models.Normalize" } });
        Assert.Contains("before there is one", Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);
        WriteConfig(type: "deberta");
        Assert.Contains("'deberta'", Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);
        WriteConfig(activation: "silu");
        Assert.Contains("hidden_act", Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);
    }

    /// <summary>A pooling step, a dense layer and the length 1, as Sentence Transformers stores them.</summary>
    private void WriteSteps() {
        WritePooling("pooling_mode_max_tokens");
        Write("modules.json", new[] { new { path = "", type = "x.Transformer" }, new { path = "1_Pooling", type = "x.Pooling" }, new { path = "2_Dense", type = "x.Dense" }, new { path = "3_Normalize", type = "x.Normalize" } });
        Directory.CreateDirectory(Path.Combine(folder, "2_Dense"));
        Write("2_Dense/config.json", new { in_features = 8, out_features = 5, bias = true, activation_function = "torch.nn.modules.activation.Tanh" });
        Safetensors.Save(Path.Combine(folder, "2_Dense", "model.safetensors"), new Dictionary<string, Tensor> { ["linear.weight"] = Tensor.Randn(5, 8), ["linear.bias"] = Tensor.Randn(5) });
    }

    static readonly (string, string)[] Pairs = [("cat", "the sun"), ("dog", "a rain ."), ("cats", "the sun"), ("dogs", "a rain ."), ("sun", "dogs . dogs"), ("rain", "a dog the")];

    static int[] Found(TextEncoder encoder) => [.. TextEncoder.Similarity(encoder.Embed([.. Pairs.Select(pair => pair.Item1)]), encoder.Embed([.. Pairs.Select(pair => pair.Item2)])).Argmax(-1).ToArray().Select(row => (int) row)];

    /// <summary>All parts are trained, also the dense layer after the network, and the saved model gives the same vectors.</summary>
    [Fact]
    public void LearnsPairsAndSavesThem() {
        WriteModel("bert.");
        WriteSteps();
        SavedCopy.Check(folder);
        TextEncoder encoder = TextEncoder.Load(folder);
        float[][] before = [.. encoder.Vectors.Parameters().Select(parameter => parameter.Value.ToArray())];
        List<EpochResult> epochs = encoder.Train(Pairs, new TrainingOptions { Epochs = 300, Schedule = (_, _) => 0.003 }, batchSize: 6, validation: Pairs);
        Assert.True(epochs[^1].TrainingLoss < 0.2 && epochs[^1].ValidationLoss < 0.2, $"{epochs[^1]}");
        Assert.False(encoder.Vectors.IsTraining);
        Assert.Equal(Pairs.Select(pair => pair.Item2), Found(encoder).Select(row => Pairs[row].Item2));
        Assert.All(encoder.Vectors.Steps[0].Parameters().Concat(encoder.Network.NamedParameters().Where(entry => entry.Name is "tokens").Select(entry => entry.Value)),
            parameter => Assert.DoesNotContain(before, values => values.SequenceEqual(parameter.Value.ToArray())));
        string[] texts = ["cats . the", "a"];
        Tensor vectors = encoder.Embed(texts);
        string target = Path.Combine(folder, "trained");
        encoder.Save(target);
        Assert.Equal(vectors.ToArray(), TextEncoder.Load(target).Embed(texts).ToArray());
        encoder.Save(folder);                                                     // in the place of the old one
        Assert.Equal(vectors.ToArray(), TextEncoder.Load(folder).Embed(texts).ToArray());
    }

    /// <summary>With adapters, only these learn. The saved model has them worked in, and the one in memory keeps them.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void AdaptersAreWorkedIntoTheSavedModel(bool learnLength) {
        WriteModel();
        TextEncoder encoder = TextEncoder.Load(folder);
        IReadOnlyList<string> adapted = Adapters.Add(encoder.Network, name => name.Contains("attention") || name.Contains("feedForward"), rank: 4, learnLength: learnLength);
        float[] tokens = encoder.Network.NamedParameters().First(entry => entry.Name is "tokens").Value.Value.ToArray();
        List<EpochResult> epochs = encoder.Train(Pairs, new TrainingOptions { Epochs = 60, Schedule = (_, _) => 0.005 }, batchSize: 6);
        Assert.True(epochs[^1].TrainingLoss < epochs[0].TrainingLoss / 2, $"{epochs[0].TrainingLoss} {epochs[^1].TrainingLoss}");
        Assert.Equal(tokens, encoder.Network.NamedParameters().First(entry => entry.Name is "tokens").Value.Value.ToArray());
        encoder.Save(Path.Combine(folder, "merged"));
        Assert.Equal(adapted.Count, encoder.Network.Adapters().Count());
        TextEncoder merged = TextEncoder.Load(Path.Combine(folder, "merged"));
        Assert.Empty(merged.Network.Adapters());
        Check.Close(encoder.Embed(["cats . the", "a"]).ToArray(), merged.Embed(["cats . the", "a"]), 1e-5);
    }

    /// <summary>A text that appears twice in a batch is no wrong answer to itself. The value is calculated by hand.</summary>
    [Fact]
    public void TheSameTextIsNeverAWrongAnswer() {
        Tensor first = Tensor.FromArray([1, 0, 0, 1, 1, 1], 3, 2), second = Tensor.FromArray([1, 0, 1, 0, 0, 1], 3, 2);
        float loss = new TextPairLoss(0.5f).Compute(new Dictionary<string, Tensor> { ["first"] = first, ["second"] = second },
            new Dictionary<string, Tensor> { ["first text"] = Tensor.Arange(3), ["second text"] = Tensor.FromArray([4, 4, 5], 3) }).Item();
        double expected = (-Math.Log(Math.Exp(2) / (Math.Exp(2) + 1)) - Math.Log(1 / (1 + Math.Exp(2))) - Math.Log(1.0 / 3)) / 3;
        Assert.Equal(expected, loss, 1e-5);
    }

    [Fact]
    public void WhatCannotBeSavedOrTrainedIsRefused() {
        WriteModel();
        TextEncoder packed = TextEncoder.Load(folder, NumberType.Int8);
        string target = Path.Combine(folder, "x");
        Assert.Contains("Adapters.Save", Assert.Throws<NotSupportedException>(() => packed.Save(target)).Message);
        Assert.False(Directory.Exists(target));
        Assert.Throws<ArgumentOutOfRangeException>(() => packed.Train([("a", "cat")]));
        Assert.Throws<ArgumentException>(() => packed.Train(Pairs, prompt: "query"));
    }
}
