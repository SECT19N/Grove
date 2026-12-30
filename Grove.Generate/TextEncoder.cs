using System.Text.Json;
using Grove.Core;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate;

/// <summary>How the vectors of all tokens become one vector for the text.</summary>
public enum TextPooling {
    /// <summary>The average of all tokens.</summary>
    Mean,

    /// <summary>The vector of the start token, which some models train for this.</summary>
    First
}

/// <summary>A published text encoder, such as BERT or RoBERTa, with its tokenizer. It turns texts into vectors, and texts with a similar meaning get similar vectors.</summary>
/// <remarks>Use it to search by meaning, to find duplicates, and as a start for sorting texts. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="TextEncoder" /><para>In several languages:</para><code source="Grove.Examples.Tests/TextExamples.cs" region="TextEncoderLanguages" /></example>
public sealed class TextEncoder {
    private readonly int[] start, end;
    private readonly int padding;

    private TextEncoder(Bert network, JsonTokenizer tokenizer, EncoderPlan plan, TextPooling pooling, bool normalizes, int maxLength) {
        start = tokenizer.StartIds.Count > 0 ? [.. tokenizer.StartIds] : [tokenizer.SpecialId(plan.Around.Start)];
        end = tokenizer.EndIds.Count > 0 ? [.. tokenizer.EndIds] : [tokenizer.SpecialId(plan.Around.End)];
        padding = plan.PaddingId;
        Network = network;
        Tokenizer = tokenizer;
        Pooling = pooling;
        Normalizes = normalizes;
        MaxLength = maxLength;
    }

    /// <summary>The network.</summary>
    public Bert Network { get; }

    /// <summary>Its tokenizer.</summary>
    public JsonTokenizer Tokenizer { get; }

    /// <summary>How the vectors of all tokens become one.</summary>
    public TextPooling Pooling { get; }

    /// <summary>Whether all vectors get the length 1.</summary>
    public bool Normalizes { get; }

    /// <summary>Most tokens per text. Longer texts lose their end.</summary>
    public int MaxLength { get; }

    /// <summary>Loads a model from a folder as on Hugging Face, with config.json, tokenizer.json and model.safetensors. The files of Sentence Transformers next to them tell how to make one vector per text. Without them, it is the average with length 1.</summary>
    /// <param name="folder">Folder with the files. Models of the types bert, roberta, xlm-roberta, mpnet, distilbert and modernbert are supported.</param>
    /// <param name="type">Number type for the weights, or null for 32-bit floats. Keep these if you want to train the model.</param>
    /// <returns>The model.</returns>
    public static TextEncoder Load(string folder, NumberType? type = null) {
        string configPath = Path.Combine(folder, "config.json");
        using JsonDocument config = LanguageModel.Read(configPath);
        ModelSettings settings = new(config.RootElement, configPath);
        EncoderPlan plan = settings.Choose(EncoderFamilies.All)(settings);
        settings.Check();
        Bert network = new(plan.VocabularySize, plan.Options, plan.PaddingId);
        int longest = plan.Options.MaxLength;
        network.Build(Tensor.Arange(2).Reshape(1, 2));                    // two different tokens, because a text of nothing but padding has no meaning
        if (type is not null) {
            network.Quantize(name => name.EndsWith("Weights", StringComparison.Ordinal) || name.EndsWith(".weights", StringComparison.Ordinal) || name is "tokens" ? type.Value : NumberType.Float32);
        }
        Dictionary<string, WeightSource> tensors = LanguageModel.Tensors(folder);
        WeightMap.Load(plan.Prepare?.Invoke(tensors) ?? tensors, network, plan.Rename, folder, outputsFirst: true);
        (TextPooling pooling, bool normalizes) = ReadPooling(folder);
        string sentences = Path.Combine(folder, "sentence_bert_config.json");
        if (File.Exists(sentences)) {
            using JsonDocument own = LanguageModel.Read(sentences);
            if (own.RootElement.TryGetProperty("max_seq_length", out JsonElement length) && length.ValueKind is JsonValueKind.Number) {
                longest = Math.Min(longest, length.GetInt32());
            }
        }
        network.SetTraining(false);
        return new TextEncoder(network, JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json")), plan, pooling, normalizes, longest);
    }

    /// <summary>Sentence Transformers lists the steps after the network in modules.json.</summary>
    static (TextPooling, bool Normalizes) ReadPooling(string folder) {
        string path = Path.Combine(folder, "modules.json");
        if (!File.Exists(path)) {
            return (TextPooling.Mean, true);
        }
        TextPooling pooling = TextPooling.Mean;
        bool normalizes = false;
        using JsonDocument steps = LanguageModel.Read(path);
        foreach (JsonElement step in steps.RootElement.EnumerateArray()) {
            string kind = step.GetProperty("type").GetString()!.Split('.')[^1];
            switch (kind) {
                case "Transformer":
                    break;
                case "Normalize":
                    normalizes = true;
                    break;
                case "Pooling":
                    using (JsonDocument own = LanguageModel.Read(Path.Combine(folder, Path.GetFileName(step.GetProperty("path").GetString()!), "config.json"))) {
                        string[] chosen = [.. own.RootElement.EnumerateObject().Where(entry => entry.Name.StartsWith("pooling_mode_", StringComparison.Ordinal) && entry.Value.ValueKind is JsonValueKind.True).Select(entry => entry.Name)];
                        pooling = chosen switch {
                            ["pooling_mode_mean_tokens"] => TextPooling.Mean, ["pooling_mode_cls_token"] => TextPooling.First,
                            _ => throw new NotSupportedException($"{folder} makes one vector per text with {string.Join(" and ", chosen)}. Supported are pooling_mode_mean_tokens and pooling_mode_cls_token.")
                        };
                    }
                    break;
                default:
                    throw new NotSupportedException($"{path} has a step of the kind '{kind}', which Grove cannot do.");
            }
        }
        return (pooling, normalizes);
    }

    /// <summary>Turns a text into token ids, with the start and end tokens that the model expects.</summary>
    /// <param name="text">The text.</param>
    /// <returns>At most <see cref="MaxLength"/> ids.</returns>
    public int[] Encode(string text) => [.. start, .. Tokenizer.Encode(text).Take(MaxLength - start.Length - end.Length), .. end];

    /// <summary>Turns texts into one tensor of token ids, for example to train a <see cref="TextClassifier"/> with <see cref="Network"/>.</summary>
    /// <param name="texts">The texts.</param>
    /// <returns>Ids shaped [texts, time], filled up with padding.</returns>
    public Tensor Tokens(IReadOnlyList<string> texts) => TextBatches.Pad([.. texts.Select(Encode)], padding).Tokens;

    /// <summary>Finds a vector for each text.</summary>
    /// <param name="texts">The texts.</param>
    /// <param name="batchSize">Texts at a time.</param>
    /// <returns>Vectors shaped [texts, features], in the order of the texts.</returns>
    public Tensor Embed(IReadOnlyList<string> texts, int batchSize = 32) {
        ArgumentOutOfRangeException.ThrowIfZero(texts.Count);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        bool wasTraining = Network.IsTraining;
        Network.SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            int[][] tokens = [.. texts.Select(Encode)];
            // Texts of about the same length go together, so little time is spent on padding.
            int[] order = [.. Enumerable.Range(0, texts.Count).OrderBy(text => tokens[text].Length)];
            float[] vectors = [];
            foreach (int[] batch in order.Chunk(batchSize)) {
                TokenBatch input = TextBatches.Pad([.. batch.Select(text => tokens[text])], padding);
                Tensor hidden = Network.Encode(input.Tokens);
                Tensor pooled = Pooling is TextPooling.First ? hidden.Slice(1, 0, 1).Squeeze(1) : Bridges.MaskedMeanOverTime(hidden, input.Mask);
                if (Normalizes) {
                    pooled = pooled / (pooled.Square().Sum(-1, keepDim: true).Sqrt() + 1e-12f);
                }
                float[] values = pooled.ToArray();
                int size = pooled.Size(1);
                if (vectors.Length is 0) {
                    vectors = new float[texts.Count * size];
                }
                foreach ((int row, int text) in batch.Index()) {
                    values.AsSpan(row * size, size).CopyTo(vectors.AsSpan(text * size));
                }
            }
            return Tensor.FromArray(vectors, texts.Count, vectors.Length / texts.Count);
        } finally {
            Network.SetTraining(wasTraining);
        }
    }

    /// <summary>Compares vectors by their direction.</summary>
    /// <param name="first">Vectors shaped [n, features].</param>
    /// <param name="second">Vectors shaped [m, features].</param>
    /// <returns>Values shaped [n, m]. 1 means the same direction, and 0 means nothing in common.</returns>
    public static Tensor Similarity(Tensor first, Tensor second) {
        return Unit(first).MatMul(Unit(second).T);

        static Tensor Unit(Tensor vectors) => vectors / (vectors.Square().Sum(-1, keepDim: true).Sqrt() + 1e-12f);
    }
}
