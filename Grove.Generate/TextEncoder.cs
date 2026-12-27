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

/// <summary>A published BERT with its tokenizer. It turns texts into vectors, and texts with a similar meaning get similar vectors.</summary>
/// <remarks>Use it to search by meaning, to find duplicates, and as a start for sorting texts. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="TextEncoder" /></example>
public sealed class TextEncoder {
    const string Start = "[CLS]", End = "[SEP]", Padding = "[PAD]";

    private TextEncoder(Bert network, JsonTokenizer tokenizer, TextPooling pooling, bool normalizes, int maxLength) {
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
    /// <param name="folder">Folder with the files. Models of the type bert are supported, such as all-MiniLM-L6-v2.</param>
    /// <param name="type">Number type for the weights, or null for 32-bit floats. Keep these if you want to train the model.</param>
    /// <returns>The model.</returns>
    public static TextEncoder Load(string folder, NumberType? type = null) {
        string configPath = Path.Combine(folder, "config.json");
        using JsonDocument config = LanguageModel.Read(configPath);
        (Bert network, int longest) = CreateNetwork(config.RootElement, configPath);
        network.Build(Tensor.Arange(2).Reshape(1, 2));                    // two different tokens, because a text of nothing but padding has no meaning
        if (type is not null) {
            network.Quantize(name => name.EndsWith("Weights", StringComparison.Ordinal) || name.EndsWith(".weights", StringComparison.Ordinal) || name is "tokens" ? type.Value : NumberType.Float32);
        }
        WeightMap.Load(LanguageModel.Tensors(folder), network, WeightMap.Rules(
            ("^bert\\.", ""), ("^(pooler|cls)\\.", null), ("position_ids$", null), ("LayerNorm\\.(weight|gamma)$", "LayerNorm.scale"), ("LayerNorm\\.(bias|beta)$", "LayerNorm.shift"),
            ("^embeddings\\.word_embeddings\\.weight$", "tokens"), ("^embeddings\\.token_type_embeddings\\.weight$", "segments"), ("^embeddings\\.position_embeddings\\.weight$", "positions.table"), ("^embeddings\\.LayerNorm", "norm"),
            ("^encoder\\.layer\\.", "layer"), ("\\.attention\\.output\\.LayerNorm", ".attentionNorm"), ("\\.output\\.LayerNorm", ".feedForwardNorm"),
            ("\\.attention\\.self\\.(query|key|value)\\.", ".attention.$1_"), ("\\.attention\\.output\\.dense\\.", ".attention.output_"), ("_weight$", "Weights"), ("_bias$", "Bias"),
            ("\\.intermediate\\.dense\\.", ".feedForward.layers.0."), ("\\.output\\.dense\\.", ".feedForward.layers.1."), ("\\.weight$", ".weights")), folder, outputsFirst: true);
        (TextPooling pooling, bool normalizes) = ReadPooling(folder);
        string sentences = Path.Combine(folder, "sentence_bert_config.json");
        if (File.Exists(sentences)) {
            using JsonDocument own = LanguageModel.Read(sentences);
            if (own.RootElement.TryGetProperty("max_seq_length", out JsonElement length) && length.ValueKind is JsonValueKind.Number) {
                longest = Math.Min(longest, length.GetInt32());
            }
        }
        network.SetTraining(false);
        return new TextEncoder(network, JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json")), pooling, normalizes, longest);
    }

    static (Bert Network, int Longest) CreateNetwork(JsonElement config, string source) {
        string type = Text("model_type") ?? "";
        if (type is not "bert") {
            throw new NotSupportedException($"{source} describes a model of the type '{type}'. Only bert is supported.");
        }
        if (Text("position_embedding_type") is not (null or "absolute")) {
            throw new NotSupportedException($"{source} asks for positions of the kind '{Text("position_embedding_type")}' (position_embedding_type), which Grove cannot do.");
        }
        if (Text("hidden_act") is not (null or "gelu")) {
            throw new NotSupportedException($"{source} asks for the activation '{Text("hidden_act")}' (hidden_act). Only gelu is supported.");
        }
        int longest = Number("max_position_embeddings");
        return (new Bert(Number("vocab_size"), new TransformerOptions {
            Features = Number("hidden_size"), Heads = Number("num_attention_heads"), Layers = Number("num_hidden_layers"), HiddenSize = Number("intermediate_size"), MaxLength = longest, NormsLast = true,
            Dropout = config.TryGetProperty("hidden_dropout_prob", out JsonElement dropout) ? dropout.GetSingle() : 0, NormEpsilon = config.TryGetProperty("layer_norm_eps", out JsonElement epsilon) ? epsilon.GetSingle() : 1e-12f
        }, config.TryGetProperty("pad_token_id", out JsonElement padding) && padding.ValueKind is JsonValueKind.Number ? padding.GetInt32() : 0), longest);

        string? Text(string setting) => config.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.String ? value.GetString() : null;
        int Number(string setting) => config.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.Number && value.TryGetInt32(out int number) && number > 0 ? number
            : throw new InvalidDataException($"{source} has no valid '{setting}'.");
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
    public int[] Encode(string text) => [Tokenizer.SpecialId(Start), .. Tokenizer.Encode(text).Take(MaxLength - 2), Tokenizer.SpecialId(End)];

    /// <summary>Turns texts into one tensor of token ids, for example to train a <see cref="TextClassifier"/> with <see cref="Network"/>.</summary>
    /// <param name="texts">The texts.</param>
    /// <returns>Ids shaped [texts, time], filled up with padding.</returns>
    public Tensor Tokens(IReadOnlyList<string> texts) => TextBatches.Pad([.. texts.Select(Encode)], Tokenizer.SpecialId(Padding)).Tokens;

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
                TokenBatch input = TextBatches.Pad([.. batch.Select(text => tokens[text])], Tokenizer.SpecialId(Padding));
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
