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
    First,

    /// <summary>The vector of the last token, which has seen all others in a language model.</summary>
    Last,

    /// <summary>The largest value of each feature.</summary>
    Max
}

/// <summary>A published text encoder, such as BERT, T5 or Qwen3-Embedding, with its tokenizer. It turns texts into vectors, and texts with a similar meaning get similar vectors.</summary>
/// <remarks>Use it to search by meaning, to find duplicates, and as a start for sorting texts. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="TextEncoder" /><para>In several languages:</para><code source="Grove.Examples.Tests/TextExamples.cs" region="TextEncoderLanguages" /><para>With an instruction for questions, and with shorter vectors:</para><code source="Grove.Examples.Tests/TextExamples.cs" region="TextEncoderPrompts" /></example>
public sealed class TextEncoder {
    private readonly int[] start, end;
    private readonly int padding;
    private readonly string? usualPrompt;
    private readonly Func<Tensor, Tensor>[] steps;

    private TextEncoder(TokenEncoder network, JsonTokenizer tokenizer, EncoderPlan plan, TextPooling pooling, Func<Tensor, Tensor>[] steps, bool normalizes, int maxLength, IReadOnlyDictionary<string, string> prompts, string? usualPrompt) {
        (start, end) = Around(tokenizer, plan);
        padding = plan.PaddingId;
        this.steps = steps;
        this.usualPrompt = usualPrompt;
        Prompts = prompts;
        Network = network;
        Tokenizer = tokenizer;
        Pooling = pooling;
        Normalizes = normalizes;
        MaxLength = maxLength;
    }

    /// <summary>Tokens before and after each text. Some files name only an end token, because the model has no start token.</summary>
    internal static (int[] Start, int[] End) Around(JsonTokenizer tokenizer, EncoderPlan plan)
        => tokenizer.StartIds.Count + tokenizer.EndIds.Count > 0 ? ([.. tokenizer.StartIds], [.. tokenizer.EndIds])
            : (plan.Around.Start is string first ? [tokenizer.SpecialId(first)] : [], plan.Around.End is string last ? [tokenizer.SpecialId(last)] : []);

    /// <summary>The network: a <see cref="Bert"/>, or a <see cref="Gpt"/> for models that were made from a language model.</summary>
    public TokenEncoder Network { get; }

    /// <summary>Its tokenizer.</summary>
    public JsonTokenizer Tokenizer { get; }

    /// <summary>How the vectors of all tokens become one.</summary>
    public TextPooling Pooling { get; }

    /// <summary>Whether all vectors get the length 1.</summary>
    public bool Normalizes { get; }

    /// <summary>Instructions that the model wants in front of some texts, by their name, such as "query". Empty if its files name none.</summary>
    public IReadOnlyDictionary<string, string> Prompts { get; }

    /// <summary>Most tokens per text. Longer texts lose their end.</summary>
    public int MaxLength { get; }

    /// <summary>Loads a model from a folder as on Hugging Face, with config.json, tokenizer.json and model.safetensors. The files of Sentence Transformers next to them tell how to make one vector per text. Without them, it is the average with length 1. The folders of these steps, such as 1_Pooling, are needed too.</summary>
    /// <param name="folder">Folder with the files. Models of the types bert, roberta, xlm-roberta, mpnet, distilbert, modernbert, electra, albert, t5, deberta-v2, nomic_bert and gte are supported. So are the types of <see cref="LanguageModel"/>, such as qwen3, if the files tell how to make one vector per text.</param>
    /// <param name="type">Number type for the weights, or null for 32-bit floats. Keep these if you want to train the model.</param>
    /// <param name="scaling">Recipe to stretch the positions with, instead of that of the file, or null. With it, a model can read longer texts than it was made for.</param>
    /// <param name="maxLength">Longest text, or null for what the recipe or the file says.</param>
    /// <returns>The model.</returns>
    public static TextEncoder Load(string folder, NumberType? type = null, RotaryScaling? scaling = null, int? maxLength = null) {
        string configPath = Path.Combine(folder, "config.json");
        using JsonDocument config = LanguageModel.Read(configPath);
        ModelSettings settings = new(config.RootElement, configPath);
        EncoderPlan plan = settings.Choose(EncoderFamilies.All)(settings);
        settings.Refuse(plan.Decoder is not null && !File.Exists(Path.Combine(folder, "modules.json")), "to write texts. To use a language model for vectors, its files must tell how (modules.json)");
        settings.Check();
        plan = plan with { Options = RotaryRecipes.Stretch(plan.Options, plan.IsRotary, scaling, maxLength) };
        TokenEncoder network = CreateNetwork(plan, LanguageModel.Tensors(folder), folder, type);
        int longest = plan.Options.MaxLength;
        (TextPooling pooling, Func<Tensor, Tensor>[] steps, bool normalizes) = ReadSteps(folder);
        string sentences = Path.Combine(folder, "sentence_bert_config.json");
        if (File.Exists(sentences)) {
            using JsonDocument own = LanguageModel.Read(sentences);
            if (own.RootElement.TryGetProperty("max_seq_length", out JsonElement length) && length.ValueKind is JsonValueKind.Number) {
                longest = scaling is null && maxLength is null ? Math.Min(longest, length.GetInt32()) : longest;          // a stretched model is meant for longer texts
            }
        }
        (Dictionary<string, string> prompts, string? usual) = ReadPrompts(folder);
        return new TextEncoder(network, JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json")), plan, pooling, steps, normalizes, longest, prompts, usual);
    }

    /// <summary>Creates the network of a family and fills it with the published weights.</summary>
    internal static TokenEncoder CreateNetwork(EncoderPlan plan, Dictionary<string, WeightSource> tensors, string folder, NumberType? type) {
        TokenEncoder network = Compression.CreateEmpty(type, name => name.EndsWith("Weights", StringComparison.Ordinal) || name.EndsWith(".weights", StringComparison.Ordinal) || name is "tokens", () => {
            TokenEncoder created = plan.CreateNetwork();
            created.Build(Tensor.Arange(2).Reshape(1, 2));                // two different tokens, because a text of nothing but padding has no meaning
            return created;
        });
        WeightMap.Load(plan.Prepare?.Invoke(tensors) ?? tensors, network, plan.Rename, folder, outputsFirst: true);
        network.SetTraining(false);
        return network;
    }

    /// <summary>Reads the instructions, and the name of the one that is used if nothing else is asked for.</summary>
    static (Dictionary<string, string>, string? Usual) ReadPrompts(string folder) {
        string path = Path.Combine(folder, "config_sentence_transformers.json");
        if (!File.Exists(path)) {
            return ([], null);
        }
        using JsonDocument own = LanguageModel.Read(path);
        Dictionary<string, string> prompts = own.RootElement.TryGetProperty("prompts", out JsonElement all) && all.ValueKind is JsonValueKind.Object
            ? all.EnumerateObject().Where(entry => entry.Value.ValueKind is JsonValueKind.String).ToDictionary(entry => entry.Name, entry => entry.Value.GetString()!) : [];
        string? usual = own.RootElement.TryGetProperty("default_prompt_name", out JsonElement name) && name.ValueKind is JsonValueKind.String ? name.GetString() : null;
        return usual is null || prompts.ContainsKey(usual) ? (prompts, usual) : throw new InvalidDataException($"{path} uses the instruction '{usual}', but does not hold it.");
    }

    /// <summary>Sentence Transformers lists the steps after the network in modules.json. The first one makes one vector per text, and the others change it.</summary>
    static (TextPooling, Func<Tensor, Tensor>[] Steps, bool Normalizes) ReadSteps(string folder) {
        string path = Path.Combine(folder, "modules.json");
        if (!File.Exists(path)) {
            return (TextPooling.Mean, [Unit], true);
        }
        TextPooling? pooling = null;
        List<Func<Tensor, Tensor>> changes = [];
        bool normalizes = false;
        using JsonDocument steps = LanguageModel.Read(path);
        foreach (JsonElement step in steps.RootElement.EnumerateArray()) {
            string kind = step.GetProperty("type").GetString()!.Split('.')[^1];
            string own = Path.Combine(folder, Path.GetFileName(step.TryGetProperty("path", out JsonElement place) ? place.GetString() ?? "" : ""));
            if (kind is "Dense" or "Normalize" && pooling is null) {
                throw new NotSupportedException($"{path} changes the vectors before there is one per text, which Grove cannot do.");
            }
            switch (kind) {
                case "Transformer":
                    break;
                case "Normalize":
                    changes.Add(Unit);
                    normalizes = true;
                    break;
                case "Pooling" when pooling is null:
                    pooling = ReadPooling(Path.Combine(own, "config.json"));
                    break;
                case "Dense":
                    changes.Add(ReadDense(own));
                    normalizes = false;
                    break;
                default:
                    throw new NotSupportedException($"{path} has a step of the kind '{kind}', which Grove cannot do.");
            }
        }
        return (pooling ?? throw new NotSupportedException($"{path} does not tell how to make one vector per text."), [.. changes], normalizes);
    }

    static TextPooling ReadPooling(string path) {
        using JsonDocument own = LanguageModel.Read(path);
        if (own.RootElement.TryGetProperty("include_prompt", out JsonElement includes) && includes.ValueKind is JsonValueKind.False) {
            throw new NotSupportedException($"{path} leaves the instruction out of the vector (include_prompt), which Grove cannot do.");
        }
        string[] chosen = [.. own.RootElement.EnumerateObject().Where(entry => entry.Name.StartsWith("pooling_mode_", StringComparison.Ordinal) && entry.Value.ValueKind is JsonValueKind.True).Select(entry => entry.Name)];
        return chosen switch {
            ["pooling_mode_mean_tokens"] => TextPooling.Mean, ["pooling_mode_cls_token"] => TextPooling.First, ["pooling_mode_lasttoken"] => TextPooling.Last, ["pooling_mode_max_tokens"] => TextPooling.Max,
            _ => throw new NotSupportedException($"{path} makes one vector per text with '{string.Join(" and ", chosen)}'. Supported is one of pooling_mode_mean_tokens, pooling_mode_cls_token, pooling_mode_lasttoken and pooling_mode_max_tokens.")
        };
    }

    /// <summary>Reads a dense layer that changes the finished vector, often to another size.</summary>
    static Func<Tensor, Tensor> ReadDense(string folder) {
        string path = Path.Combine(folder, "config.json");
        using JsonDocument own = LanguageModel.Read(path);
        string activation = own.RootElement.TryGetProperty("activation_function", out JsonElement name) ? name.GetString() ?? "" : "";
        Func<Tensor, Tensor> function = activation.Split('.')[^1] switch {
            "Identity" => values => values, "Tanh" => values => values.Tanh(), "ReLU" => Activations.Relu, "GELU" => Activations.Gelu,
            _ => throw new NotSupportedException($"{path} uses the activation '{activation}', which Grove cannot do.")
        };
        Func<Tensor, Tensor> dense = CreateDense(LanguageModel.Tensors(folder), "linear", folder);
        return vectors => function(dense(vectors));
    }

    /// <summary>A dense layer with published weights, with or without offsets.</summary>
    internal static Func<Tensor, Tensor> CreateDense(Dictionary<string, WeightSource> tensors, string name, string folder) {
        if (!tensors.TryGetValue(name + ".weight", out WeightSource? weights) || weights.Shape is not [_, _]) {
            throw new InvalidDataException($"{folder} has no weights for a dense layer that the model needs ({name}.weight).");
        }
        Tensor turned = weights.Read().T;
        Tensor? offset = tensors.TryGetValue(name + ".bias", out WeightSource? bias) ? bias.Read() : null;
        return vectors => offset is null ? vectors.MatMul(turned) : vectors.MatMul(turned) + offset;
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
    /// <param name="prompt">Name of one of the <see cref="Prompts"/> to put in front of every text, such as "query" for questions. Null takes the usual one of the model, if it has one.</param>
    /// <param name="size">Keep only this many numbers of each vector, or null for all. Only for models that were trained for it, such as Qwen3-Embedding. Their first numbers say the most.</param>
    /// <returns>Vectors shaped [texts, features], in the order of the texts.</returns>
    public Tensor Embed(IReadOnlyList<string> texts, int batchSize = 32, string? prompt = null, int? size = null) {
        ArgumentOutOfRangeException.ThrowIfZero(texts.Count);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        string front = "";
        if ((prompt ?? usualPrompt) is string name && !Prompts.TryGetValue(name, out front!)) {
            throw new ArgumentException($"The model has no instruction '{name}'. {(Prompts.Count is 0 ? "Its files name none." : $"It has {string.Join(", ", Prompts.Keys)}.")}", nameof(prompt));
        }
        bool wasTraining = Network.IsTraining;
        Network.SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            int[][] tokens = [.. texts.Select(text => Encode(front + text))];
            // Texts of about the same length go together, so little time is spent on padding.
            int[] order = [.. Enumerable.Range(0, texts.Count).OrderBy(text => tokens[text].Length)];
            float[] vectors = [];
            foreach (int[] batch in order.Chunk(batchSize)) {
                TokenBatch input = TextBatches.Pad([.. batch.Select(text => tokens[text])], padding);
                // The mask is given, because some models fill up with the token that also ends a text.
                Tensor pooled = steps.Aggregate(Pool(Pooling, Network.Encode(input.Tokens, mask: input.Mask), input.Mask), (current, step) => step(current));
                int count = pooled.Size(1);
                if (size is int kept) {
                    if (kept < 1 || kept > count) {
                        throw new ArgumentOutOfRangeException(nameof(size), $"The vectors of this model have {count} numbers, so {kept} cannot be kept.");
                    }
                    pooled = pooled.Slice(1, 0, kept);
                    pooled = Normalizes ? Unit(pooled) : pooled;
                    count = kept;
                }
                float[] values = pooled.ToArray();
                if (vectors.Length is 0) {
                    vectors = new float[texts.Count * count];
                }
                foreach ((int row, int text) in batch.Index()) {
                    values.AsSpan(row * count, count).CopyTo(vectors.AsSpan(text * count));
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
    public static Tensor Similarity(Tensor first, Tensor second) => Unit(first).MatMul(Unit(second).T);

    /// <summary>Gives each vector the length 1.</summary>
    static Tensor Unit(Tensor vectors) => vectors / (vectors.Square().Sum(-1, keepDim: true).Sqrt() + 1e-12f);

    /// <summary>Makes one vector per text from those of its tokens.</summary>
    internal static Tensor Pool(TextPooling pooling, Tensor hidden, Tensor mask) => pooling switch {
        TextPooling.First => hidden.Slice(1, 0, 1).Squeeze(1),
        TextPooling.Last => hidden.Gather(1, (mask.Sum(1) - 1f).Reshape(hidden.Size(0), 1, 1).Expand(hidden.Size(0), 1, hidden.Size(2))).Squeeze(1),
        TextPooling.Max => Tensor.Where(mask.Unsqueeze(-1), hidden, Tensor.Full(float.NegativeInfinity, 1)).Max(1),
        _ => Bridges.MaskedMeanOverTime(hidden, mask)
    };
}
