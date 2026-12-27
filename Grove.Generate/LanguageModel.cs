using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Grove.Core;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate;

/// <summary>A published language model with its tokenizer, ready to write or to be trained further.</summary>
/// <remarks>
/// <para>Use it to chat or to write with a published model on your own computer. It also is the starting point for teaching one new facts with <c>Adapters</c>.</para>
/// <para>It reads models built like Llama: Llama, SmolLM2, Qwen 2 and 2.5, and Mistral. They lie in a folder with config.json, tokenizer.json and safetensors files, as on Hugging Face. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="LanguageModel" /></example>
public sealed partial class LanguageModel {
    private LanguageModel(Gpt network, JsonTokenizer tokenizer, ChatTemplate? chat, int[] stopTokens) {
        Network = network;
        Tokenizer = tokenizer;
        Chat = chat;
        StopTokens = stopTokens;
    }

    /// <summary>The network. Train it like any other.</summary>
    public Gpt Network { get; }

    /// <summary>Turns text into tokens.</summary>
    public JsonTokenizer Tokenizer { get; }

    /// <summary>Writes conversations the way the model knows them, or null if its tokenizer has no known marks for messages.</summary>
    public ChatTemplate? Chat { get; }

    /// <summary>Tokens after which the model has nothing more to say.</summary>
    public IReadOnlyList<int> StopTokens { get; }

    /// <summary>Loads a model.</summary>
    /// <param name="folder">Folder with config.json, tokenizer.json and one or several safetensors files.</param>
    /// <param name="type">Number type to keep the weights in, or null for 32-bit floats. Smaller types save memory, and only the parts around them can still be trained, for example with LoRA.</param>
    /// <returns>The model.</returns>
    public static LanguageModel Load(string folder, NumberType? type = null) {
        string configPath = Path.Combine(folder, "config.json");
        using JsonDocument config = Read(configPath);
        Gpt network = CreateNetwork(config.RootElement, configPath);
        // Weights are created only to be replaced. One token is enough for that. They are packed first, so the real ones are packed one by one as they arrive.
        network.Build(Tensor.Zeros(1, 1));
        Pack(network, type);
        WeightMap.Load(Tensors(folder), network, WeightMap.Rules(
            ("rotary_emb\\.inv_freq$", null), ("^lm_head\\.weight$", network.HasSeparateOutput ? "output" : null),
            ("^model\\.embed_tokens\\.weight$", "tokens"), ("^model\\.norm\\.weight$", "norm.scale"), ("^model\\.layers\\.", "layer"),
            ("\\.input_layernorm\\.weight$", ".attentionNorm.scale"), ("\\.post_attention_layernorm\\.weight$", ".feedForwardNorm.scale"),
            ("\\.self_attn\\.q_norm\\.weight$", ".attention.queryNorm.scale"), ("\\.self_attn\\.k_norm\\.weight$", ".attention.keyNorm.scale"),
            ("\\.self_attn\\.q_proj\\.", ".attention.query_"), ("\\.self_attn\\.k_proj\\.", ".attention.key_"), ("\\.self_attn\\.v_proj\\.", ".attention.value_"), ("\\.self_attn\\.o_proj\\.", ".attention.output_"),
            ("\\.mlp\\.gate_proj\\.", ".feedForward.input_"), ("\\.mlp\\.up_proj\\.", ".feedForward.gate_"), ("\\.mlp\\.down_proj\\.", ".feedForward.output_"),
            ("_weight$", "Weights"), ("_bias$", "Bias")), folder, outputsFirst: true);
        JsonTokenizer tokenizer = JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json"));
        // The template is a small program. Only the usual instructions are of interest, and they stand in it as plain text.
        string settings = Path.Combine(folder, "tokenizer_config.json");
        using JsonDocument? json = File.Exists(settings) ? Read(settings) : null;
        return Create(network, tokenizer, json is not null && json.RootElement.TryGetProperty("chat_template", out JsonElement template) && template.ValueKind is JsonValueKind.String ? template.GetString() : null,
                      Stops(folder, config.RootElement));
    }

    /// <summary>Loads a model from a GGUF file, the format of llama.cpp. It holds the settings, the tokenizer and the weights.</summary>
    /// <param name="path">File to read. Llama, SmolLM2, Qwen 2, 2.5 and 3 are supported.</param>
    /// <param name="type">Number type for the weights, or null for 32-bit floats. The packed numbers of the file are unpacked first, so packing them again loses a little.</param>
    /// <returns>The model.</returns>
    public static LanguageModel LoadGguf(string path, NumberType? type = null) {
        using GgufFile file = new(path);
        IReadOnlyDictionary<string, object> settings = file.Metadata;
        string kind = settings.GetValueOrDefault("general.architecture") as string ?? "";
        if (kind is not ("llama" or "qwen2" or "qwen3")) {
            throw new NotSupportedException($"{path} holds a model of the type '{kind}'. Supported are llama, qwen2 and qwen3.");
        }
        if (!file.Tensors.TryGetValue("token_embd.weight", out GgufTensor? table)) {
            throw new InvalidDataException($"{path} has no table of tokens.");
        }
        bool isTied = !file.Tensors.ContainsKey("output.weight");
        // The same settings as in a config.json, so there is one place that knows what is supported.
        JsonObject config = new() {
            ["model_type"] = kind, ["vocab_size"] = table.Shape[0], ["tie_word_embeddings"] = isTied, ["hidden_size"] = Of("embedding_length"), ["num_attention_heads"] = Of("attention.head_count"),
            ["num_key_value_heads"] = Of("attention.head_count_kv"), ["num_hidden_layers"] = Of("block_count"), ["intermediate_size"] = Of("feed_forward_length"), ["max_position_embeddings"] = Of("context_length"),
            ["rms_norm_eps"] = Of("attention.layer_norm_rms_epsilon"), ["rope_theta"] = Of("rope.freq_base"), ["head_dim"] = Of("attention.key_length")
        };
        if (settings.GetValueOrDefault($"{kind}.rope.scaling.type") is string scaling and not "none") {
            config["rope_scaling"] = new JsonObject { ["rope_type"] = scaling, ["factor"] = Of("rope.scaling.factor") };
        }
        if (file.Tensors.ContainsKey("rope_freqs.weight")) {
            // The file holds only the finished factors. All published models of this kind share the other settings, and the comparison makes sure.
            float[] factors = file.Load("rope_freqs.weight").ToArray();
            RotaryScaling guess = new(factors.Max()) { LowFactor = 1, HighFactor = 4, OriginalLength = 8192 };
            float[] expected = guess.Factors(2 * factors.Length, Convert.ToSingle(settings.GetValueOrDefault($"{kind}.rope.freq_base") ?? 10000f));
            if (factors.Zip(expected, (factor, share) => Math.Abs(factor * share - 1)).Max() > 1e-3) {
                throw new NotSupportedException($"{path} stretches its rotary positions in an unknown way (rope_freqs).");
            }
            config["rope_scaling"] = new JsonObject { ["rope_type"] = "llama3", ["factor"] = guess.Factor, ["low_freq_factor"] = guess.LowFactor, ["high_freq_factor"] = guess.HighFactor, ["original_max_position_embeddings"] = guess.OriginalLength };
        }
        using JsonDocument json = JsonDocument.Parse(config.ToJsonString());
        Gpt network = CreateNetwork(json.RootElement, path);
        int heads = Convert.ToInt32(settings[$"{kind}.attention.head_count"]), sharedHeads = Convert.ToInt32(settings.GetValueOrDefault($"{kind}.attention.head_count_kv") ?? heads);
        network.Build(Tensor.Zeros(1, 1));
        Pack(network, type);
        Dictionary<string, WeightSource> tensors = [];
        foreach ((string name, GgufTensor tensor) in file.Tensors.Where(entry => entry.Key is not "rope_freqs.weight")) {
            int groups = kind is not "llama" ? 0 : name.EndsWith(".attn_q.weight", StringComparison.Ordinal) ? heads : name.EndsWith(".attn_k.weight", StringComparison.Ordinal) ? sharedHeads : 0;
            tensors[name] = new WeightSource(tensor.Shape, () => groups is 0 ? file.Load(name) : InHalves(file.Load(name), groups));
        }
        WeightMap.Load(tensors, network, WeightMap.Rules(
            ("^token_embd\\.weight$", "tokens"), ("^output\\.weight$", "output"), ("^output_norm\\.weight$", "norm.scale"), ("^blk\\.", "layer"),
            ("\\.attn_norm\\.weight$", ".attentionNorm.scale"), ("\\.ffn_norm\\.weight$", ".feedForwardNorm.scale"),
            ("\\.attn_q_norm\\.weight$", ".attention.queryNorm.scale"), ("\\.attn_k_norm\\.weight$", ".attention.keyNorm.scale"),
            ("\\.attn_q\\.", ".attention.query_"), ("\\.attn_k\\.", ".attention.key_"), ("\\.attn_v\\.", ".attention.value_"), ("\\.attn_output\\.", ".attention.output_"),
            ("\\.ffn_gate\\.", ".feedForward.input_"), ("\\.ffn_up\\.", ".feedForward.gate_"), ("\\.ffn_down\\.", ".feedForward.output_"),
            ("_weight$", "Weights"), ("_bias$", "Bias")), path, outputsFirst: true);
        return Create(network, JsonTokenizer.FromGguf(settings), settings.GetValueOrDefault("tokenizer.chat_template") as string,
                      new[] { "eos", "eot" }.Select(name => settings.GetValueOrDefault($"tokenizer.ggml.{name}_token_id")).OfType<object>().Select(Convert.ToInt32));

        JsonNode? Of(string name) => settings.GetValueOrDefault($"{kind}.{name}") switch {
            null => null, string text => text, float real => real, double real => real, object number and (byte or ushort or uint or int or long or ulong) => Convert.ToInt64(number),
            _ => throw new InvalidDataException($"{path} has a wrong value for '{kind}.{name}'.")
        };
    }

    /// <summary>llama.cpp writes the two numbers that turn together next to each other. Published files, and Grove, keep the first ones of all pairs in one half of the head and the second ones in the other.</summary>
    static Tensor InHalves(Tensor weight, int groups) {
        int rows = weight.Size(0), columns = weight.Size(1);
        return weight.Reshape(groups, rows / groups / 2, 2, columns).Transpose(1, 2).Reshape(rows, columns);
    }

    static void Pack(Gpt network, NumberType? type) {
        if (type is not null) {
            network.Quantize(name => name.EndsWith(".scale", StringComparison.Ordinal) || name.EndsWith("Bias", StringComparison.Ordinal) ? NumberType.Float32 : type.Value);
        }
    }

    static LanguageModel Create(Gpt network, JsonTokenizer tokenizer, string? template, IEnumerable<int> stops) {
        ChatFormat? format = FindFormat(tokenizer, template);
        ChatTemplate? chat = format is null ? null : new ChatTemplate(tokenizer, format);
        return new LanguageModel(network, tokenizer, chat, [.. stops.Concat(chat is null ? [] : [chat.EndId]).Distinct()]);
    }

    /// <summary>Answers a conversation, piece by piece.</summary>
    /// <param name="messages">The conversation so far. The last message is usually from the user.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="options">How to choose tokens, or null for the defaults.</param>
    /// <returns>Pieces of the answer as soon as they are known.</returns>
    public IEnumerable<string> Answer(IEnumerable<ChatMessage> messages, Random random, GenerationOptions? options = null)
        => Write((Chat ?? throw new InvalidOperationException("This model knows no marks for messages. Use Continue instead.")).Encode(messages), random, options);

    /// <summary>Continues a text, piece by piece.</summary>
    /// <param name="text">Start of the text.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="options">How to choose tokens, or null for the defaults.</param>
    /// <returns>Pieces of the new text as soon as they are known.</returns>
    public IEnumerable<string> Continue(string text, Random random, GenerationOptions? options = null) => Write(Tokenizer.Encode(text), random, options);

    private IEnumerable<string> Write(int[] prompt, Random random, GenerationOptions? options) {
        const char Broken = '\uFFFD';
        const int LongestCharacter = 4;
        options ??= new GenerationOptions();
        List<int> waiting = [];
        foreach (int token in Generator.Stream(Network, prompt, random, options with { StopTokens = [.. options.StopTokens, .. StopTokens] })) {
            waiting.Add(token);
            string piece = Tokenizer.Decode(waiting);
            // A character of several bytes can be spread over several tokens.
            if (!piece.EndsWith(Broken) || waiting.Count >= LongestCharacter) {
                waiting.Clear();
                yield return piece;
            }
        }
        if (waiting.Count > 0) {
            yield return Tokenizer.Decode(waiting);
        }
    }

    /// <summary>Creates a network without weights from the settings of a published model.</summary>
    /// <param name="config">Content of config.json.</param>
    /// <param name="source">Where it comes from, for error messages.</param>
    /// <returns>The network.</returns>
    internal static Gpt CreateNetwork(JsonElement config, string source) {
        List<string> problems = [];
        string type = config.TryGetProperty("model_type", out JsonElement name) ? name.GetString() ?? "" : "";
        if (type is not ("llama" or "qwen2" or "qwen3" or "mistral")) {
            throw new NotSupportedException($"{source} describes a model of the type '{type}'. Supported are llama, qwen2, qwen3 and mistral.");
        }
        int features = Number("hidden_size"), heads = Number("num_attention_heads");
        // Newer files keep everything about rotary positions in one place, and the base is in there too.
        JsonElement rotary = Has("rope_parameters") ? config.GetProperty("rope_parameters") : Has("rope_scaling") ? config.GetProperty("rope_scaling") : default;
        float rotaryBase = Real(rotary, "rope_theta") ?? Real(config, "rope_theta") ?? 10000;
        RotaryScaling? scaling = ReadScaling();
        Refuse(IsTrue("attention_bias"), "offsets in the attention output (attention_bias)");
        Refuse(IsTrue("mlp_bias"), "offsets in the feed-forward blocks (mlp_bias)");
        Refuse(IsTrue("use_sliding_window") || type is "mistral" && Has("sliding_window"), "attention to nearby tokens only (sliding_window)");
        Refuse(Has("layer_types") && config.GetProperty("layer_types").EnumerateArray().Any(kind => kind.GetString() is not "full_attention"), "layers that see only a part of the text (layer_types)");
        Refuse(Has("hidden_act") && config.GetProperty("hidden_act").GetString() is not "silu", "another activation than SiLU (hidden_act)");
        if (problems.Count > 0) {
            throw new NotSupportedException($"{source} asks for things that Grove cannot do yet: {string.Join(", ", problems)}.");
        }
        return new Gpt(Number("vocab_size"), new TransformerOptions {
            Features = features, Heads = heads, Layers = Number("num_hidden_layers"), HiddenSize = Number("intermediate_size"), MaxLength = Number("max_position_embeddings"),
            RotaryBase = rotaryBase, RotaryScaling = scaling, HeadSize = Has("head_dim") && Number("head_dim") != (float) features / heads ? Number("head_dim") : null, QueryNorms = type is "qwen3", NormEpsilon = config.GetProperty("rms_norm_eps").GetSingle(),
            QueryBias = type is "qwen2", SeparateOutput = !IsTrue("tie_word_embeddings")
        }, modern: true, Has("num_key_value_heads") ? Number("num_key_value_heads") : null);

        bool Has(string setting) => config.TryGetProperty(setting, out JsonElement value) && value.ValueKind is not JsonValueKind.Null;
        bool IsTrue(string setting) => config.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.True;
        int Number(string setting) => config.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.Number && value.TryGetInt32(out int number) && number > 0 ? number : throw new InvalidDataException($"{source} has no valid '{setting}'.");
        static float? Real(JsonElement parent, string setting) => parent.ValueKind is JsonValueKind.Object && parent.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.Number ? value.GetSingle() : null;

        RotaryScaling? ReadScaling() {
            if (rotary.ValueKind is not JsonValueKind.Object) {
                return null;
            }
            string kind = (rotary.TryGetProperty("rope_type", out JsonElement found) || rotary.TryGetProperty("type", out found) ? found.GetString() : null) ?? "";
            if (kind is "default") {
                return null;
            }
            float? factor = Real(rotary, "factor"), low = Real(rotary, "low_freq_factor"), high = Real(rotary, "high_freq_factor"), length = Real(rotary, "original_max_position_embeddings");
            if (kind is "linear" && factor is > 0) {
                return new RotaryScaling(factor.Value);
            }
            if (kind is "llama3" && factor is > 0 && high > low && length is > 0) {
                return new RotaryScaling(factor.Value) { LowFactor = low, HighFactor = high.Value, OriginalLength = (int) length };
            }
            problems.Add($"rotary positions of the kind '{kind}' with these settings (rope_scaling)");
            return null;
        }
        void Refuse(bool isUsed, string what) {
            if (isUsed) {
                problems.Add(what);
            }
        }
    }

    /// <summary>Reads all weights. Large models are spread over several files, and an index names them.</summary>
    internal static Dictionary<string, WeightSource> Tensors(string folder) {
        string single = Path.Combine(folder, "model.safetensors"), index = single + ".index.json";
        if (!File.Exists(index)) {
            return Stored(single);
        }
        using JsonDocument parts = Read(index);
        Dictionary<string, WeightSource> all = [];
        foreach (string part in parts.RootElement.GetProperty("weight_map").EnumerateObject().Select(entry => entry.Value.GetString()!).Distinct()) {
            if (part != Path.GetFileName(part)) {
                throw new InvalidDataException($"{index} names a file outside its folder: {part}.");
            }
            foreach ((string name, WeightSource value) in Stored(Path.Combine(folder, part))) {
                all[name] = value;
            }
        }
        return all;

        // Published files mostly hold numbers of 16 bits. They stay that way until each weight has its turn.
        static Dictionary<string, WeightSource> Stored(string path) => Safetensors.LoadStored(path).Tensors.ToDictionary(entry => entry.Key, entry => new WeightSource(entry.Value.Shape, entry.Value.ToTensor));
    }

    static ChatFormat? FindFormat(JsonTokenizer tokenizer, string? template) {
        if (tokenizer.HasSpecial("<|start_header_id|>") && tokenizer.HasSpecial("<|eot_id|>")) {
            return ChatFormat.Llama3;
        }
        if (!tokenizer.HasSpecial("<|im_start|>") || !tokenizer.HasSpecial("<|im_end|>")) {
            return null;
        }
        return ChatFormat.ChatMl(template is not null && UsualSystem().Match(template) is { Success: true } match ? match.Groups[1].Value : null);
    }

    [GeneratedRegex(@"<\|im_start\|>system(?:\n|\\n)([^<{']+)<\|im_end\|>")]
    private static partial Regex UsualSystem();

    /// <summary>End tokens from the settings for generating, or else from those of the model. There may be one or several.</summary>
    static IEnumerable<int> Stops(string folder, JsonElement config) {
        string path = Path.Combine(folder, "generation_config.json");
        using JsonDocument? own = File.Exists(path) ? Read(path) : null;
        JsonElement ends = own is not null && own.RootElement.TryGetProperty("eos_token_id", out JsonElement found) || config.TryGetProperty("eos_token_id", out found) ? found : default;
        return ends.ValueKind switch {
            JsonValueKind.Number => [ends.GetInt32()],
            JsonValueKind.Array => [.. ends.EnumerateArray().Select(end => end.GetInt32())],
            _ => []
        };
    }

    internal static JsonDocument Read(string path) {
        try {
            return JsonDocument.Parse(File.ReadAllBytes(path));
        } catch (JsonException error) {
            throw new InvalidDataException($"{path} is damaged: {error.Message}", error);
        }
    }
}
