using System.Text.Json;
using System.Text.RegularExpressions;
using Grove.Core;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate;

/// <summary>A published language model with its tokenizer, ready to write or to be trained further.</summary>
/// <remarks>It reads models built like Llama: Llama, SmolLM2, Qwen 2 and 2.5, and Mistral. They lie in a folder with config.json, tokenizer.json and safetensors files, as on Hugging Face.</remarks>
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
        // Weights are created only to be replaced. One token is enough for that.
        network.Build(Tensor.Zeros(1, 1));
        WeightMap.Load(Tensors(folder), network, WeightMap.Rules(
            ("rotary_emb\\.inv_freq$", null), ("^lm_head\\.weight$", network.HasSeparateOutput ? "output" : null),
            ("^model\\.embed_tokens\\.weight$", "tokens"), ("^model\\.norm\\.weight$", "norm.scale"), ("^model\\.layers\\.", "layer"),
            ("\\.input_layernorm\\.weight$", ".attentionNorm.scale"), ("\\.post_attention_layernorm\\.weight$", ".feedForwardNorm.scale"),
            ("\\.self_attn\\.q_norm\\.weight$", ".attention.queryNorm.scale"), ("\\.self_attn\\.k_norm\\.weight$", ".attention.keyNorm.scale"),
            ("\\.self_attn\\.q_proj\\.", ".attention.query_"), ("\\.self_attn\\.k_proj\\.", ".attention.key_"), ("\\.self_attn\\.v_proj\\.", ".attention.value_"), ("\\.self_attn\\.o_proj\\.", ".attention.output_"),
            ("\\.mlp\\.gate_proj\\.", ".feedForward.input_"), ("\\.mlp\\.up_proj\\.", ".feedForward.gate_"), ("\\.mlp\\.down_proj\\.", ".feedForward.output_"),
            ("_weight$", "Weights"), ("_bias$", "Bias")), folder, outputsFirst: true);
        if (type is not null) {
            network.Quantize(name => name.EndsWith(".scale", StringComparison.Ordinal) || name.EndsWith("Bias", StringComparison.Ordinal) ? NumberType.Float32 : type.Value);
        }
        JsonTokenizer tokenizer = JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json"));
        ChatFormat? format = FindFormat(folder, tokenizer);
        ChatTemplate? chat = format is null ? null : new ChatTemplate(tokenizer, format);
        return new LanguageModel(network, tokenizer, chat, [.. Stops(folder, config.RootElement).Concat(chat is null ? [] : [chat.EndId]).Distinct()]);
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
    static Dictionary<string, Tensor> Tensors(string folder) {
        string single = Path.Combine(folder, "model.safetensors"), index = single + ".index.json";
        if (!File.Exists(index)) {
            return Safetensors.Load(single).Tensors;
        }
        using JsonDocument parts = Read(index);
        Dictionary<string, Tensor> all = [];
        foreach (string part in parts.RootElement.GetProperty("weight_map").EnumerateObject().Select(entry => entry.Value.GetString()!).Distinct()) {
            if (part != Path.GetFileName(part)) {
                throw new InvalidDataException($"{index} names a file outside its folder: {part}.");
            }
            foreach ((string name, Tensor value) in Safetensors.Load(Path.Combine(folder, part)).Tensors) {
                all[name] = value;
            }
        }
        return all;
    }

    static ChatFormat? FindFormat(string folder, JsonTokenizer tokenizer) {
        if (tokenizer.HasSpecial("<|start_header_id|>") && tokenizer.HasSpecial("<|eot_id|>")) {
            return ChatFormat.Llama3;
        }
        if (!tokenizer.HasSpecial("<|im_start|>") || !tokenizer.HasSpecial("<|im_end|>")) {
            return null;
        }
        // The template is a small program. Only the usual instructions are of interest, and they stand in it as plain text.
        string settings = Path.Combine(folder, "tokenizer_config.json");
        if (!File.Exists(settings)) {
            return ChatFormat.ChatMl();
        }
        using JsonDocument json = Read(settings);
        return ChatFormat.ChatMl(json.RootElement.TryGetProperty("chat_template", out JsonElement template) && template.ValueKind is JsonValueKind.String
            && UsualSystem().Match(template.GetString()!) is { Success: true } match ? match.Groups[1].Value : null);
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

    static JsonDocument Read(string path) {
        try {
            return JsonDocument.Parse(File.ReadAllBytes(path));
        } catch (JsonException error) {
            throw new InvalidDataException($"{path} is damaged: {error.Message}", error);
        }
    }
}
