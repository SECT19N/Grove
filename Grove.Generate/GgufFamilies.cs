using System.Text.Json.Nodes;
using Grove.Core;
using Grove.IO;
using Grove.Nn;

namespace Grove.Generate;

/// <summary>What llama.cpp writes differently for one family of language models. Everything else is in <see cref="DecoderFamilies"/>.</summary>
/// <param name="Type">Name of the family in a config.json (model_type).</param>
internal sealed record GgufFamily(string Type) {
    /// <summary>Names of weights that differ from <see cref="GgufFamilies.UsualNames"/>. They are tried first.</summary>
    public (string Pattern, string? Replacement)[] Names { get; init; } = [];

    /// <summary>Adds the settings that only this family has, under their names in a config.json.</summary>
    public Action<GgufSettings, JsonObject>? Complete { get; init; }

    /// <summary>Undoes what llama.cpp changed in a weight. It gets the published name of the weight.</summary>
    public Func<GgufSettings, string, Tensor, Tensor>? Restore { get; init; }
}

/// <summary>The settings of a GGUF file. Those of the network start with the name of its family.</summary>
/// <param name="file">The file.</param>
/// <param name="path">Where it is, for error messages.</param>
internal sealed class GgufSettings(GgufFile file, string path) {
    /// <summary>The file.</summary>
    public GgufFile File => file;

    /// <summary>Name of the family in GGUF.</summary>
    public string Kind { get; } = file.Metadata.GetValueOrDefault("general.architecture") as string ?? "";

    /// <summary>A setting of the network, or null.</summary>
    public object? this[string name] => file.Metadata.GetValueOrDefault($"{Kind}.{name}");

    /// <summary>A setting of the network as it stands in a config.json, or null.</summary>
    public JsonNode? Node(string name) => this[name] switch {
        null => null, string text => text, bool flag => flag, float real => real, double real => real, object number and (sbyte or byte or short or ushort or uint or int or long or ulong) => Convert.ToInt64(number),
        _ => throw new InvalidDataException($"{path} has a wrong value for '{Kind}.{name}'.")
    };

    /// <summary>A whole number, or null.</summary>
    public int? Whole(string name) => this[name] is object value and not (string or object[] or bool) ? Convert.ToInt32(value) : null;
}

/// <summary>Turns GGUF files back into what was published: settings as in a config.json, and weights with their names and numbers. So each family is described only once, in <see cref="DecoderFamilies"/>.</summary>
/// <remarks>What the files hold was read in the converter of llama.cpp (folder "conversion", MIT licence). No code was copied.</remarks>
internal static class GgufFamilies {
    /// <summary>Families by their name in GGUF (general.architecture).</summary>
    public static IReadOnlyDictionary<string, GgufFamily> All { get; } = new Dictionary<string, GgufFamily> {
        ["llama"] = new("llama") { Restore = TurnedPairs }, ["qwen2"] = new("qwen2"), ["qwen3"] = new("qwen3"), ["smollm3"] = new("smollm3") { Restore = TurnedPairs },
        ["granite"] = new("granite") { Restore = TurnedPairs, Complete = Granite }, ["olmo2"] = new("olmo2") { Complete = Olmo2 },
        ["mistral3"] = new("ministral3") { Restore = TurnedPairs, Complete = Mistral3 },
        ["olmoe"] = new("olmoe") { Complete = Experts }, ["qwen3moe"] = new("qwen3_moe") { Complete = Qwen3Experts },
        ["phi3"] = new("phi3") { Complete = Phi3, Names = [("\\.ffn_up\\.", ".mlp.gate_up_proj.")] },
        ["gemma2"] = new("gemma2") { Complete = Gemma2, Names = [("\\.ffn_norm\\.", ".pre_feedforward_layernorm.")], Restore = GemmaNorms },
        ["gemma3"] = new("gemma3_text") { Complete = Gemma3, Names = [("\\.ffn_norm\\.", ".pre_feedforward_layernorm.")], Restore = GemmaNorms },
        ["gpt2"] = new("gpt2") {
            Complete = Gpt2, Restore = (_, name, weight) => name.Contains(".c_") && name.EndsWith(".weight", StringComparison.Ordinal) ? weight.T : weight,
            Names = [("^token_embd\\.", "wte."), ("^position_embd\\.", "wpe."), ("^output_norm\\.", "ln_f."), ("^blk\\.", "h."), ("\\.attn_norm\\.", ".ln_1."), ("\\.ffn_norm\\.", ".ln_2."),
                ("\\.attn_qkv\\.", ".attn.c_attn."), ("\\.attn_output\\.", ".attn.c_proj."), ("\\.ffn_up\\.", ".mlp.c_fc."), ("\\.ffn_down\\.", ".mlp.c_proj.")]
        }
    };

    /// <summary>The names in GGUF, and those of Llama, which nearly all later families kept.</summary>
    public static (string Pattern, string? Replacement)[] UsualNames { get; } = [
        ("^token_embd\\.", "model.embed_tokens."), ("^output_norm\\.", "model.norm."), ("^output\\.", "lm_head."), ("^blk\\.", "model.layers."),
        ("\\.attn_norm\\.", ".input_layernorm."), ("\\.ffn_norm\\.", ".post_attention_layernorm."), ("\\.post_attention_norm\\.", ".post_attention_layernorm."), ("\\.post_ffw_norm\\.", ".post_feedforward_layernorm."),
        ("\\.attn_(q|k)_norm\\.", ".self_attn.$1_norm."), ("\\.attn_(q|k|v|qkv)\\.", ".self_attn.$1_proj."), ("\\.attn_output\\.", ".self_attn.o_proj."), ("\\.ffn_(gate|up|down)\\.", ".mlp.$1_proj."),
        ("\\.ffn_gate_inp\\.", ".mlp.gate."), ("\\.ffn_(gate|up|down)_exps\\.", $".mlp.experts.{EachExpert}.$1_proj.")
    ];

    /// <summary>Stands for the number of the expert in the name of a weight that holds those of all experts.</summary>
    const string EachExpert = "*";

    /// <summary>Reads the settings under their names in a config.json.</summary>
    /// <param name="settings">Settings of the file.</param>
    /// <param name="family">Its family.</param>
    /// <param name="path">Where it is, for error messages.</param>
    /// <returns>The content of a config.json.</returns>
    public static JsonObject Config(GgufSettings settings, GgufFamily family, string path) {
        GgufFile file = settings.File;
        if (!file.Tensors.TryGetValue("token_embd.weight", out GgufTensor? table)) {
            throw new InvalidDataException($"{path} has no table of tokens.");
        }
        JsonObject config = new() {
            ["model_type"] = family.Type, ["vocab_size"] = table.Shape[0], ["tie_word_embeddings"] = !file.Tensors.ContainsKey("output.weight"),
            ["hidden_size"] = settings.Node("embedding_length"), ["num_attention_heads"] = settings.Node("attention.head_count"), ["num_key_value_heads"] = settings.Node("attention.head_count_kv"),
            ["num_hidden_layers"] = settings.Node("block_count"), ["intermediate_size"] = settings.Node("feed_forward_length"), ["max_position_embeddings"] = settings.Node("context_length"),
            ["rms_norm_eps"] = settings.Node("attention.layer_norm_rms_epsilon"), ["rope_theta"] = settings.Node("rope.freq_base"), ["head_dim"] = settings.Node("attention.key_length")
        };
        if (file.Tensors.ContainsKey("rope_factors_long.weight") && file.Tensors.ContainsKey("rope_factors_short.weight")) {
            config["rope_scaling"] = new JsonObject {
                ["rope_type"] = "longrope", ["long_factor"] = Numbers("rope_factors_long.weight"), ["short_factor"] = Numbers("rope_factors_short.weight"), ["attention_factor"] = settings.Node("rope.scaling.attn_factor"),
                ["original_max_position_embeddings"] = settings.Node("rope.scaling.original_context_length")
            };
        } else if (settings["rope.scaling.type"] is string scaling and not "none") {
            config["rope_scaling"] = scaling is "yarn" ? Yarn(settings, path) : new JsonObject { ["rope_type"] = scaling, ["factor"] = settings.Node("rope.scaling.factor") };
        }
        if (file.Tensors.ContainsKey("rope_freqs.weight")) {
            // The file holds only the finished factors. All published models of this kind share the other settings, and the comparison makes sure.
            float[] factors = file.Load("rope_freqs.weight").ToArray();
            Llama3Scaling guess = new(factors.Max()) { LowFactor = 1, HighFactor = 4, OriginalLength = 8192 };
            float[] expected = guess.Factors(new RotaryHead(2 * factors.Length, Convert.ToSingle(settings["rope.freq_base"] ?? 10000f)), 0);
            if (factors.Zip(expected, (factor, share) => Math.Abs(factor * share - 1)).Max() > 1e-3) {
                throw new NotSupportedException($"{path} stretches its rotary positions in an unknown way (rope_freqs).");
            }
            config["rope_scaling"] = new JsonObject { ["rope_type"] = "llama3", ["factor"] = guess.Factor, ["low_freq_factor"] = guess.LowFactor, ["high_freq_factor"] = guess.HighFactor, ["original_max_position_embeddings"] = guess.OriginalLength };
        }
        family.Complete?.Invoke(settings, config);
        return config;

        JsonArray Numbers(string name) => new([.. file.Load(name).ToArray().Select(number => (JsonNode) number)]);
    }

    /// <summary>Lists the weights under their published names. Each is read and restored only when it is needed.</summary>
    /// <param name="settings">Settings of the file.</param>
    /// <param name="family">Its family.</param>
    /// <returns>The weights by name.</returns>
    public static Dictionary<string, WeightSource> Weights(GgufSettings settings, GgufFamily family) {
        Func<string, string?> rename = WeightMap.Rules([("^rope_(freqs|factors_long|factors_short)\\.", null), .. family.Names, .. UsualNames]);
        Dictionary<string, WeightSource> weights = [];
        foreach ((string own, GgufTensor tensor) in settings.File.Tensors) {
            if (rename(own) is not string name) {
                continue;
            }
            if (name.Contains($".{EachExpert}.")) {
                for (int i = 0; i < tensor.Shape[0]; i++) {
                    int expert = i;
                    weights.Add(name.Replace($".{EachExpert}.", $".{i}."), new WeightSource(tensor.Shape[1..], () => settings.File.LoadPart(own, expert)));
                }
                continue;
            }
            // The shape is known without reading the numbers. Only GPT-2 has matrices that come out turned.
            int[] shape = family.Type is "gpt2" && name.Contains(".c_") && tensor.Shape.Length is 2 ? [tensor.Shape[1], tensor.Shape[0]] : tensor.Shape;
            weights.Add(name, new WeightSource(shape, () => family.Restore?.Invoke(settings, name, settings.File.Load(own)) ?? settings.File.Load(own)));
        }
        return weights;
    }

    /// <summary>llama.cpp writes the two numbers that turn together next to each other. Published files, and Grove, keep the first ones of all pairs in one half of the head and the second ones in the other.</summary>
    static Tensor TurnedPairs(GgufSettings settings, string name, Tensor weight) {
        int heads = settings.Whole("attention.head_count") ?? 0;
        int groups = name.EndsWith(".q_proj.weight", StringComparison.Ordinal) ? heads : name.EndsWith(".k_proj.weight", StringComparison.Ordinal) ? settings.Whole("attention.head_count_kv") ?? heads : 0;
        int rows = weight.Size(0);
        return groups is 0 ? weight : weight.Reshape(groups, rows / groups / 2, 2, -1).Transpose(1, 2).Reshape(rows, -1);
    }

    /// <summary>The published files of Gemma hold how far each scale is from 1.</summary>
    static Tensor GemmaNorms(GgufSettings settings, string name, Tensor weight) => name.EndsWith("norm.weight", StringComparison.Ordinal) ? weight - 1f : weight;

    static void Granite(GgufSettings settings, JsonObject config) {
        config["embedding_multiplier"] = settings.Node("embedding_scale");
        config["residual_multiplier"] = settings.Node("residual_scale");
        config["logits_scaling"] = settings.Node("logit_scale");
        config["attention_multiplier"] = settings.Node("attention.scale");
        if (settings["rope.scaling.finetuned"] is false) {
            config["rope_scaling"] = new JsonObject { ["rope_type"] = "none" };             // such files have no positions at all
        }
    }

    /// <summary>The settings of yarn have names of their own in GGUF.</summary>
    static JsonObject Yarn(GgufSettings settings, string path) {
        if (settings["rope.scaling.yarn_ext_factor"] is object share && Convert.ToSingle(share) is not 1) {
            throw new NotSupportedException($"{path} stretches its rotary positions only in part (yarn_ext_factor).");
        }
        JsonObject yarn = new() {
            ["rope_type"] = "yarn", ["factor"] = settings.Node("rope.scaling.factor"), ["original_max_position_embeddings"] = settings.Node("rope.scaling.original_context_length"), ["beta_fast"] = settings.Node("rope.scaling.yarn_beta_fast"),
            ["beta_slow"] = settings.Node("rope.scaling.yarn_beta_slow"), ["truncate"] = settings.Node("rope.scaling.yarn_truncate"), ["attention_factor"] = settings.Node("rope.scaling.yarn_attn_factor")
        };
        if (settings["rope.scaling.yarn_log_multiplier"] is object strength && Convert.ToSingle(strength) is not 0) {
            (yarn["mscale"], yarn["mscale_all_dim"]) = (1, Convert.ToSingle(strength));
        }
        // Files from before yarn_attn_factor. For OLMo 3 the number is the whole size, as in its config.json. For others llama.cpp multiplies the usual size with it.
        if (settings["rope.scaling.attn_factor"] is object old && Convert.ToSingle(old) is float size and not 1) {
            yarn["attention_factor"] = settings.Kind is "olmo2" ? size : size * YarnScaling.UsualGrowth(Convert.ToSingle(settings["rope.scaling.factor"] ?? 1f));
        }
        return yarn;
    }

    /// <summary>OLMo 3 has the same name, but most of its layers see only near tokens.</summary>
    static void Olmo2(GgufSettings settings, JsonObject config) {
        if (settings.Whole("attention.sliding_window") is not (int window and > 0)) {
            return;
        }
        config["model_type"] = "olmo3";
        config["sliding_window"] = window;
        if (settings["attention.sliding_window_pattern"] is object[] kinds) {
            config["layer_types"] = LayerTypes(kinds);
        }
        if (settings.Node("rope.freq_base_swa") is JsonNode own) {
            JsonObject whole = config["rope_scaling"]?.DeepClone().AsObject() ?? new JsonObject { ["rope_type"] = "default" };
            whole["rope_theta"] = settings.Node("rope.freq_base");
            config["rope_parameters"] = new JsonObject { ["full_attention"] = whole, ["sliding_attention"] = new JsonObject { ["rope_type"] = "default", ["rope_theta"] = own } };
        }
    }

    /// <summary>Mistral Small 3 has the same name, but its queries do not grow.</summary>
    static void Mistral3(GgufSettings settings, JsonObject config) {
        if (settings["attention.temperature_scale"] is not object rate || Convert.ToSingle(rate) is 0) {
            config["model_type"] = "mistral";
            return;
        }
        JsonObject rotary = config["rope_scaling"]?.DeepClone().AsObject() ?? new JsonObject { ["rope_type"] = "default", ["original_max_position_embeddings"] = settings.Node("rope.scaling.original_context_length") };
        rotary["rope_theta"] = settings.Node("rope.freq_base");
        rotary["llama_4_scaling_beta"] = Convert.ToSingle(rate);
        config["rope_parameters"] = rotary;
    }

    static JsonArray LayerTypes(object[] isNear) => new([.. isNear.Select(near => (JsonNode) (near is true ? "sliding_attention" : "full_attention"))]);

    static void Experts(GgufSettings settings, JsonObject config) {
        config["num_experts"] = settings.Node("expert_count");
        config["num_experts_per_tok"] = settings.Node("expert_used_count");
        config["moe_intermediate_size"] = settings.Node("expert_feed_forward_length");
    }

    /// <summary>That the shares add up to 1 is not in the file, because llama.cpp knows it by heart.</summary>
    static void Qwen3Experts(GgufSettings settings, JsonObject config) {
        Experts(settings, config);
        config["norm_topk_prob"] = true;
    }

    /// <summary>Only the largest model divides the scores by another number than the size of a head.</summary>
    static void Gemma2(GgufSettings settings, JsonObject config) {
        const int LayersOfLargest = 46;
        foreach (string limit in new[] { "attn_logit_softcapping", "final_logit_softcapping" }) {
            if (settings.Node(limit) is JsonNode own) {
                config[limit] = own;                                                        // null would stand for no limit
            }
        }
        config["query_pre_attn_scalar"] = settings.Whole("block_count") is LayersOfLargest ? settings.Whole("embedding_length") / settings.Whole("attention.head_count") : settings.Whole("attention.key_length");
        config["sliding_window"] = settings.Whole("attention.sliding_window") ?? 4096;
    }

    static void Phi3(GgufSettings settings, JsonObject config) {
        // 0 stands for no window.
        config["sliding_window"] = settings.Whole("attention.sliding_window") is int window and > 0 ? window : null;
        int size = settings.Whole("attention.key_length") ?? (settings.Whole("embedding_length") ?? 0) / Math.Max(1, settings.Whole("attention.head_count") ?? 1);
        config["partial_rotary_factor"] = settings.Whole("rope.dimension_count") is int turned && turned != size && size > 0 ? (float) turned / size : null;
    }

    /// <summary>Much of what makes Gemma 3 is not in the file, because llama.cpp knows it by heart. The rest comes from the defaults in <see cref="DecoderFamilies"/>.</summary>
    static void Gemma3(GgufSettings settings, JsonObject config) {
        const int LayersOfLargest = 62;
        config["rope_local_base_freq"] = settings.Node("rope.freq_base_swa");
        config["final_logit_softcapping"] = settings.Node("final_logit_softcapping");
        config["query_pre_attn_scalar"] = settings.Whole("block_count") is LayersOfLargest ? settings.Whole("embedding_length") / settings.Whole("attention.head_count") : settings.Whole("attention.key_length");
        if (settings.Whole("attention.sliding_window") is int window and > 0) {
            config["sliding_window"] = window;
            if (settings["attention.sliding_window_pattern"] is object[] kinds) {
                config["layer_types"] = LayerTypes(kinds);
            } else {
                config["sliding_window_pattern"] = settings.Node("attention.sliding_window_pattern");
            }
        } else {
            config["sliding_window"] = settings.Node("context_length");
            config["sliding_window_pattern"] = 1;
        }
    }

    static void Gpt2(GgufSettings settings, JsonObject config) {
        foreach ((string name, string own) in new[] { ("n_embd", "embedding_length"), ("n_head", "attention.head_count"), ("n_layer", "block_count"), ("n_inner", "feed_forward_length"), ("n_positions", "context_length"), ("layer_norm_epsilon", "attention.layer_norm_epsilon") }) {
            config[name] = settings.Node(own);
        }
    }
}
