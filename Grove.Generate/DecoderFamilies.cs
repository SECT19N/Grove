using System.Text.Json;
using Grove.IO;
using Grove.Models;
using Grove.Nn;

namespace Grove.Generate;

/// <summary>What the loader needs to know about one published language model.</summary>
/// <param name="VocabularySize">Number of token ids.</param>
/// <param name="Options">Sizes and parts of the network.</param>
/// <param name="KeyValueHeads">Number of key and value heads, or null for the same as the query heads.</param>
/// <param name="Rename">Turns the published names of the weights into those of <see cref="Gpt"/>.</param>
internal sealed record DecoderPlan(int VocabularySize, TransformerOptions Options, int? KeyValueHeads, Func<string, string?> Rename) {
    /// <summary>Built like Llama instead of like GPT-2.</summary>
    public bool IsModern { get; init; } = true;

    /// <summary>Changes the weights of the file before they are renamed, for example cuts joined ones. Null leaves them.</summary>
    public Func<Dictionary<string, WeightSource>, Dictionary<string, WeightSource>>? Prepare { get; init; }

    /// <summary>Creates the network, still without the published weights.</summary>
    public Gpt CreateNetwork() => new(VocabularySize, Options, IsModern, KeyValueHeads);
}

/// <summary>The families of language models that <see cref="LanguageModel"/> can load. To add one, write a function that turns its settings into a plan, and add it to the list.</summary>
internal static class DecoderFamilies {
    /// <summary>Families by their name in config.json (model_type).</summary>
    public static IReadOnlyDictionary<string, Func<ModelSettings, DecoderPlan>> All { get; } = new Dictionary<string, Func<ModelSettings, DecoderPlan>> {
        ["llama"] = Llama, ["mistral"] = Mistral, ["qwen2"] = settings => With(Llama(settings), options => options with { QueryBias = true }), ["qwen3"] = settings => With(Llama(settings), options => options with { QueryNorms = true })
    };

    static DecoderPlan With(DecoderPlan plan, Func<TransformerOptions, TransformerOptions> change) => plan with { Options = change(plan.Options) };

    static DecoderPlan Mistral(ModelSettings settings) {
        settings.Refuse(settings.Has("sliding_window"), "attention to nearby tokens only (sliding_window)");
        return Llama(settings);
    }

    /// <summary>Settings that all families after Llama share.</summary>
    static DecoderPlan Llama(ModelSettings settings) {
        int features = settings.Number("hidden_size"), heads = settings.Number("num_attention_heads");
        // Newer files keep everything about rotary positions in one place, and the base is in there too.
        JsonElement rotary = settings.Has("rope_parameters") ? settings.Part("rope_parameters") : settings.Part("rope_scaling");
        settings.Refuse(settings.IsTrue("attention_bias"), "offsets in the attention output (attention_bias)");
        settings.Refuse(settings.IsTrue("mlp_bias"), "offsets in the feed-forward blocks (mlp_bias)");
        settings.Refuse(settings.IsTrue("use_sliding_window"), "attention to nearby tokens only (sliding_window)");
        settings.Refuse(settings.Has("layer_types") && settings.Part("layer_types").EnumerateArray().Any(kind => kind.GetString() is not "full_attention"), "layers that see only a part of the text (layer_types)");
        settings.Expect("hidden_act", "the activation", "silu");
        return new DecoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = features, Heads = heads, Layers = settings.Number("num_hidden_layers"), HiddenSize = settings.Number("intermediate_size"), MaxLength = settings.Number("max_position_embeddings"),
            RotaryBase = ModelSettings.Real(rotary, "rope_theta") ?? settings.Real("rope_theta") ?? 10000, RotaryScaling = ReadScaling(settings, rotary),
            HeadSize = settings.Has("head_dim") && settings.Number("head_dim") != (float) features / heads ? settings.Number("head_dim") : null,
            NormEpsilon = settings.Real("rms_norm_eps") ?? throw new InvalidDataException($"{settings.Source} has no valid 'rms_norm_eps'."), SeparateOutput = !settings.IsTrue("tie_word_embeddings")
        }, settings.Has("num_key_value_heads") ? settings.Number("num_key_value_heads") : null, WeightMap.Rules([.. LlamaNames(!settings.IsTrue("tie_word_embeddings"))]));
    }

    /// <summary>The names of Llama, which nearly all later families kept.</summary>
    static (string Pattern, string? Replacement)[] LlamaNames(bool hasOutput) => [
        ("rotary_emb\\.inv_freq$", null), ("^lm_head\\.weight$", hasOutput ? "output" : null),
        ("^model\\.embed_tokens\\.weight$", "tokens"), ("^model\\.norm\\.weight$", "norm.scale"), ("^model\\.layers\\.", "layer"),
        ("\\.input_layernorm\\.weight$", ".attentionNorm.scale"), ("\\.post_attention_layernorm\\.weight$", ".feedForwardNorm.scale"),
        ("\\.self_attn\\.q_norm\\.weight$", ".attention.queryNorm.scale"), ("\\.self_attn\\.k_norm\\.weight$", ".attention.keyNorm.scale"),
        ("\\.self_attn\\.q_proj\\.", ".attention.query_"), ("\\.self_attn\\.k_proj\\.", ".attention.key_"), ("\\.self_attn\\.v_proj\\.", ".attention.value_"), ("\\.self_attn\\.o_proj\\.", ".attention.output_"),
        ("\\.mlp\\.gate_proj\\.", ".feedForward.input_"), ("\\.mlp\\.up_proj\\.", ".feedForward.gate_"), ("\\.mlp\\.down_proj\\.", ".feedForward.output_"),
        ("_weight$", "Weights"), ("_bias$", "Bias")
    ];

    static RotaryScaling? ReadScaling(ModelSettings settings, JsonElement rotary) {
        if (rotary.ValueKind is not JsonValueKind.Object) {
            return null;
        }
        string kind = (rotary.TryGetProperty("rope_type", out JsonElement found) || rotary.TryGetProperty("type", out found) ? found.GetString() : null) ?? "";
        if (kind is "default") {
            return null;
        }
        float? factor = Real("factor"), low = Real("low_freq_factor"), high = Real("high_freq_factor"), length = Real("original_max_position_embeddings");
        if (kind is "linear" && factor is > 0) {
            return new RotaryScaling(factor.Value);
        }
        if (kind is "llama3" && factor is > 0 && high > low && length is > 0) {
            return new RotaryScaling(factor.Value) { LowFactor = low, HighFactor = high.Value, OriginalLength = (int) length };
        }
        settings.Refuse(true, $"rotary positions of the kind '{kind}' with these settings (rope_scaling)");
        return null;

        float? Real(string setting) => ModelSettings.Real(rotary, setting);
    }
}
