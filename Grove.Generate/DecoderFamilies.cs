using System.Text.Json;
using System.Text.Json.Nodes;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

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

    /// <summary>The part that reads pictures, or null.</summary>
    public PicturePlan? Pictures { get; init; }

    /// <summary>Creates the network, still without the published weights.</summary>
    /// <param name="paddingId">Token that fills up short texts, or null. Only needed to make vectors.</param>
    public Gpt CreateNetwork(int? paddingId = null) => new(VocabularySize, Options, IsModern, KeyValueHeads, paddingId);
}

/// <summary>What the loader needs to know about the part that reads pictures.</summary>
/// <param name="Options">Sizes of the image network.</param>
/// <param name="Marks">How pictures stand in a conversation.</param>
internal sealed record PicturePlan(SiglipOptions Options, PictureMarks Marks);

/// <summary>The families of language models that <see cref="LanguageModel"/> can load. To add one, write a function that turns its settings into a plan, and add it to the list.</summary>
internal static class DecoderFamilies {
    /// <summary>Families by their name in config.json (model_type).</summary>
    public static IReadOnlyDictionary<string, Func<ModelSettings, DecoderPlan>> All { get; } = new Dictionary<string, Func<ModelSettings, DecoderPlan>> {
        ["llama"] = settings => Llama(settings), ["mistral"] = Mistral, ["qwen2"] = settings => With(Llama(settings), options => options with { QueryBias = true }), ["qwen3"] = settings => With(Llama(settings), options => options with { QueryNorms = true }),
        ["smollm3"] = SmolLm3, ["gemma2"] = settings => Gemma(settings, isSecond: true), ["gemma3_text"] = settings => Gemma(settings, isSecond: false), ["gemma3"] = Gemma3WithPictures, ["phi3"] = Phi3, ["olmo2"] = settings => Olmo2(settings), ["olmo3"] = Olmo3, ["ministral3"] = Ministral3, ["mistral3"] = Mistral3WithPictures, ["olmoe"] = Olmoe, ["granite"] = Granite, ["gpt2"] = Gpt2,
        ["qwen3_moe"] = settings => WithExperts(settings, With(Llama(settings), options => options with { QueryNorms = true }))
    };

    static DecoderPlan With(DecoderPlan plan, Func<TransformerOptions, TransformerOptions> change) => plan with { Options = change(plan.Options) };

    static DecoderPlan WithNames(DecoderPlan plan, params (string Pattern, string? Replacement)[] first) => plan with { Rename = WeightMap.Rules([.. first, .. LlamaNames(plan.Options.SeparateOutput)]) };

    /// <summary>Llama, in which each token sees only the last few thousand.</summary>
    static DecoderPlan Mistral(ModelSettings settings)
        => With(Llama(settings), options => settings.Has("sliding_window") ? options with { Details = new LayerDetails { Window = settings.Number("sliding_window") } } : options);

    /// <summary>Llama, but every fourth layer does not know the positions. In the file, 1 stands for a layer that does.</summary>
    static DecoderPlan SmolLm3(ModelSettings settings) {
        DecoderPlan plan = Llama(settings, isTied: true);
        int interval = settings.Whole("no_rope_layer_interval") ?? 4, layers = plan.Options.Layers;
        bool[] rotary = settings.Has("no_rope_layers") ? [.. settings.Part("no_rope_layers").EnumerateArray().Select(layer => layer.GetInt32() is not 0)] : [.. Enumerable.Range(1, layers).Select(layer => layer % interval is not 0)];
        return With(plan, options => options with { LayerAttentions = [.. rotary.Select(uses => new LayerAttention(Rotary: uses))] });
    }

    /// <summary>Four norms in each layer, gates with GELU, and many layers see only near tokens. In Gemma 2 it is every other one, and all scores have limits. In Gemma 3 most of them do, and they turn their tokens with another base.</summary>
    static DecoderPlan Gemma(ModelSettings settings, bool isSecond) {
        float? scoreLimit = Limit("attn_logit_softcapping", 50), finalLimit = Limit("final_logit_softcapping", 30);
        bool isBoth = settings.IsTrue("use_bidirectional_attention");           // EmbeddingGemma. The window then is for both sides together
        settings.Expect("hidden_activation", "the activation", "gelu_pytorch_tanh");
        DecoderPlan plan = Llama(settings, isTied: true, knowsLayerTypes: true, activation: "gelu_pytorch_tanh");
        int layers = plan.Options.Layers, every = settings.Whole("sliding_window_pattern") ?? settings.Whole("_sliding_window_pattern") ?? (isSecond ? 2 : 6);
        bool[] isNear = settings.Has("layer_types") ? [.. settings.Part("layer_types").EnumerateArray().Select(kind => kind.GetString() is not "full_attention")] : [.. Enumerable.Range(1, layers).Select(layer => layer % every is not 0)];
        LayerAttention near = new(isBoth ? settings.Number("sliding_window") / 2 + 1 : settings.Number("sliding_window"), isSecond ? null : settings.RotaryBaseOf("sliding_attention") ?? settings.Real("rope_local_base_freq") ?? 10000) { RotaryScaling = isSecond ? null : RotaryRecipes.ReadKind(settings, "sliding_attention") };
        return WithNames(With(plan, options => options with {
            BothDirections = isBoth, QueryNorms = !isSecond, ScoreLimit = finalLimit, TokenFactor = MathF.Sqrt(options.Features), Activation = FeedForwardActivation.GeluTanh, LayerAttentions = [.. isNear.Select(own => own ? near : new LayerAttention())],
            RotaryBase = settings.RotaryBaseOf("full_attention") ?? settings.Real("rope_theta") ?? (isSecond ? options.RotaryBase : 1_000_000),
            Details = new LayerDetails { Placement = NormPlacement.Around, AttentionScale = 1 / MathF.Sqrt(settings.Real("query_pre_attn_scalar") ?? 256), ScoreLimit = scoreLimit }
        }), ("\\.post_attention_layernorm\\.weight$", ".attentionOutputNorm.scale"), ("\\.pre_feedforward_layernorm\\.weight$", ".feedForwardNorm.scale"), ("\\.post_feedforward_layernorm\\.weight$", ".feedForwardOutputNorm.scale")) with {
            // The file holds how far each scale is from 1.
            Prepare = tensors => tensors.ToDictionary(entry => entry.Key, entry => entry.Key.EndsWith("norm.weight", StringComparison.Ordinal) ? new WeightSource(entry.Value.Shape, () => entry.Value.Read() + 1f) : entry.Value)
        };

        float? Limit(string setting, float usual) => settings.IsNull(setting) ? null : settings.Real(setting) ?? (isSecond ? usual : null);
    }

    /// <summary>Gemma 3 together with a network for pictures. Both have settings of their own, and the files leave out those with the usual value.</summary>
    static DecoderPlan Gemma3WithPictures(ModelSettings settings) {
        ModelSettings text = settings.Inside("text_config", new JsonObject {
            ["vocab_size"] = 262208, ["hidden_size"] = 2304, ["intermediate_size"] = 9216, ["num_hidden_layers"] = 26, ["num_attention_heads"] = 8, ["num_key_value_heads"] = 4, ["head_dim"] = 256,
            ["max_position_embeddings"] = 131072, ["rms_norm_eps"] = 1e-6, ["query_pre_attn_scalar"] = 256, ["sliding_window"] = 4096
        });
        ModelSettings vision = settings.Inside("vision_config", new JsonObject {
            ["hidden_size"] = 768, ["intermediate_size"] = 3072, ["num_hidden_layers"] = 12, ["num_attention_heads"] = 12, ["image_size"] = 224, ["patch_size"] = 16, ["num_channels"] = 3, ["layer_norm_eps"] = 1e-6
        });
        DecoderPlan plan = Gemma(text, isSecond: false);
        text.Check();
        vision.Expect("hidden_act", "the activation", "gelu_pytorch_tanh");
        vision.Refuse(vision.Real("layer_norm_eps") is not 1e-6f, "another small number in the norms (layer_norm_eps)");
        vision.Refuse(vision.Whole("num_channels") is not 3, "pictures without three colors (num_channels)");
        vision.Check();
        PictureMarks marks = new(settings.Whole("boi_token_index") ?? 255999, settings.Whole("image_token_index") ?? 262144, settings.Whole("eoi_token_index") ?? 256000, settings.Whole("mm_tokens_per_image") ?? 256);
        if (new[] { marks.Beginning, marks.Token, marks.End }.Any(id => id < 0 || id >= plan.VocabularySize)) {
            throw new InvalidDataException($"{settings.Source} names tokens for pictures that the model does not have.");
        }
        Func<Dictionary<string, WeightSource>, Dictionary<string, WeightSource>> prepare = plan.Prepare!;
        return plan with {
            Prepare = tensors => prepare(WithoutPictures(tensors)),
            Pictures = new PicturePlan(new SiglipOptions {
                Features = vision.Number("hidden_size"), HiddenSize = vision.Number("intermediate_size"), Layers = vision.Number("num_hidden_layers"), Heads = vision.Number("num_attention_heads"),
                ImageSize = vision.Number("image_size"), PatchSize = vision.Number("patch_size")
            }, marks)
        };
    }

    /// <summary>The weights for texts of a model that also reads pictures, with the names they have without that part. Older and newer files put its name in different places.</summary>
    static Dictionary<string, WeightSource> WithoutPictures(Dictionary<string, WeightSource> tensors) {
        Func<string, string?> rename = WeightMap.Rules(("(^|\\.)(vision_tower|multi_modal_projector)\\.", null), ("^language_model\\.", ""), ("^model\\.language_model\\.", "model."));
        return tensors.Where(entry => rename(entry.Key) is not null).ToDictionary(entry => rename(entry.Key)!, entry => entry.Value);
    }

    /// <summary>Llama with joined weights. Phi-4 mini turns only the first part of each head by its position.</summary>
    static DecoderPlan Phi3(ModelSettings settings) {
        DecoderPlan plan = Mistral(settings);
        int heads = plan.Options.Heads, shared = plan.KeyValueHeads ?? heads, head = plan.Options.HeadSize ?? plan.Options.Features / heads;
        // The part is a rounded number, so without the small addition 4 of 6 could become 3.
        int turned = (int) (0.001f + head * (settings.Real("partial_rotary_factor") ?? ModelSettings.Real(settings.Part("rope_parameters"), "partial_rotary_factor") ?? 1));
        turned = plan.Options.RotaryScaling is ProportionalScaling ? head : turned;          // this recipe itself leaves pairs out
        if (turned < 2 || turned > head || turned % 2 is not 0) {
            throw new InvalidDataException($"{settings.Source} turns {turned} of {head} numbers of each head (partial_rotary_factor).");
        }
        if (plan.Options.RotaryScaling is LongRopeScaling { LongDivisors.Count: int count } && count != turned / 2) {
            throw new InvalidDataException($"{settings.Source} has {count} factors for {turned / 2} pairs of numbers (rope_scaling).");
        }
        plan = turned == head ? plan : With(plan, options => options with { Details = (options.Details ?? new LayerDetails()) with { RotarySize = turned } });
        return plan with {
            Prepare = tensors => {
                Dictionary<string, WeightSource> parts = [];
                foreach ((string name, WeightSource joined) in WeightMap.Split(tensors, "\\.gate_up_proj\\.", ".gate_proj.", ".up_proj.")) {
                    if (!name.Contains(".qkv_proj.")) {
                        parts.Add(name, joined);
                        continue;
                    }
                    int all = heads + 2 * shared, size = joined.Shape[0] / all;
                    if (joined.Shape[0] % all is not 0) {
                        throw new InvalidDataException($"{name} is [{string.Join(", ", joined.Shape)}], which does not fit {heads} heads.");
                    }
                    foreach ((string part, int start, int count) in new[] { ("q", 0, heads), ("k", heads, shared), ("v", heads + shared, shared) }) {
                        parts.Add(name.Replace(".qkv_proj.", $".{part}_proj."), new WeightSource([count * size, .. joined.Shape[1..]], () => joined.Read().Slice(0, start * size, (start + count) * size)));
                    }
                }
                return parts;
            }
        };
    }

    /// <summary>Llama with the norms after each block, and with norms for all queries and all keys together.</summary>
    static DecoderPlan Olmo2(ModelSettings settings, bool knowsLayerTypes = false)
        => WithNames(With(Llama(settings, knowsLayerTypes: knowsLayerTypes), options => options with { QueryNorms = true, Details = new LayerDetails { Placement = NormPlacement.AfterBlock, JointQueryNorms = true } }),
                     ("\\.post_attention_layernorm\\.weight$", ".attentionNorm.scale"), ("\\.post_feedforward_layernorm\\.weight$", ".feedForwardNorm.scale"));

    /// <summary>OLMo 2, but three of four layers see only near tokens. Those do not stretch their positions.</summary>
    static DecoderPlan Olmo3(ModelSettings settings) {
        string[] kinds = settings.Has("layer_types") ? [.. settings.Part("layer_types").EnumerateArray().Select(kind => kind.GetString() ?? "")] : [.. Enumerable.Range(1, settings.Number("num_hidden_layers")).Select(layer => layer % 4 is 0 ? "full_attention" : "sliding_attention")];
        settings.Refuse(kinds.Any(kind => kind is not ("full_attention" or "sliding_attention")), "other kinds of layers (layer_types)");
        return With(Olmo2(settings, knowsLayerTypes: true), options => {
            LayerAttention near = new(settings.Whole("sliding_window") ?? 4096, settings.RotaryBaseOf("sliding_attention") ?? options.RotaryBase) { RotaryScaling = RotaryRecipes.ReadKind(settings, "sliding_attention") };
            return options with { LayerAttentions = [.. kinds.Select(kind => kind is "full_attention" ? new LayerAttention() : near)] };
        });
    }

    /// <summary>Llama whose queries grow with their place in the text.</summary>
    static DecoderPlan Ministral3(ModelSettings settings) {
        JsonElement rotary = settings.Part("rope_parameters");
        DecoderPlan plan = Llama(settings, knowsGrowth: true);
        float rate = ModelSettings.Real(rotary, "llama_4_scaling_beta") ?? 0;
        int? window = settings.Has("sliding_window") ? settings.Number("sliding_window") : null, every = settings.Whole("original_max_position_embeddings") ?? (int?) ModelSettings.Real(rotary, "original_max_position_embeddings");
        settings.Refuse(rate > 0 && every is not > 0, "queries that grow without a length (original_max_position_embeddings)");
        LayerDetails details = new() { Window = window, QueryGrowth = rate > 0 && every > 0 ? new QueryGrowth(rate, every.Value) : null };
        return With(plan, options => options with { Details = details });
    }

    /// <summary>Ministral 3 as it is published, together with a network for pictures. Only the part for texts is loaded.</summary>
    static DecoderPlan Mistral3WithPictures(ModelSettings settings) {
        ModelSettings text = settings.Inside("text_config", []);
        settings.Refuse(text.Type is not "ministral3", $"a text part of the type '{text.Type}' (text_config)");
        settings.Refuse(settings.Has("quantization_config"), "weights that are already packed (quantization_config). Use the files with 16 bits, such as those of the Base models, or a GGUF file");
        settings.Check();
        DecoderPlan plan = Ministral3(text);
        text.Check();
        return plan with { Prepare = WithoutPictures };
    }

    /// <summary>Llama with experts, and with norms for all queries and all keys together.</summary>
    static DecoderPlan Olmoe(ModelSettings settings) {
        settings.Refuse(settings.Has("clip_qkv"), "cut queries, keys and values (clip_qkv)");
        return WithExperts(settings, With(Llama(settings), options => options with { QueryNorms = true, Details = new LayerDetails { JointQueryNorms = true } }));
    }

    /// <summary>Puts several feed-forward blocks in each layer. The names of their weights are the same in all families.</summary>
    static DecoderPlan WithExperts(ModelSettings settings, DecoderPlan plan) {
        settings.Refuse(settings.Part("mlp_only_layers") is { ValueKind: JsonValueKind.Array } single && single.GetArrayLength() > 0, "layers without experts (mlp_only_layers)");
        settings.Refuse(settings.Whole("decoder_sparse_step") is not (null or 1), "experts in only some layers (decoder_sparse_step)");
        LayerExperts experts = new(settings.Number("num_experts"), settings.Number("num_experts_per_tok"), settings.IsTrue("norm_topk_prob"));
        if (experts.PerToken > experts.Count) {
            throw new InvalidDataException($"{settings.Source} wants {experts.PerToken} of {experts.Count} experts for each token (num_experts_per_tok).");
        }
        return With(plan, options => options with {
            HiddenSize = settings.Has("moe_intermediate_size") ? settings.Number("moe_intermediate_size") : options.HiddenSize, Details = (options.Details ?? new LayerDetails()) with { Experts = experts }
        });
    }

    /// <summary>Llama with four fixed factors.</summary>
    static DecoderPlan Granite(ModelSettings settings) => With(Llama(settings), options => options with {
        TokenFactor = settings.Real("embedding_multiplier") ?? 1, ScoreFactor = 1 / (settings.Real("logits_scaling") ?? 1),
        Details = new LayerDetails { AttentionScale = settings.Real("attention_multiplier") ?? 1, OutputFactor = settings.Real("residual_multiplier") ?? 1 }
    });

    /// <summary>The older design, with learned positions, joined weights, and matrices that are stored the other way round.</summary>
    static DecoderPlan Gpt2(ModelSettings settings) {
        settings.Expect("activation_function", "the activation", "gelu_new", "gelu_pytorch_tanh");
        settings.Refuse(settings.IsTrue("scale_attn_by_inverse_layer_idx"), "scores that depend on the layer (scale_attn_by_inverse_layer_idx)");
        settings.Refuse(!settings.Flag("scale_attn_weights", true), "attention without scaling (scale_attn_weights)");
        int features = settings.Number("n_embd");
        bool isTied = settings.Flag("tie_word_embeddings", true);
        return new DecoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = features, Heads = settings.Number("n_head"), Layers = settings.Number("n_layer"), HiddenSize = settings.Has("n_inner") ? settings.Number("n_inner") : 4 * features, MaxLength = settings.Number("n_positions"),
            NormEpsilon = settings.Real("layer_norm_epsilon") ?? 1e-5f, QueryBias = true, OutputBias = true, Activation = FeedForwardActivation.GeluTanh, SeparateOutput = !isTied
        }, null, WeightMap.Rules(
            ("^lm_head\\.weight$", isTied ? null : "output"), ("^transformer\\.", ""), ("\\.attn\\.(masked_)?bias$", null), ("^wte\\.weight$", "tokens"), ("^wpe\\.weight$", "positions.table"), ("^ln_f\\.", "norm."), ("^h\\.", "layer"),
            ("\\.ln_1\\.", ".attentionNorm."), ("\\.ln_2\\.", ".feedForwardNorm."), ("([nN]orm)\\.weight$", "$1.scale"), ("([nN]orm)\\.bias$", "$1.shift"),
            ("\\.attn\\.(query|key|value)\\.", ".attention.$1_"), ("\\.attn\\.c_proj\\.", ".attention.output_"), ("_weight$", "Weights"), ("_bias$", "Bias"),
            ("\\.mlp\\.c_fc\\.", ".feedForward.layers.0."), ("\\.mlp\\.c_proj\\.", ".feedForward.layers.1."), ("\\.weight$", ".weights"))) {
            IsModern = false,
            Prepare = tensors => WeightMap.Split(tensors.ToDictionary(entry => entry.Key, entry => entry.Value.Shape is [int inputs, int outputs] && (entry.Key.Contains(".c_") && entry.Key.EndsWith(".weight", StringComparison.Ordinal))
                ? new WeightSource([outputs, inputs], () => entry.Value.Read().T) : entry.Value), "\\.attn\\.c_attn\\.", ".attn.query.", ".attn.key.", ".attn.value.")
        };
    }

    /// <summary>Settings that all families after Llama share.</summary>
    /// <param name="settings">Content of config.json.</param>
    /// <param name="isTied">Whether one table reads and writes tokens if the file does not say so.</param>
    /// <param name="knowsLayerTypes">The family has layers of several kinds and takes care of them.</param>
    /// <param name="activation">Function in the feed-forward blocks. The family sets it in the plan.</param>
    /// <param name="knowsGrowth">The family takes care of queries that grow with their place.</param>
    static DecoderPlan Llama(ModelSettings settings, bool isTied = false, bool knowsLayerTypes = false, string activation = "silu", bool knowsGrowth = false) {
        isTied = settings.Flag("tie_word_embeddings", isTied);
        int features = settings.Number("hidden_size"), heads = settings.Number("num_attention_heads");
        // Newer files keep everything about rotary positions in one place, and the base is in there too.
        JsonElement rotary = settings.Has("rope_parameters") ? settings.Part("rope_parameters") : settings.Part("rope_scaling");
        rotary = knowsLayerTypes && rotary.ValueKind is JsonValueKind.Object && rotary.TryGetProperty("full_attention", out JsonElement whole) ? whole : rotary;
        settings.Refuse(settings.IsTrue("attention_bias"), "offsets in the attention output (attention_bias)");
        settings.Refuse(settings.IsTrue("mlp_bias"), "offsets in the feed-forward blocks (mlp_bias)");
        settings.Refuse(settings.IsTrue("use_sliding_window"), "attention to nearby tokens only (sliding_window)");
        settings.Refuse(!knowsLayerTypes && settings.Has("layer_types") && settings.Part("layer_types").EnumerateArray().Any(kind => kind.GetString() is not "full_attention"), "layers that see only a part of the text (layer_types)");
        settings.Refuse(!knowsGrowth && ModelSettings.Real(rotary, "llama_4_scaling_beta") > 0, "queries that grow with their place (llama_4_scaling_beta)");
        settings.Expect("hidden_act", "the activation", activation);
        RotaryScaling? scaling = RotaryRecipes.Read(settings, rotary);
        return new DecoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = features, Heads = heads, Layers = settings.Number("num_hidden_layers"), HiddenSize = settings.Number("intermediate_size"), MaxLength = Math.Max(settings.Number("max_position_embeddings"), (scaling as DynamicScaling)?.LongestText ?? 0),
            RotaryBase = ModelSettings.Real(rotary, "rope_theta") ?? settings.Real("rope_theta") ?? 10000, RotaryScaling = scaling,
            HeadSize = settings.Has("head_dim") && settings.Number("head_dim") != (float) features / heads ? settings.Number("head_dim") : null,
            NormEpsilon = settings.Real("rms_norm_eps") ?? throw new InvalidDataException($"{settings.Source} has no valid 'rms_norm_eps'."), SeparateOutput = !isTied
        }, settings.Has("num_key_value_heads") ? settings.Number("num_key_value_heads") : null, WeightMap.Rules(LlamaNames(!isTied)));
    }

    /// <summary>The names of Llama, which nearly all later families kept.</summary>
    static (string Pattern, string? Replacement)[] LlamaNames(bool hasOutput) => [
        ("rotary_emb\\.inv_freq$", null), ("^lm_head\\.weight$", hasOutput ? "output" : null),
        ("^model\\.embed_tokens\\.weight$", "tokens"), ("^model\\.norm\\.weight$", "norm.scale"), ("^model\\.layers\\.", "layer"),
        ("\\.input_layernorm\\.weight$", ".attentionNorm.scale"), ("\\.post_attention_layernorm\\.weight$", ".feedForwardNorm.scale"),
        ("\\.self_attn\\.q_norm\\.weight$", ".attention.queryNorm.scale"), ("\\.self_attn\\.k_norm\\.weight$", ".attention.keyNorm.scale"),
        ("\\.self_attn\\.q_proj\\.", ".attention.query_"), ("\\.self_attn\\.k_proj\\.", ".attention.key_"), ("\\.self_attn\\.v_proj\\.", ".attention.value_"), ("\\.self_attn\\.o_proj\\.", ".attention.output_"),
        ("\\.mlp\\.gate_proj\\.", ".feedForward.input_"), ("\\.mlp\\.up_proj\\.", ".feedForward.gate_"), ("\\.mlp\\.down_proj\\.", ".feedForward.output_"),
        ("\\.mlp\\.gate\\.weight$", ".feedForward.routerWeights"), ("\\.mlp\\.experts\\.(\\d+)\\.", ".feedForward.expert$1."),
        ("(\\.expert\\d+)\\.gate_proj\\.", "$1.input_"), ("(\\.expert\\d+)\\.up_proj\\.", "$1.gate_"), ("(\\.expert\\d+)\\.down_proj\\.", "$1.output_"),
        ("_weight$", "Weights"), ("_bias$", "Bias")
    ];
}
