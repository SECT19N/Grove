using System.Text.Json;
using Grove.Core;
using Grove.IO;
using Grove.Models;
using Grove.Nn;

namespace Grove.Generate;

/// <summary>What the loader needs to know about one published text encoder.</summary>
/// <param name="VocabularySize">Number of token ids.</param>
/// <param name="Options">Sizes and parts of the network.</param>
/// <param name="PaddingId">Token that fills up short texts.</param>
/// <param name="Rename">Turns the published names of the weights into those of <see cref="Bert"/>.</param>
internal sealed record EncoderPlan(int VocabularySize, TransformerOptions Options, int PaddingId, Func<string, string?> Rename) {
    /// <summary>Changes the weights of the file before they are renamed, for example cuts joined ones. Null leaves them.</summary>
    public Func<Dictionary<string, WeightSource>, Dictionary<string, WeightSource>>? Prepare { get; init; }

    /// <summary>Tokens around a text, if the tokenizer file does not name them.</summary>
    public (string? Start, string? End) Around { get; init; } = ("[CLS]", "[SEP]");

    /// <summary>Description as a language model, if the encoder was made from one. Null builds a <see cref="Bert"/>.</summary>
    public DecoderPlan? Decoder { get; init; }

    /// <summary>Whether its positions turn the queries and keys.</summary>
    public bool IsRotary => Decoder?.IsModern ?? (Options.Positions is null ? Options.Rotary : Options.Positions is PositionKind.Rotary);

    /// <summary>Creates the network, still without the published weights.</summary>
    public TokenEncoder CreateNetwork() => Decoder is null ? new Bert(VocabularySize, Options, PaddingId) : (Decoder with { Options = Options }).CreateNetwork(PaddingId);
}

/// <summary>What turns the vectors of all tokens into scores for a few classes: one vector per text, a dense layer, an activation, sometimes a norm, and a last dense layer.</summary>
/// <param name="Dense">Name of the first dense layer in the file.</param>
/// <param name="Activation">Function after it.</param>
/// <param name="Output">Name of the last dense layer.</param>
/// <param name="Pooling">How the vectors of all tokens become one.</param>
/// <param name="Norm">Name of a layer norm before the last dense layer, or null for none.</param>
internal sealed record HeadPlan(string Dense, Func<Tensor, Tensor> Activation, string Output, TextPooling Pooling = TextPooling.First, string? Norm = null);

/// <summary>The families of text encoders that <see cref="TextEncoder"/> can load. To add one, write a function that turns its settings into a plan, and add it to the list. Families of language models need no second description.</summary>
internal static class EncoderFamilies {
    /// <summary>Families by their name in config.json (model_type).</summary>
    public static IReadOnlyDictionary<string, Func<ModelSettings, EncoderPlan>> All { get; } = new Dictionary<string, Func<ModelSettings, EncoderPlan>>(
        DecoderFamilies.All.Select(family => KeyValuePair.Create(family.Key, (ModelSettings settings) => FromDecoder(family.Value(settings), settings)))) {
        ["bert"] = Bert, ["roberta"] = Roberta, ["xlm-roberta"] = Roberta, ["mpnet"] = Mpnet, ["distilbert"] = DistilBert, ["modernbert"] = ModernBert, ["electra"] = Electra, ["albert"] = Albert, ["t5"] = T5,
        ["deberta-v2"] = Deberta, ["nomic_bert"] = Nomic, ["gte"] = Gte
    };

    /// <summary>The same for the last layers of models that sort texts into classes or compare two texts. See <see cref="TextScorer"/>.</summary>
    public static IReadOnlyDictionary<string, Func<ModelSettings, HeadPlan>> Heads { get; } = new Dictionary<string, Func<ModelSettings, HeadPlan>> {
        ["bert"] = _ => new("bert.pooler.dense", values => values.Tanh(), "classifier"),
        ["roberta"] = _ => new("classifier.dense", values => values.Tanh(), "classifier.out_proj"),
        ["xlm-roberta"] = _ => new("classifier.dense", values => values.Tanh(), "classifier.out_proj"),
        ["electra"] = _ => new("classifier.dense", Activations.Gelu, "classifier.out_proj"),
        ["distilbert"] = _ => new("pre_classifier", Activations.Relu, "classifier"),
        ["deberta-v2"] = settings => {
            settings.Expect("pooler_hidden_act", "the activation in the last layers", "gelu");
            return new("pooler.dense", Activations.Gelu, "classifier");
        },
        ["modernbert"] = settings => {
            settings.Expect("classifier_activation", "the activation in the last layers", "gelu");
            settings.Expect("classifier_pooling", "one vector per text with", "cls", "mean");
            return new("head.dense", Activations.Gelu, "classifier", settings.Text("classifier_pooling") is "mean" ? TextPooling.Mean : TextPooling.First, "head.norm");
        }
    };

    /// <summary>A language model that gives its vectors instead of scores for the next token, so it needs no table for writing.</summary>
    static EncoderPlan FromDecoder(DecoderPlan plan, ModelSettings settings)
        => new(plan.VocabularySize, plan.Options with { SeparateOutput = false }, settings.Whole("pad_token_id") ?? settings.Whole("eos_token_id") ?? 0, name => plan.Rename(name) is string own and not "output" ? own : null) {
            Decoder = plan, Around = (null, null),
            Prepare = tensors => {
                // Without the part that writes, the names lose their first word.
                Dictionary<string, WeightSource> named = tensors.ContainsKey("embed_tokens.weight") ? tensors.ToDictionary(entry => "model." + entry.Key, entry => entry.Value) : tensors;
                return plan.Prepare?.Invoke(named) ?? named;
            }
        };

    static EncoderPlan Bert(ModelSettings settings) {
        settings.Expect("position_embedding_type", "positions of the kind", "absolute");
        settings.Expect("hidden_act", "the activation", "gelu");
        return new EncoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = settings.Number("hidden_size"), Heads = settings.Number("num_attention_heads"), Layers = settings.Number("num_hidden_layers"), HiddenSize = settings.Number("intermediate_size"),
            MaxLength = settings.Number("max_position_embeddings"), NormsLast = true, Dropout = settings.Real("hidden_dropout_prob") ?? 0, NormEpsilon = settings.Real("layer_norm_eps") ?? 1e-12f,
            Segments = settings.Whole("type_vocab_size") ?? 2
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules([("^bert\\.", ""), .. BertNames]));
    }

    /// <summary>BERT with one kind of text, and with positions that are counted from after the padding token.</summary>
    static EncoderPlan Roberta(ModelSettings settings) => CountedFromPadding(Bert(settings) with { Rename = WeightMap.Rules([("^roberta\\.", ""), ("^lm_head\\.", null), .. BertNames]) }, settings);

    /// <summary>Like RoBERTa, but without kinds of texts. All layers share what they learned about the distance between two tokens.</summary>
    static EncoderPlan Mpnet(ModelSettings settings) {
        EncoderPlan plan = Bert(settings);
        return CountedFromPadding(plan with {
            Options = plan.Options with { Segments = 0, DistanceGroups = settings.Whole("relative_attention_num_buckets") ?? 32 },
            Rename = WeightMap.Rules([
                ("^mpnet\\.", ""), ("^lm_head\\.", null), ("^encoder\\.relative_attention_bias\\.weight$", "distances"), ("\\.attn\\.q\\.", ".self.query."), ("\\.attn\\.k\\.", ".self.key."), ("\\.attn\\.v\\.", ".self.value."),
                ("\\.attn\\.o\\.", ".output.dense."), ("\\.attention\\.LayerNorm", ".attention.output.LayerNorm"), .. BertNames
            ])
        }, settings);
    }

    /// <summary>A smaller BERT without kinds of texts, and with other names for everything.</summary>
    static EncoderPlan DistilBert(ModelSettings settings) {
        settings.Expect("activation", "the activation", "gelu");
        return new EncoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = settings.Number("dim"), Heads = settings.Number("n_heads"), Layers = settings.Number("n_layers"), HiddenSize = settings.Number("hidden_dim"), MaxLength = settings.Number("max_position_embeddings"),
            NormsLast = true, Dropout = settings.Real("dropout") ?? 0, NormEpsilon = 1e-12f, Segments = 0
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules([
            ("^distilbert\\.", ""), ("^(vocab_(transform|layer_norm|projector)|pre_classifier)\\.", null), ("^transformer\\.", "encoder."), ("\\.q_lin\\.", ".self.query."), ("\\.k_lin\\.", ".self.key."), ("\\.v_lin\\.", ".self.value."), ("\\.out_lin\\.", ".output.dense."),
            ("\\.sa_layer_norm\\.", ".attention.output.LayerNorm."), ("\\.output_layer_norm\\.", ".output.LayerNorm."), ("\\.ffn\\.lin1\\.", ".intermediate.dense."), ("\\.ffn\\.lin2\\.", ".output.dense."), .. BertNames
        ]));
    }

    /// <summary>Rotary positions, gated blocks, and only every third layer sees the whole text.</summary>
    static EncoderPlan ModernBert(ModelSettings settings) {
        settings.Expect("hidden_activation", "the activation", "gelu");
        foreach (string setting in new[] { "attention_bias", "mlp_bias", "norm_bias" }) {
            settings.Refuse(settings.IsTrue(setting), $"offsets in the layers ({setting})");
        }
        int layers = settings.Number("num_hidden_layers"), wholeEvery = settings.Whole("global_attn_every_n_layers") ?? 3;
        string[]? kinds = settings.Has("layer_types") ? [.. settings.Part("layer_types").EnumerateArray().Select(kind => kind.GetString() ?? "")] : null;
        LayerAttention near = new(settings.Number("local_attention") / 2 + 1, settings.RotaryBaseOf("sliding_attention") ?? settings.Real("local_rope_theta") ?? 10000) { RotaryScaling = RotaryRecipes.ReadKind(settings, "sliding_attention") };
        return new EncoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = settings.Number("hidden_size"), Heads = settings.Number("num_attention_heads"), Layers = layers, HiddenSize = settings.Number("intermediate_size"), MaxLength = settings.Number("max_position_embeddings"),
            Dropout = settings.Real("mlp_dropout") ?? 0, NormEpsilon = settings.Real("norm_eps") ?? 1e-5f, Segments = 0, Rotary = true, RotaryBase = settings.RotaryBaseOf("full_attention") ?? settings.Real("global_rope_theta") ?? 160000, RotaryScaling = RotaryRecipes.ReadKind(settings, "full_attention"),
            Activation = FeedForwardActivation.Gelu, Details = new LayerDetails { Norm = NormKind.LayerWithoutShift },
            LayerAttentions = [.. Enumerable.Range(0, layers).Select(layer => (kinds is null ? layer % wholeEvery is 0 : kinds[layer] is "full_attention") ? new LayerAttention() : near)]
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules(
            ("^model\\.", ""), ("^(head|decoder|classifier)\\.", null), ("^embeddings\\.tok_embeddings\\.weight$", "tokens"), ("^embeddings\\.norm\\.weight$", "tokenNorm.scale"), ("^final_norm\\.weight$", "norm.scale"), ("^layers\\.", "layer"),
            ("\\.attn_norm\\.weight$", ".attentionNorm.scale"), ("\\.mlp_norm\\.weight$", ".feedForwardNorm.scale"), ("\\.attn\\.Wo\\.weight$", ".attention.outputWeights"), ("\\.mlp\\.Wo\\.weight$", ".feedForward.outputWeights"))) {
            Prepare = tensors => WeightMap.Split(WeightMap.Split(tensors, "\\.attn\\.Wqkv\\.weight$", ".attention.queryWeights", ".attention.keyWeights", ".attention.valueWeights"), "\\.mlp\\.Wi\\.weight$", ".feedForward.inputWeights", ".feedForward.gateWeights")
        };
    }

    /// <summary>BERT with token vectors that can be smaller than the network.</summary>
    static EncoderPlan Electra(ModelSettings settings) {
        EncoderPlan plan = Bert(settings);
        return plan with {
            Options = plan.Options with { TokenSize = SmallerTokens(settings) },
            Rename = WeightMap.Rules([("^electra\\.", ""), ("^(discriminator|generator)_\\w+\\.", null), ("^embeddings_project\\.weight$", "tokenMapWeights"), ("^embeddings_project\\.bias$", "tokenMapBias"), .. BertNames])
        };
    }

    /// <summary>BERT whose layers all use the same weights, also with smaller token vectors.</summary>
    static EncoderPlan Albert(ModelSettings settings) {
        settings.Expect("position_embedding_type", "positions of the kind", "absolute");
        settings.Expect("hidden_act", "the activation", "gelu_new", "gelu");
        settings.Refuse(settings.Whole("inner_group_num") is not (null or 1), "several layers in a group (inner_group_num)");
        return new EncoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = settings.Number("hidden_size"), Heads = settings.Number("num_attention_heads"), Layers = settings.Number("num_hidden_layers"), HiddenSize = settings.Number("intermediate_size"),
            MaxLength = settings.Number("max_position_embeddings"), NormsLast = true, Dropout = settings.Real("hidden_dropout_prob") ?? 0, NormEpsilon = settings.Real("layer_norm_eps") ?? 1e-12f,
            Segments = settings.Whole("type_vocab_size") ?? 2, Activation = settings.Text("hidden_act") is "gelu" ? FeedForwardActivation.Gelu : FeedForwardActivation.GeluTanh,
            TokenSize = SmallerTokens(settings), DistinctLayers = settings.Whole("num_hidden_groups") ?? 1
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules([
            ("^albert\\.", ""), ("^(predictions|sop_classifier)\\.", null), ("^encoder\\.embedding_hidden_mapping_in\\.weight$", "tokenMapWeights"), ("^encoder\\.embedding_hidden_mapping_in\\.bias$", "tokenMapBias"),
            ("^encoder\\.albert_layer_groups\\.(\\d+)\\.albert_layers\\.0\\.", "encoder.layer.$1."), ("\\.attention\\.(query|key|value)\\.", ".attention.self.$1."), ("\\.attention\\.(dense|LayerNorm)\\.", ".attention.output.$1."),
            ("\\.full_layer_layer_norm\\.", ".output.LayerNorm."), ("\\.ffn\\.", ".intermediate.dense."), ("\\.ffn_output\\.", ".output.dense."), .. BertNames
        ]));
    }

    /// <summary>The half of T5 that reads. It knows places only by the distances between tokens, and all layers share what they learned about these. Its attention does not divide the scores by anything.</summary>
    static EncoderPlan T5(ModelSettings settings) {
        settings.Expect("feed_forward_proj", "feed-forward blocks of the kind", "relu", "gated-gelu");
        bool isGated = settings.Text("feed_forward_proj") is "gated-gelu";
        return new EncoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = settings.Number("d_model"), Heads = settings.Number("num_heads"), HeadSize = settings.Number("d_kv"), Layers = settings.Number("num_layers"), HiddenSize = settings.Number("d_ff"), MaxLength = settings.Whole("n_positions") ?? 512,
            Dropout = settings.Real("dropout_rate") ?? 0, NormEpsilon = settings.Real("layer_norm_epsilon") ?? 1e-6f, Segments = 0, Positions = PositionKind.None, Gated = isGated,
            Activation = isGated ? FeedForwardActivation.GeluTanh : FeedForwardActivation.Relu, Details = new LayerDetails { Norm = NormKind.Rms, FeedForwardBias = false, AttentionScale = 1 },
            DistanceGroups = settings.Whole("relative_attention_num_buckets") ?? 32, FarthestDistance = settings.Whole("relative_attention_max_distance") ?? 128
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules(
            ("^(decoder|lm_head)\\.", null), ("^(shared|encoder\\.embed_tokens)\\.weight$", "tokens"), ("^encoder\\.final_layer_norm\\.weight$", "norm.scale"), ("\\.SelfAttention\\.relative_attention_bias\\.weight$", ".distances"),
            ("^encoder\\.block\\.0\\.layer\\.0\\.distances$", "distances"), ("^encoder\\.block\\.", "layer"), ("\\.layer\\.0\\.layer_norm\\.weight$", ".attentionNorm.scale"), ("\\.layer\\.1\\.layer_norm\\.weight$", ".feedForwardNorm.scale"),
            ("\\.layer\\.0\\.SelfAttention\\.q\\.weight$", ".attention.queryWeights"), ("\\.layer\\.0\\.SelfAttention\\.k\\.weight$", ".attention.keyWeights"), ("\\.layer\\.0\\.SelfAttention\\.v\\.weight$", ".attention.valueWeights"),
            ("\\.layer\\.0\\.SelfAttention\\.o\\.weight$", ".attention.outputWeights"), ("\\.layer\\.1\\.DenseReluDense\\.wi_0\\.weight$", ".feedForward.inputWeights"), ("\\.layer\\.1\\.DenseReluDense\\.wi_1\\.weight$", ".feedForward.gateWeights"),
            ("\\.layer\\.1\\.DenseReluDense\\.wi\\.weight$", ".feedForward.layers.0.weights"), ("\\.layer\\.1\\.DenseReluDense\\.wo\\.weight$", isGated ? ".feedForward.outputWeights" : ".feedForward.layers.1.weights"))) {
            Around = (null, "</s>"),
            // Some files hold the table of tokens twice.
            Prepare = tensors => tensors.ContainsKey("shared.weight") ? tensors.Where(entry => entry.Key is not "encoder.embed_tokens.weight").ToDictionary() : tensors
        };
    }

    /// <summary>BERT whose attention also compares contents with distances. This is version 3, and version 2 where it has the same parts.</summary>
    static EncoderPlan Deberta(ModelSettings settings) {
        EncoderPlan plan = Bert(settings);
        JsonElement kinds = settings.Part("pos_att_type");
        string[] compared = kinds.ValueKind is JsonValueKind.Array ? [.. kinds.EnumerateArray().Select(kind => kind.GetString() ?? "")] : settings.Text("pos_att_type")?.Split('|') ?? [];
        settings.Refuse(!settings.IsTrue("relative_attention"), "attention without distances (relative_attention)");
        settings.Refuse(!compared.Order(StringComparer.Ordinal).SequenceEqual(["c2p", "p2c"]), $"distances of the kind '{string.Join('|', compared)}' (pos_att_type)");
        settings.Refuse(!settings.IsTrue("share_att_key"), "own weights for the distances (share_att_key)");
        settings.Refuse(settings.Text("norm_rel_ebd") is not "layer_norm", "distances without a norm (norm_rel_ebd)");
        settings.Refuse(settings.Flag("position_biased_input", true), "learned positions besides the distances (position_biased_input)");
        settings.Refuse(settings.Whole("conv_kernel_size") is > 0, "a convolution after the first layer (conv_kernel_size)");
        settings.Refuse(settings.Whole("position_buckets") is not > 0, "distances that are not in groups (position_buckets)");
        settings.Refuse(settings.Has("attention_head_size") || SmallerTokens(settings) is not null, "other sizes for heads or tokens (attention_head_size, embedding_size)");
        return plan with {
            Options = plan.Options with {
                Segments = settings.Whole("type_vocab_size") ?? 0, Positions = PositionKind.None, DistanceVectors = 2 * (settings.Whole("position_buckets") ?? 256),
                FarthestDistance = settings.Whole("max_relative_positions") is int own and > 0 ? own : plan.Options.MaxLength
            },
            Rename = WeightMap.Rules([
                ("^deberta\\.", ""), ("^(lm|mask)_predictions\\.", null), ("^encoder\\.rel_embeddings\\.weight$", "distanceVectors"), ("^encoder\\.LayerNorm\\.", "distanceNorm."), ("^distanceNorm\\.weight$", "distanceNorm.scale"), ("^distanceNorm\\.bias$", "distanceNorm.shift"),
                ("\\.self\\.(query|key|value)_proj\\.", ".self.$1."), .. BertNames
            ])
        };
    }

    /// <summary>BERT with rotary positions and gated blocks, and without offsets.</summary>
    static EncoderPlan Nomic(ModelSettings settings) {
        settings.Expect("activation_function", "the activation", "swiglu");
        foreach (string setting in new[] { "prenorm", "causal", "parallel_block", "qkv_proj_bias", "mlp_fc1_bias", "mlp_fc2_bias", "use_rms_norm" }) {
            settings.Refuse(settings.IsTrue(setting), $"another kind of layer ({setting})");
        }
        settings.Refuse(settings.Real("rotary_emb_fraction") is not (null or 1), "rotary positions for a part of each head (rotary_emb_fraction)");
        settings.Refuse(settings.Has("rotary_scaling_factor"), "stretched rotary positions (rotary_scaling_factor)");
        return new EncoderPlan(settings.Number("vocab_size"), Turned(settings) with {
            Features = settings.Number("n_embd"), Heads = settings.Number("n_head"), Layers = settings.Number("n_layer"), HiddenSize = settings.Number("n_inner"), MaxLength = settings.Whole("max_trained_positions") ?? settings.Number("n_positions"),
            Dropout = settings.Real("resid_pdrop") ?? 0, NormEpsilon = settings.Real("layer_norm_epsilon") ?? 1e-12f, AttentionBias = false, RotaryBase = ModelSettings.Real(settings.Part("rope_parameters"), "rope_theta") ?? settings.Real("rotary_emb_base") ?? 10000
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules([
            ("^emb_ln\\.", "embeddings.LayerNorm."), ("^encoder\\.layers\\.", "encoder.layer."), ("\\.norm1\\.", ".attention.output.LayerNorm."), ("\\.norm2\\.", ".output.LayerNorm."), ("\\.attn\\.out_proj\\.weight$", ".attention.outputWeights"),
            ("\\.mlp\\.fc12\\.weight$", ".feedForward.inputWeights"), ("\\.mlp\\.fc11\\.weight$", ".feedForward.gateWeights"), ("\\.mlp\\.fc2\\.weight$", ".feedForward.outputWeights"), .. BertNames
        ])) { Prepare = tensors => WeightMap.Split(tensors, "\\.attn\\.Wqkv\\.weight$", ".attention.queryWeights", ".attention.keyWeights", ".attention.valueWeights") };
    }

    /// <summary>The same as Nomic with GELU and with offsets.</summary>
    static EncoderPlan Gte(ModelSettings settings) {
        settings.Expect("hidden_act", "the activation", "gelu");
        JsonElement rotary = settings.Part("rope_parameters");
        RotaryScaling? scaling = RotaryRecipes.Read(settings, rotary);
        return new EncoderPlan(settings.Number("vocab_size"), Turned(settings) with {
            Features = settings.Number("hidden_size"), Heads = settings.Number("num_attention_heads"), Layers = settings.Number("num_hidden_layers"), HiddenSize = settings.Number("intermediate_size"), MaxLength = Math.Max(settings.Number("max_position_embeddings"), (scaling as DynamicScaling)?.LongestText ?? 0),
            Dropout = settings.Real("hidden_dropout_prob") ?? 0, NormEpsilon = settings.Real("layer_norm_eps") ?? 1e-12f, RotaryBase = ModelSettings.Real(rotary, "rope_theta") ?? 10000,
            RotaryScaling = scaling, Activation = FeedForwardActivation.Gelu, Details = new LayerDetails { Norm = NormKind.Layer, FeedForwardBias = true }
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules([
            ("\\.attention\\.o_proj\\.", ".attention.output.dense."), ("\\.attn_ln\\.", ".attention.output.LayerNorm."), ("\\.mlp_ln\\.", ".output.LayerNorm."), ("\\.mlp\\.down_proj\\.weight$", ".feedForward.outputWeights"), ("\\.mlp\\.down_proj\\.bias$", ".feedForward.outputBias"), .. BertNames
        ])) {
            Prepare = tensors => WeightMap.Split(WeightMap.Split(tensors, "\\.attention\\.qkv_proj\\.", ".attention.self.query.", ".attention.self.key.", ".attention.self.value."), "\\.mlp\\.up_gate_proj\\.weight$", ".feedForward.gateWeights", ".feedForward.inputWeights")
        };
    }

    /// <summary>What later relatives of BERT share: the norms stay last, but the positions turn the queries and keys, and the blocks have gates.</summary>
    static TransformerOptions Turned(ModelSettings settings)
        => new() { NormsLast = true, Positions = PositionKind.Rotary, Gated = true, Segments = settings.Whole("type_vocab_size") ?? 0, Details = new LayerDetails { Norm = NormKind.Layer } };

    /// <summary>Size of the token vectors, or null if it is that of the network.</summary>
    static int? SmallerTokens(ModelSettings settings) => settings.Whole("embedding_size") is int own && own != settings.Number("hidden_size") ? own : null;

    /// <summary>The first text position is the one after the number of the padding token. The rows before it are never used, so they are left out.</summary>
    static EncoderPlan CountedFromPadding(EncoderPlan plan, ModelSettings settings) {
        int unused = (settings.Whole("pad_token_id") ?? 1) + 1;
        return plan with {
            PaddingId = unused - 1, Options = plan.Options with { MaxLength = plan.Options.MaxLength - unused }, Around = ("<s>", "</s>"),
            Prepare = tensors => tensors.ToDictionary(entry => entry.Key, entry => entry.Key.EndsWith("embeddings.position_embeddings.weight", StringComparison.Ordinal) && entry.Value.Shape is [int rows, int size] && rows > unused
                ? new WeightSource([rows - unused, size], () => entry.Value.Read().Slice(0, unused, rows)) : entry.Value)
        };
    }

    /// <summary>The names of BERT, which many later families kept.</summary>
    static readonly (string Pattern, string? Replacement)[] BertNames = [
        ("^(pooler|cls|classifier)\\.", null), ("position_ids$", null), ("LayerNorm\\.(weight|gamma)$", "LayerNorm.scale"), ("LayerNorm\\.(bias|beta)$", "LayerNorm.shift"),
        ("^embeddings\\.word_embeddings\\.weight$", "tokens"), ("^embeddings\\.token_type_embeddings\\.weight$", "segments"), ("^embeddings\\.position_embeddings\\.weight$", "positions.table"), ("^embeddings\\.LayerNorm", "norm"),
        ("^encoder\\.layer\\.", "layer"), ("\\.attention\\.output\\.LayerNorm", ".attentionNorm"), ("\\.output\\.LayerNorm", ".feedForwardNorm"),
        ("\\.attention\\.self\\.(query|key|value)\\.", ".attention.$1_"), ("\\.attention\\.output\\.dense\\.", ".attention.output_"), ("_weight$", "Weights"), ("_bias$", "Bias"),
        ("\\.intermediate\\.dense\\.", ".feedForward.layers.0."), ("\\.output\\.dense\\.", ".feedForward.layers.1."), ("\\.weight$", ".weights")
    ];
}
