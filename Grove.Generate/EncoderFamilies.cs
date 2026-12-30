using Grove.IO;
using Grove.Models;

namespace Grove.Generate;

/// <summary>What the loader needs to know about one published text encoder.</summary>
/// <param name="VocabularySize">Number of token ids.</param>
/// <param name="Options">Sizes and parts of the network.</param>
/// <param name="PaddingId">Token that fills up short texts.</param>
/// <param name="Rename">Turns the published names of the weights into those of <see cref="Bert"/>.</param>
internal sealed record EncoderPlan(int VocabularySize, TransformerOptions Options, int PaddingId, Func<string, string?> Rename);

/// <summary>The families of text encoders that <see cref="TextEncoder"/> can load. To add one, write a function that turns its settings into a plan, and add it to the list.</summary>
internal static class EncoderFamilies {
    /// <summary>Families by their name in config.json (model_type).</summary>
    public static IReadOnlyDictionary<string, Func<ModelSettings, EncoderPlan>> All { get; } = new Dictionary<string, Func<ModelSettings, EncoderPlan>> { ["bert"] = Bert };

    static EncoderPlan Bert(ModelSettings settings) {
        settings.Expect("position_embedding_type", "positions of the kind", "absolute");
        settings.Expect("hidden_act", "the activation", "gelu");
        return new EncoderPlan(settings.Number("vocab_size"), new TransformerOptions {
            Features = settings.Number("hidden_size"), Heads = settings.Number("num_attention_heads"), Layers = settings.Number("num_hidden_layers"), HiddenSize = settings.Number("intermediate_size"),
            MaxLength = settings.Number("max_position_embeddings"), NormsLast = true, Dropout = settings.Real("hidden_dropout_prob") ?? 0, NormEpsilon = settings.Real("layer_norm_eps") ?? 1e-12f
        }, settings.Whole("pad_token_id") ?? 0, WeightMap.Rules([("^bert\\.", ""), .. BertNames]));
    }

    /// <summary>The names of BERT, which many later families kept.</summary>
    static readonly (string Pattern, string? Replacement)[] BertNames = [
        ("^(pooler|cls)\\.", null), ("position_ids$", null), ("LayerNorm\\.(weight|gamma)$", "LayerNorm.scale"), ("LayerNorm\\.(bias|beta)$", "LayerNorm.shift"),
        ("^embeddings\\.word_embeddings\\.weight$", "tokens"), ("^embeddings\\.token_type_embeddings\\.weight$", "segments"), ("^embeddings\\.position_embeddings\\.weight$", "positions.table"), ("^embeddings\\.LayerNorm", "norm"),
        ("^encoder\\.layer\\.", "layer"), ("\\.attention\\.output\\.LayerNorm", ".attentionNorm"), ("\\.output\\.LayerNorm", ".feedForwardNorm"),
        ("\\.attention\\.self\\.(query|key|value)\\.", ".attention.$1_"), ("\\.attention\\.output\\.dense\\.", ".attention.output_"), ("_weight$", "Weights"), ("_bias$", "Bias"),
        ("\\.intermediate\\.dense\\.", ".feedForward.layers.0."), ("\\.output\\.dense\\.", ".feedForward.layers.1."), ("\\.weight$", ".weights")
    ];
}
