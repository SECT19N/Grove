using Grove.Core;
using Grove.IO;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Sizes of a <see cref="Siglip"/> model. The defaults are those of SigLIP 2 Base with 16-pixel patches.</summary>
public sealed record SiglipOptions {
    /// <summary>Length of the vector for each image and text.</summary>
    public int Features { get; init; } = 768;

    /// <summary>Number of attention heads.</summary>
    public int Heads { get; init; } = 12;

    /// <summary>Number of layers in each of the two parts.</summary>
    public int Layers { get; init; } = 12;

    /// <summary>Hidden size of the feed-forward blocks.</summary>
    public int HiddenSize { get; init; } = 3072;

    /// <summary>Height and width of the images.</summary>
    public int ImageSize { get; init; } = 224;

    /// <summary>Side of each patch.</summary>
    public int PatchSize { get; init; } = 16;

    /// <summary>Number of different text tokens.</summary>
    public int VocabularySize { get; init; } = 256000;

    /// <summary>Every text is padded or cut to this many tokens.</summary>
    public int TextLength { get; init; } = 64;
}

/// <summary>Tells how well texts describe images, without training on your classes. One part turns images into vectors and another does the same for texts. Vectors that fit together point the same way.</summary>
/// <remarks>
/// <para>Use it to sort or search photos by descriptions, without training.</para>
/// <para>The inputs are "images", [images, 3, height, width] with values from 0 to 1, and "texts", token ids shaped [texts, length].
/// The outputs are "scores", [images, texts], and the vectors as "images" and "texts". The sigmoid of a score is the chance that the two belong together.
/// The parts are called "vision" and "text", so <see cref="Compression.Quantize(Module, Func{string, NumberType})"/> can treat them differently. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="Siglip" /></example>
public sealed class Siglip : MultiModule {
    const float Epsilon = 1e-6f;
    private readonly VisionPart vision;
    private readonly TextPart text;
    private Parameter? scale;
    private Parameter? shift;

    /// <summary>Creates the network with random weights.</summary>
    /// <param name="options">Sizes, or null for those of SigLIP 2 Base.</param>
    public Siglip(SiglipOptions? options = null) {
        Options = options ?? new SiglipOptions();
        Remember(new { options = Options });
        vision = AddChild(new VisionPart(Options), "vision");
        text = AddChild(new TextPart(Options), "text");
    }

    /// <summary>Sizes of the network.</summary>
    public SiglipOptions Options { get; }

    /// <summary>Turns images into vectors of length 1. Keep them to compare the same images with other texts later.</summary>
    /// <param name="images">Values from 0 to 1, [images, 3, height, width].</param>
    /// <returns>Vectors shaped [images, features].</returns>
    public Tensor EmbedImages(Tensor images) => ToLengthOne(vision.Forward(images));

    /// <summary>Turns texts into vectors of length 1.</summary>
    /// <param name="tokens">Token ids, [texts, length].</param>
    /// <returns>Vectors shaped [texts, features].</returns>
    public Tensor EmbedTexts(Tensor tokens) => ToLengthOne(text.Forward(tokens));

    /// <summary>Compares every image with every text.</summary>
    /// <param name="images">Result of <see cref="EmbedImages"/>.</param>
    /// <param name="texts">Result of <see cref="EmbedTexts"/>.</param>
    /// <returns>Scores shaped [images, texts]. Their sigmoid is the chance that the two belong together.</returns>
    public Tensor Compare(Tensor images, Tensor texts) {
        scale ??= AddParameter("scale", Tensor.Full(MathF.Log(10), 1));
        shift ??= AddParameter("shift", Tensor.Full(-10, 1));
        return images.MatMul(texts.T) * scale.Value.Exp() + shift.Value;
    }

    /// <summary>Compares images with one text, to see with a heatmap which part of a photo fits it.</summary>
    /// <param name="tokens">Token ids of one text, [length] or [1, length].</param>
    /// <returns>A function from one image to its score.</returns>
    public Func<Tensor, Tensor> ScoreOf(Tensor tokens) {
        tokens = tokens.Rank is 1 ? tokens.Unsqueeze(0) : tokens;
        if (tokens.Size(0) is not 1) {
            throw new ArgumentException("Give one text.", nameof(tokens));
        }
        using IDisposable pause = Autograd.NoGrad();
        Tensor text = EmbedTexts(tokens);
        return images => Compare(EmbedImages(images), text);
    }

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
        Tensor images = EmbedImages(inputs["images"]), texts = EmbedTexts(inputs["texts"]);
        return new Dictionary<string, Tensor> { ["scores"] = Compare(images, texts), ["images"] = images, ["texts"] = texts };
    }

    /// <summary>Creates all weights by running the model once.</summary>
    public void Build() => Build(new Dictionary<string, Tensor> { ["images"] = Tensor.Zeros(1, 3, Options.ImageSize, Options.ImageSize), ["texts"] = Tensor.Zeros(1, Options.TextLength) });

    /// <summary>Builds the network and fills it from a safetensors file with the published names.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="options">Sizes, or null for those of SigLIP 2 Base.</param>
    /// <returns>The network.</returns>
    public static Siglip Load(string path, SiglipOptions? options = null) {
        Siglip model = new(options);
        model.Build();
        // The pooling layer has its queries, keys and values in one tensor.
        Dictionary<string, Tensor> tensors = WeightMap.Split(Safetensors.Load(path).Tensors, "in_proj_(weight|bias)$", "q_proj.$1", "k_proj.$1", "v_proj.$1");
        const string Patches = "vision_model.embeddings.patch_embedding.weight";
        if (tensors.TryGetValue(Patches, out Tensor? kernels) && kernels.Shape.Length is 4) {
            tensors[Patches] = kernels.Reshape(kernels.Size(0), -1);                        // stored as a convolution, with the numbers in the same order
        }
        WeightMap.Load(tensors, model, WeightMap.Rules([("^logit_scale$", "scale"), ("^logit_bias$", "shift"), .. Names]), path, outputsFirst: true);
        return model;
    }

    /// <summary>Turns the published names of both parts into those of Grove.</summary>
    internal static (string Pattern, string? Replacement)[] Names { get; } = [
        ("^vision_model\\.", "vision."), ("^text_model\\.", "text."),
        ("^vision\\.head\\.probe$", "vision.head.query"), ("^vision\\.head\\.layernorm\\.", "vision.head.norm."),
        ("embeddings\\.patch_embedding\\.", "patches.projection."), ("embeddings\\.position_embedding\\.weight$", "positions.table"), ("embeddings\\.token_embedding\\.", "tokens."),
        ("encoder\\.layers\\.", "layer"), ("\\.layer_norm1\\.", ".attentionNorm."), ("\\.layer_norm2\\.", ".feedForwardNorm."), ("(post_layernorm|final_layer_norm)\\.", "norm."),
        ("\\.self_attn\\.", ".attention."), ("\\.q_proj\\.", ".query_"), ("\\.k_proj\\.", ".key_"), ("\\.v_proj\\.", ".value_"), ("\\.out_proj\\.", ".output_"),
        ("_weight$", "Weights"), ("_bias$", "Bias"),
        ("\\.mlp\\.fc1\\.", ".feedForward.layers.0."), ("\\.mlp\\.fc2\\.", ".feedForward.layers.1."),
        ("([nN]orm)\\.weight$", "$1.scale"), ("([nN]orm)\\.bias$", "$1.shift"), ("\\.weight$", ".weights")
    ];

    static Tensor ToLengthOne(Tensor vectors) => vectors / vectors.Square().Sum(-1, keepDim: true).Clamp(1e-12f, float.PositiveInfinity).Sqrt();

    static TransformerEncoderLayer[] Encoder(SiglipOptions options, Func<TransformerEncoderLayer, string?, TransformerEncoderLayer> register)
        => [.. Enumerable.Range(0, options.Layers).Select(i => register(new TransformerEncoderLayer(options.Features, options.Heads, options.HiddenSize,
            attentionBias: true, activation: Activations.GeluTanh, epsilon: Epsilon), $"layer{i}"))];

    /// <summary>Images to vectors: one for each image, or without the last step one for each patch.</summary>
    internal sealed class VisionPart : Module {
        readonly SiglipOptions options;
        readonly PatchEmbedding patches;
        readonly PositionalEmbedding positions;
        readonly TransformerEncoderLayer[] layers;
        readonly LayerNorm norm;
        readonly AttentionPooling? head;

        public VisionPart(SiglipOptions options, bool pools = true) {
            this.options = options;
            int side = options.ImageSize / options.PatchSize;
            patches = AddChild(new PatchEmbedding(options.PatchSize, options.Features), "patches");
            positions = AddChild(new PositionalEmbedding(side * side), "positions");
            layers = Encoder(options, AddChild);
            norm = AddChild(new LayerNorm(Epsilon), "norm");
            head = pools ? AddChild(new AttentionPooling(options.Features, options.Heads, options.HiddenSize, Activations.GeluTanh, Epsilon), "head") : null;
        }

        protected override Tensor Run(Tensor input) {
            if (input.Shape is not [_, 3, int height, int width] || height != options.ImageSize || width != options.ImageSize) {
                throw new ArgumentException($"The model needs images shaped [images, 3, {options.ImageSize}, {options.ImageSize}], not [{string.Join(", ", input.Shape)}].", nameof(input));
            }
            Tensor hidden = positions.Forward(patches.Forward(input * 2f - 1f));           // it was trained on colors from -1 to 1
            foreach (TransformerEncoderLayer layer in layers) {
                hidden = layer.Forward(hidden);
            }
            hidden = norm.Forward(hidden);
            return head?.Forward(hidden) ?? hidden;
        }

        /// <summary>Creates all weights with a single patch, because a whole image can take minutes.</summary>
        public void BuildQuickly() {
            Tensor patch = Tensor.Zeros(1, 1, options.Features);
            patches.Build(Tensor.Zeros(1, 3, options.PatchSize, options.PatchSize));
            positions.Build(patch);
            Array.ForEach(layers, layer => layer.Build(patch));
            norm.Build(patch);
            head?.Build(patch);
        }
    }

    /// <summary>Texts to vectors.</summary>
    sealed class TextPart : Module {
        readonly SiglipOptions options;
        readonly Embedding tokens;
        readonly PositionalEmbedding positions;
        readonly TransformerEncoderLayer[] layers;
        readonly LayerNorm norm;
        readonly Dense head;

        public TextPart(SiglipOptions options) {
            this.options = options;
            tokens = AddChild(new Embedding(options.VocabularySize, options.Features), "tokens");
            positions = AddChild(new PositionalEmbedding(options.TextLength), "positions");
            layers = Encoder(options, AddChild);
            norm = AddChild(new LayerNorm(Epsilon), "norm");
            head = AddChild(new Dense(options.Features), "head");
        }

        protected override Tensor Run(Tensor input) {
            if (input.Shape is not [_, int length] || length != options.TextLength) {
                throw new ArgumentException($"The model needs texts padded to [texts, {options.TextLength}] tokens, not [{string.Join(", ", input.Shape)}].", nameof(input));
            }
            Tensor hidden = positions.Forward(tokens.Forward(input));
            foreach (TransformerEncoderLayer layer in layers) {
                hidden = layer.Forward(hidden);                                             // no mask: it was trained to look at the padding too
            }
            return head.Forward(norm.Forward(hidden).Slice(1, length - 1, length).Reshape(input.Size(0), options.Features));
        }
    }
}
