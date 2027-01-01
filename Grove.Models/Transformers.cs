using Grove.Core;
using Grove.Nn;

namespace Grove.Models;

/// <summary>How the attention of one layer differs from that of the others.</summary>
/// <param name="Window">How many positions each one sees on each side, including itself, or null for all.</param>
/// <param name="RotaryBase">Base of its rotary positions, or null for that of the model. With a base of its own, a layer stretches its positions only if it has a <see cref="RotaryScaling"/>.</param>
/// <param name="Rotary">False leaves the positions out in this layer, as SmolLM3 does in every fourth one.</param>
public sealed record LayerAttention(int? Window = null, float? RotaryBase = null, bool Rotary = true) {
    /// <summary>How this layer stretches its positions, or null for the way of the model. A layer with a base of its own then does not stretch them.</summary>
    public RotaryScaling? RotaryScaling { get; init; }
}

/// <summary>How a transformer knows the places of its tokens.</summary>
public enum PositionKind {
    /// <summary>A learned vector for each place, added to the token vectors.</summary>
    Learned,

    /// <summary>Queries and keys are turned by their place.</summary>
    Rotary,

    /// <summary>Not at all, or only by the distances between tokens.</summary>
    None
}

/// <summary>Sizes of a transformer.</summary>
public sealed record TransformerOptions {
    /// <summary>Size of each token vector. Must divide by the number of heads.</summary>
    public int Features { get; init; } = 128;

    /// <summary>Number of attention heads.</summary>
    public int Heads { get; init; } = 4;

    /// <summary>Number of layers.</summary>
    public int Layers { get; init; } = 4;

    /// <summary>Longest sequence.</summary>
    public int MaxLength { get; init; } = 256;

    /// <summary>Chance of dropping each value while training.</summary>
    public float Dropout { get; init; }

    /// <summary>Hidden size of the feed-forward blocks, or null for the default.</summary>
    public int? HiddenSize { get; init; }

    /// <summary>Base of the rotary positions of a modern <see cref="Gpt"/> or of a <see cref="Bert"/> with <see cref="Rotary"/>.</summary>
    public float RotaryBase { get; init; } = 10000;

    /// <summary>Slows the rotary positions of a modern <see cref="Gpt"/>, or of a <see cref="Bert"/> with <see cref="Rotary"/>, down for longer texts, or null.</summary>
    public RotaryScaling? RotaryScaling { get; init; }

    /// <summary>Size of the queries, keys and values of each head of a <see cref="Gpt"/> or <see cref="Bert"/>, or null to share the features among the heads.</summary>
    public int? HeadSize { get; init; }

    /// <summary>Norm the queries and keys of each head of a <see cref="Gpt"/>, as Qwen 3 does.</summary>
    public bool QueryNorms { get; init; }

    /// <summary>Build a <see cref="Bert"/> like the published ones: norms after each block and after the token vectors instead of before the blocks, and learned offsets in the attention. Such a network is harder to train from nothing.</summary>
    public bool NormsLast { get; init; }

    /// <summary>Small number that keeps the norms of a <see cref="Gpt"/> or <see cref="Bert"/> from dividing by zero, or null for their default.</summary>
    public float? NormEpsilon { get; init; }

    /// <summary>Add learned offsets to the queries, keys and values of a <see cref="Gpt"/>, as Qwen 2 does.</summary>
    public bool QueryBias { get; init; }

    /// <summary>Give a <see cref="Gpt"/> a table of its own for writing tokens, instead of using the one for reading.</summary>
    public bool SeparateOutput { get; init; }

    /// <summary>Add a learned offset to the output of the attention of a <see cref="Gpt"/> too, as GPT-2 does. Only together with <see cref="QueryBias"/>.</summary>
    public bool OutputBias { get; init; }

    /// <summary>Function in the feed-forward blocks of a <see cref="Gpt"/> or <see cref="Bert"/>.</summary>
    public FeedForwardActivation Activation { get; init; }

    /// <summary>Less common details of the layers of a <see cref="Gpt"/> or <see cref="Bert"/>, or null.</summary>
    public LayerDetails? Details { get; init; }

    /// <summary>Attention of each layer of a <see cref="Gpt"/> or <see cref="Bert"/>, if they differ, or null. There must be one entry for each layer.</summary>
    public IReadOnlyList<LayerAttention>? LayerAttentions { get; init; }

    /// <summary>Number to multiply the token vectors of a <see cref="Gpt"/> with, as Gemma and Granite do.</summary>
    public float TokenFactor { get; init; } = 1;

    /// <summary>Number to multiply the scores of a <see cref="Gpt"/> with, as Granite does.</summary>
    public float ScoreFactor { get; init; } = 1;

    /// <summary>Bend the scores of a <see cref="Gpt"/>, so that none is further from 0 than this, as Gemma 2 does, or null.</summary>
    public float? ScoreLimit { get; init; }

    /// <summary>Kinds of texts that a <see cref="Bert"/> can tell apart, such as question and answer. 0 leaves this out.</summary>
    public int Segments { get; init; } = 2;

    /// <summary>Build a <see cref="Bert"/> with gated feed-forward blocks and rotary instead of learned positions, as ModernBERT does. To choose only some of this, use <see cref="Positions"/>, <see cref="Gated"/> and <see cref="TokenNorm"/>.</summary>
    public bool Rotary { get; init; }

    /// <summary>How a <see cref="Bert"/> knows the places of its tokens, or null for what <see cref="Rotary"/> says.</summary>
    public PositionKind? Positions { get; init; }

    /// <summary>Whether a <see cref="Bert"/> has gated feed-forward blocks, or null for what <see cref="Rotary"/> says.</summary>
    public bool? Gated { get; init; }

    /// <summary>Whether the token vectors of a <see cref="Bert"/> with norms before the blocks go through a norm, which then replaces the first norm of the first layer. Null for what <see cref="Rotary"/> says.</summary>
    public bool? TokenNorm { get; init; }

    /// <summary>Whether the attention of a <see cref="Bert"/> adds learned offsets, or null for what <see cref="NormsLast"/> says.</summary>
    public bool? AttentionBias { get; init; }

    /// <summary>Size of the token vectors of a <see cref="Bert"/>, if it is not that of the network, as in ELECTRA and ALBERT. A learned matrix then stands in between. This saves memory if there are many tokens. Null for the same size.</summary>
    public int? TokenSize { get; init; }

    /// <summary>Let a <see cref="Bert"/> learn how much the distance between two tokens matters, in this many groups, as MPNet does with 32. 0 leaves this out.</summary>
    public int DistanceGroups { get; init; }

    /// <summary>Give a <see cref="Bert"/> a vector for each of this many groups of distances, which the attention compares with the contents of the tokens, as DeBERTa does with 512. 0 leaves this out.</summary>
    public int DistanceVectors { get; init; }

    /// <summary>Distance between two tokens from which on all share a group, or null for the usual: 128 with <see cref="DistanceGroups"/> and 512 with <see cref="DistanceVectors"/>.</summary>
    public int? FarthestDistance { get; init; }

    /// <summary>Let each token of a <see cref="Gpt"/> see the later ones too. Such a network makes vectors and cannot write.</summary>
    public bool BothDirections { get; init; }

    /// <summary>How many layers have weights of their own, or null for all of them. With fewer, neighbouring layers use the same weights: 1 runs a single layer again and again.
    /// This saves memory and shrinks the file, but not the time for a step.</summary>
    public int? DistinctLayers { get; init; }
}

/// <summary>Functions in the feed-forward blocks of a transformer.</summary>
public enum FeedForwardActivation {
    /// <summary>SiLU in gated blocks and GELU in others.</summary>
    Usual,

    /// <summary>GELU.</summary>
    Gelu,

    /// <summary>A fast approximation of GELU, as in GPT-2 and Gemma.</summary>
    GeluTanh,

    /// <summary>ReLU, as in T5.</summary>
    Relu
}

/// <summary>A network that finds a vector for each token of a text. <see cref="Bert"/> and <see cref="Gpt"/> are built on it, so that the same tools can use both.</summary>
public abstract class TokenEncoder : Module {
    /// <summary>Finds a vector for each token that depends on the tokens that it sees.</summary>
    /// <param name="input">Token ids, [batch, time].</param>
    /// <param name="segments">0 for tokens of the first text and 1 for the second, shaped like the input. Null means all 0. Not every network can tell texts apart.</param>
    /// <param name="mask">1 for real tokens and 0 for padding, shaped like the input. Null finds the padding by its id.</param>
    /// <returns>Vectors shaped [batch, time, features].</returns>
    public abstract Tensor Encode(Tensor input, Tensor? segments = null, Tensor? mask = null);

    /// <summary>Finds the padding by its id.</summary>
    /// <param name="input">Token ids.</param>
    /// <returns>1 for real tokens and 0 for padding, shaped like the input.</returns>
    public abstract Tensor Keep(Tensor input);
}

/// <summary>Vectors that take the place of tokens, for example those of a picture. They see each other in both directions, while tokens only see what comes before them.</summary>
/// <param name="Start">Place of the first one in the tokens of the same call.</param>
/// <param name="Vectors">The vectors, [count, features]. They replace as many tokens, whose ids then do not matter.</param>
public sealed record InsertedVectors(int Start, Tensor Vectors);

/// <summary>Language model that predicts the next token: [batch, time] token ids to [batch, time, vocabulary] scores.</summary>
/// <remarks>Use it to train a small language model of your own. To use a published one, see <c>LanguageModel</c>. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Gpt" /></example>
public sealed class Gpt : TokenEncoder {
    private readonly int? paddingId;
    private readonly bool bothDirections;
    private readonly Parameter table;
    private readonly Parameter output;
    private readonly PositionalEmbedding? positions;
    private readonly Dropout dropout;
    private readonly TransformerEncoderLayer[] layers;
    private readonly Module norm;
    private readonly float tokenFactor;
    private readonly float scoreFactor;
    private readonly float? scoreLimit;
    private readonly RotaryScaling[] scalings;

    /// <summary>Creates the network.</summary>
    /// <param name="vocabularySize">Number of token ids.</param>
    /// <param name="options">Sizes, or null for a small model.</param>
    /// <param name="modern">Build it like Llama, with rotary positions, RMS norm and SwiGLU, instead of like GPT-2.</param>
    /// <param name="keyValueHeads">Number of key and value heads, or null for the same as the query heads.</param>
    /// <param name="paddingId">Token id that <see cref="Encode"/> ignores, or null for none.</param>
    public Gpt(int vocabularySize, TransformerOptions? options = null, bool modern = false, int? keyValueHeads = null, int? paddingId = null) {
        Remember(new { vocabularySize, options, modern, keyValueHeads, paddingId });
        options ??= new TransformerOptions();
        this.paddingId = paddingId;
        bothDirections = options.BothDirections;
        tokenFactor = options.TokenFactor;
        scoreFactor = options.ScoreFactor;
        scoreLimit = options.ScoreLimit;
        scalings = modern ? [.. Enumerable.Range(0, options.Layers).Where(layer => TransformerParts.IsRotary(options, layer)).Select(layer => TransformerParts.ScalingOf(options, layer)).OfType<RotaryScaling>().Distinct()] : [];
        VocabularySize = vocabularySize;
        MaxLength = options.MaxLength;
        table = AddParameter("tokens", Initializers.Normal([vocabularySize, options.Features], 0, 0.02f));
        output = options.SeparateOutput ? AddParameter("output", Initializers.Normal([vocabularySize, options.Features], 0, 0.02f)) : table;
        positions = modern ? null : AddChild(new PositionalEmbedding(MaxLength), "positions");
        dropout = AddChild(new Dropout(options.Dropout), "dropout");
        layers = TransformerParts.Layers(options, i => AddChild(new TransformerEncoderLayer(options.Features, options.Heads, options.HiddenSize, options.Dropout, causal: !bothDirections,
                                                                                            gated: modern, rotary: modern && TransformerParts.IsRotary(options, i), keyValueHeads, options.QueryBias,
                                                                                            TransformerParts.ActivationOf(options), options.NormEpsilon, skipOutputBias: !options.OutputBias,
                                                                                            TransformerParts.BaseOf(options, i), TransformerParts.ScalingOf(options, i), options.HeadSize, options.QueryNorms,
                                                                                            details: TransformerParts.DetailsOf(options, i)), $"layer{i}"));
        norm = AddChild(TransformerNorms.Create(options.Details?.Norm ?? NormKind.Usual, modern, options.NormEpsilon), "norm");
    }

    /// <summary>Number of token ids.</summary>
    public int VocabularySize { get; }

    /// <summary>Longest sequence.</summary>
    public int MaxLength { get; }

    /// <summary>Whether caches stay valid when a text grows or shrinks. A few models, such as Phi-4 mini, turn all positions in another way in longer texts. Such a text must be read again from its start, with empty caches. <c>Generator</c> does it by itself.</summary>
    /// <param name="from">Length of the text when the caches were filled.</param>
    /// <param name="to">Its new length.</param>
    /// <returns>False if the text must be read again.</returns>
    public bool KeepsCache(int from, int to) => Array.TrueForAll(scalings, scaling => scaling.Stage(from) == scaling.Stage(to));

    /// <summary>Whether it has a table of its own for writing tokens.</summary>
    public bool HasSeparateOutput => output != table;

    /// <summary>Number of layers, which is also the number of caches it needs.</summary>
    public int LayerCount => layers.Length;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, null, null);

    /// <summary>Continues a sequence whose earlier tokens are in the caches.</summary>
    /// <param name="input">New token ids, [batch, time].</param>
    /// <param name="caches">One cache per layer, or null to run without.</param>
    /// <param name="last">Give scores only for this many positions at the end, or null for all. With a large vocabulary this saves much time and memory.</param>
    /// <param name="inserted">Vectors to use instead of some of the tokens, or null. Only for a single text.</param>
    /// <returns>Scores for the token after each new one.</returns>
    public Tensor Forward(Tensor input, IReadOnlyList<IKeyValueCache>? caches, int? last = null, IReadOnlyList<InsertedVectors>? inserted = null) => Observe(input, () => Run(input, caches, last, inserted));

    private Tensor Run(Tensor input, IReadOnlyList<IKeyValueCache>? caches, int? last, IReadOnlyList<InsertedVectors>? inserted = null) {
        if (caches is not null && caches.Count != layers.Length) {
            throw new ArgumentException($"The model needs {layers.Length} caches, not {caches.Count}.", nameof(caches));
        }
        if (caches is not null && bothDirections) {
            throw new ArgumentException("This model sees later tokens too, so it cannot continue a text.", nameof(caches));
        }
        Tensor hidden = Hidden(input, bothDirections ? TransformerParts.PaddingMask(Keep(input)) : null, caches, inserted);
        if (last < hidden.Size(1)) {
            hidden = hidden.Slice(1, hidden.Size(1) - last.Value, hidden.Size(1));
        }
        Tensor scores = output.Multiply(norm.Forward(hidden));        // usually the same table reads and writes tokens
        scores = scoreFactor is 1 ? scores : scores * scoreFactor;
        return scoreLimit is float limit ? Attention.Limit(scores, limit) : scores;
    }

    /// <inheritdoc/>
    public override Tensor Encode(Tensor input, Tensor? segments = null, Tensor? mask = null)
        => segments is null ? norm.Forward(Hidden(input, TransformerParts.PaddingMask(mask ?? Keep(input)), null)) : throw new ArgumentException("This model does not tell texts apart, so it takes no segments.", nameof(segments));

    /// <inheritdoc/>
    public override Tensor Keep(Tensor input) => paddingId is int id ? 1f - input.Eq(id) : Tensor.Ones(input.Shape);

    private Tensor Hidden(Tensor input, Tensor? mask, IReadOnlyList<IKeyValueCache>? caches, IReadOnlyList<InsertedVectors>? inserted = null) {
        int past = caches is { Count: > 0 } ? caches[0].Length : 0;
        TransformerParts.CheckLength(past + input.Size(1), MaxLength);
        Tensor hidden = table.Lookup(input);
        hidden = tokenFactor is 1 ? hidden : hidden * tokenFactor;
        Tensor? together = null;
        if (inserted is { Count: > 0 }) {
            (hidden, together) = Insert(hidden, inserted, past);
        }
        hidden = dropout.Forward(positions?.Forward(hidden, past) ?? hidden);
        for (int i = 0; i < layers.Length; i++) {
            hidden = layers[i].Forward(hidden, mask, caches?[i], together: together);
        }
        return hidden;
    }

    /// <summary>Puts vectors in the place of tokens, and notes which places see each other in both directions.</summary>
    private static (Tensor Hidden, Tensor Together) Insert(Tensor hidden, IReadOnlyList<InsertedVectors> inserted, int past) {
        int time = hidden.Size(1), features = hidden.Size(2), done = 0;
        if (hidden.Size(0) is not 1) {
            throw new ArgumentException("Vectors can be inserted only into a single text.", nameof(inserted));
        }
        List<Tensor> parts = [];
        float[] together = new float[time * (past + time)];
        foreach ((int start, Tensor vectors) in inserted.OrderBy(entry => entry.Start)) {
            if (vectors.Shape is not [int count, int size] || size != features || start < done || start + count > time) {
                throw new ArgumentException($"Vectors [{string.Join(", ", vectors.Shape)}] do not fit at place {start} of {time} tokens with {features} features. They must be inside the text and must not overlap.", nameof(inserted));
            }
            parts.Add(hidden.Slice(1, done, start));
            parts.Add(vectors.Unsqueeze(0));
            done = start + count;
            for (int query = start; query < done; query++) {
                together.AsSpan(query * (past + time) + past + start, count).Fill(1);
            }
        }
        parts.Add(hidden.Slice(1, done, time));
        return (Tensor.Cat(1, [.. parts.Where(part => part.Size(1) > 0)]), Tensor.FromArray(together, time, past + time));
    }
}

/// <summary>Model that sees the whole text at once. Train it to guess hidden tokens, then use its vectors for other tasks.</summary>
/// <remarks>Use it to understand texts, for classes or search. To write texts, use <see cref="Gpt"/>. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="TextClassifier" /></example>
public sealed class Bert : TokenEncoder {
    private readonly int paddingId;
    private readonly int maxLength;
    private readonly Parameter table;
    private readonly Parameter? segmentTable;
    private readonly Parameter? distances;
    private readonly Parameter? distanceVectors;
    private readonly Module? distanceNorm;
    private readonly int? farthest;
    private readonly Parameter? tokenMapWeights;
    private readonly Parameter? tokenMapBias;
    private readonly PositionalEmbedding? positions;
    private readonly Dropout dropout;
    private readonly TransformerEncoderLayer[] layers;
    private readonly Module norm;
    private readonly Module? tokenNorm;
    private readonly bool normsLast;
    private readonly bool hasWindow;

    /// <summary>Creates the network.</summary>
    /// <param name="vocabularySize">Number of token ids.</param>
    /// <param name="options">Sizes, or null for a small model.</param>
    /// <param name="paddingId">Token id that is ignored everywhere.</param>
    public Bert(int vocabularySize, TransformerOptions? options = null, int paddingId = 0) {
        Remember(new { vocabularySize, options, paddingId });
        options ??= new TransformerOptions();
        this.paddingId = paddingId;
        maxLength = options.MaxLength;
        farthest = options.FarthestDistance;
        normsLast = options.NormsLast;
        int tokenSize = options.TokenSize ?? options.Features;
        bool isRotary = options.Positions is null ? options.Rotary : options.Positions is PositionKind.Rotary, isGated = options.Gated ?? options.Rotary, hasTokenNorm = options.TokenNorm ?? options.Rotary;
        table = AddParameter("tokens", Initializers.Normal([vocabularySize, tokenSize], 0, 0.02f));
        segmentTable = options.Segments is 0 ? null : AddParameter("segments", Initializers.Normal([options.Segments, tokenSize], 0, 0.02f));
        if (options.TokenSize is not null) {
            tokenMapWeights = AddParameter("tokenMapWeights", Initializers.XavierUniform([options.Features, tokenSize]));
            tokenMapBias = AddParameter("tokenMapBias", Tensor.Zeros(options.Features));
        }
        distances = options.DistanceGroups is 0 ? null : AddParameter("distances", Tensor.Zeros(options.DistanceGroups, options.Heads));
        if (options.DistanceVectors > 0) {
            distanceVectors = AddParameter("distanceVectors", Initializers.Normal([options.DistanceVectors, options.Features], 0, 0.02f));
            distanceNorm = AddChild(CreateNorm(), "distanceNorm");
        }
        positions = options.Positions is null && options.Rotary || options.Positions is PositionKind.Rotary or PositionKind.None ? null : AddChild(new PositionalEmbedding(maxLength), "positions");
        dropout = AddChild(new Dropout(options.Dropout), "dropout");
        hasWindow = options.Details?.Window is not null || options.LayerAttentions?.Any(layer => layer.Window is not null) is true;
        layers = TransformerParts.Layers(options, i => AddChild(new TransformerEncoderLayer(options.Features, options.Heads, options.HiddenSize, options.Dropout, gated: isGated,
                                                                                            rotary: isRotary && TransformerParts.IsRotary(options, i), attentionBias: options.AttentionBias ?? normsLast, activation: TransformerParts.ActivationOf(options),
                                                                                            epsilon: options.NormEpsilon, rotaryBase: TransformerParts.BaseOf(options, i), rotaryScaling: TransformerParts.ScalingOf(options, i),
                                                                                            headSize: options.HeadSize, normsLast: normsLast, details: TransformerParts.DetailsOf(options, i, isFirstNormed: hasTokenNorm)), $"layer{i}"));
        norm = AddChild(CreateNorm(), "norm");
        tokenNorm = hasTokenNorm ? AddChild(CreateNorm(), "tokenNorm") : null;           // the first layer then has no norm before its attention

        Module CreateNorm() => TransformerNorms.Create(options.Details?.Norm ?? NormKind.Usual, isGated, options.NormEpsilon);
    }

    /// <summary>Scores for every token at every position. Train them with TokenTransforms.MaskForTraining and <see cref="CrossEntropyLoss"/>.</summary>
    /// <param name="input">Token ids, [batch, time].</param>
    /// <returns>Scores shaped [batch, time, vocabulary].</returns>
    protected override Tensor Run(Tensor input) {
        Tensor hidden = Encode(input);
        return table.Multiply(tokenMapWeights is null ? hidden : hidden.MatMul(tokenMapWeights.Value));         // back to the size of the token vectors through the same matrix
    }

    /// <summary>Finds a vector for each token that depends on the whole text.</summary>
    /// <param name="input">Token ids, [batch, time].</param>
    /// <param name="segments">0 for tokens of the first text and 1 for the second, shaped like the input. Null means all 0.</param>
    /// <param name="mask">1 for real tokens and 0 for padding, shaped like the input. Null finds the padding by its id.</param>
    /// <returns>Vectors shaped [batch, time, features].</returns>
    public override Tensor Encode(Tensor input, Tensor? segments = null, Tensor? mask = null) {
        TransformerParts.CheckLength(input.Size(1), maxLength);
        if (segments is not null && segmentTable is null) {
            throw new ArgumentException("This model does not tell texts apart, so it takes no segments.", nameof(segments));
        }
        Tensor hidden = table.Lookup(input);
        hidden = segmentTable is null ? hidden : hidden + segmentTable.Lookup(segments ?? Tensor.Zeros(input.Shape));
        hidden = positions?.Forward(hidden) ?? hidden;
        hidden = dropout.Forward(normsLast ? norm.Forward(hidden) : tokenNorm?.Forward(hidden) ?? hidden);
        hidden = tokenMapWeights is null ? hidden : tokenMapWeights.Multiply(hidden) + tokenMapBias!.Value;
        Tensor keep = mask ?? Keep(input), scores = hasWindow ? TransformerParts.PaddingMask(keep) : Attention.PaddingMask(keep);
        if (distances is not null) {
            scores = scores + distances.Lookup(Positions.DistanceGroups(input.Size(1), distances.Shape[0], farthest ?? 128)).Permute(2, 0, 1).Unsqueeze(0);      // [1, heads, time, time]
        }
        DistanceVectors? compared = null;
        if (distanceVectors is not null) {
            Tensor groups = Positions.CenteredDistanceGroups(input.Size(1), distanceVectors.Shape[0], farthest ?? 512);
            // Short texts need only the vectors around the middle.
            int first = (int) groups.Min().Item(), last = (int) groups.Max().Item();
            compared = new DistanceVectors(distanceNorm!.Forward(distanceVectors.Value.Slice(0, first, last + 1)), groups - first);
        }
        foreach (TransformerEncoderLayer layer in layers) {
            hidden = layer.Forward(hidden, scores, null, compared);
        }
        return normsLast ? hidden : norm.Forward(hidden);
    }

    /// <inheritdoc/>
    public override Tensor Keep(Tensor input) => 1f - input.Eq(paddingId);
}

/// <summary>Puts a whole text into a class, using the average of its token vectors.</summary>
/// <remarks>Use it to sort texts by topic or mood. With few examples, start from the network of a published <c>TextEncoder</c>. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="TextClassifier" /></example>
public sealed class TextClassifier : Module {
    private readonly TokenEncoder encoder;
    private readonly Dropout dropout;
    private readonly Dense head;

    /// <summary>Creates the network.</summary>
    /// <param name="encoder">New or already trained text model.</param>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="dropout">Chance of dropping each value before the last layer.</param>
    public TextClassifier(TokenEncoder encoder, int classCount, float dropout = 0.1f) {
        Remember(new { encoder, classCount, dropout });
        this.encoder = AddChild(encoder, "encoder");
        this.dropout = AddChild(new Dropout(dropout), "dropout");
        head = AddChild(new Dense(classCount), "head");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input)
        => head.Forward(dropout.Forward(Bridges.MaskedMeanOverTime(encoder.Encode(input), encoder.Keep(input))));
}

/// <summary>Image classifier that treats square patches as tokens. All images must have the same size.</summary>
/// <remarks>Needs very many images if it starts from nothing. For your own photos, use <c>Pretrained.VitTiny</c> or a CNN. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="VisionTransformer" /></example>
public sealed class VisionTransformer : Module {
    private readonly PatchEmbedding patches;
    private readonly PositionalEmbedding positions;
    private readonly Dropout dropout;
    private readonly TransformerEncoderLayer[] layers;
    private readonly LayerNorm norm;
    private readonly Dense head;

    /// <summary>Creates the network.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="patchSize">Side of each patch. Height and width must divide by it.</param>
    /// <param name="options">Sizes, or null for a small model. The maximum length is the largest number of patches.</param>
    public VisionTransformer(int classCount, int patchSize, TransformerOptions? options = null) {
        Remember(new { classCount, patchSize, options });
        options ??= new TransformerOptions();
        patches = AddChild(new PatchEmbedding(patchSize, options.Features), "patches");
        positions = AddChild(new PositionalEmbedding(options.MaxLength), "positions");
        dropout = AddChild(new Dropout(options.Dropout), "dropout");
        layers = TransformerParts.Encoder(options, AddChild);
        norm = AddChild(new LayerNorm(), "norm");
        head = AddChild(new Dense(classCount), "head");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        Tensor hidden = dropout.Forward(positions.Forward(patches.Forward(input)));
        foreach (TransformerEncoderLayer layer in layers) {
            hidden = layer.Forward(hidden);
        }
        return head.Forward(norm.Forward(hidden).Mean(1));
    }
}

/// <summary>Turns one sequence into another, for example a translation.</summary>
/// <remarks>Use it if a whole input becomes a whole output, such as a translation or a date in another format. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Seq2Seq" /></example>
public sealed class Seq2Seq : Module {
    private readonly int sourceLength;
    private readonly int paddingId;
    private readonly Parameter table;
    private readonly PositionalEmbedding sourcePositions;
    private readonly PositionalEmbedding targetPositions;
    private readonly Dropout dropout;
    private readonly TransformerEncoderLayer[] encoder;
    private readonly TransformerDecoderLayer[] decoder;
    private readonly LayerNorm encoderNorm;
    private readonly LayerNorm decoderNorm;

    /// <summary>Creates the network.</summary>
    /// <param name="vocabularySize">Number of token ids, shared by both sides.</param>
    /// <param name="sourceLength">Length that source sequences are padded to in training samples.</param>
    /// <param name="options">Sizes, or null for a small model. Encoder and decoder both get this many layers.</param>
    /// <param name="paddingId">Token id that is ignored in the source.</param>
    public Seq2Seq(int vocabularySize, int sourceLength, TransformerOptions? options = null, int paddingId = 0) {
        Remember(new { vocabularySize, sourceLength, options, paddingId });
        options ??= new TransformerOptions();
        this.sourceLength = sourceLength;
        this.paddingId = paddingId;
        table = AddParameter("tokens", Initializers.Normal([vocabularySize, options.Features], 0, 0.02f));
        sourcePositions = AddChild(new PositionalEmbedding(options.MaxLength), "sourcePositions");
        targetPositions = AddChild(new PositionalEmbedding(options.MaxLength), "targetPositions");
        dropout = AddChild(new Dropout(options.Dropout), "dropout");
        encoder = TransformerParts.Encoder(options, AddChild);
        decoder = TransformerParts.Layers(options, i => AddChild(new TransformerDecoderLayer(options.Features, options.Heads, options.HiddenSize, options.Dropout), $"decoder{i}"));
        encoderNorm = AddChild(new LayerNorm(), "encoderNorm");
        decoderNorm = AddChild(new LayerNorm(), "decoderNorm");
    }

    /// <summary>Runs on samples made by <see cref="CreateSample"/>, so the normal trainer can be used.</summary>
    /// <param name="input">Source and target ids side by side, [batch, sourceLength + targetTime].</param>
    /// <returns>Scores shaped [batch, targetTime, vocabulary].</returns>
    protected override Tensor Run(Tensor input)
        => Decode(input.Slice(1, sourceLength, input.Size(1)), Encode(input.Slice(1, 0, sourceLength)), input.Slice(1, 0, sourceLength));

    /// <summary>Reads the source.</summary>
    /// <param name="source">Token ids, [batch, sourceTime].</param>
    /// <returns>Vectors shaped [batch, sourceTime, features].</returns>
    public Tensor Encode(Tensor source) {
        Tensor hidden = dropout.Forward(sourcePositions.Forward(table.Lookup(source)));
        foreach (TransformerEncoderLayer layer in encoder) {
            hidden = layer.Forward(hidden, SourceMask(source));
        }
        return encoderNorm.Forward(hidden);
    }

    /// <summary>Predicts the next target tokens.</summary>
    /// <param name="target">Target ids so far, starting with a start token, [batch, targetTime].</param>
    /// <param name="encoded">Result of <see cref="Encode"/>.</param>
    /// <param name="source">Source ids, to skip their padding.</param>
    /// <returns>Scores shaped [batch, targetTime, vocabulary].</returns>
    public Tensor Decode(Tensor target, Tensor encoded, Tensor source) {
        Tensor hidden = dropout.Forward(targetPositions.Forward(table.Lookup(target)));
        foreach (TransformerDecoderLayer layer in decoder) {
            hidden = layer.Forward(hidden, encoded, SourceMask(source));
        }
        return table.Multiply(decoderNorm.Forward(hidden));
    }

    /// <summary>Makes input and target for one pair of sequences.</summary>
    /// <param name="source">Source ids.</param>
    /// <param name="target">Target ids without start and end.</param>
    /// <param name="targetLength">Length to pad targets to. Must have room for one more token.</param>
    /// <param name="startId">Token before the target.</param>
    /// <param name="endId">Token after the target.</param>
    /// <returns>Input for <see cref="Module.Forward(Tensor)"/>, and the wanted next tokens with -100 for padding, which cross-entropy skips.</returns>
    public (Tensor Input, Tensor Target) CreateSample(int[] source, int[] target, int targetLength, int startId, int endId) {
        if (source.Length is 0 || source.Length > sourceLength || target.Length >= targetLength) {
            throw new ArgumentException($"The source must have 1 to {sourceLength} tokens and the target at most {targetLength - 1}, got {source.Length} and {target.Length}.");
        }
        float[] input = new float[sourceLength + targetLength], wanted = new float[targetLength];
        Array.Fill(input, paddingId);
        Array.Fill(wanted, -100);
        Array.Copy(source, input, source.Length);
        input[sourceLength] = startId;
        for (int i = 0; i < target.Length; i++) {
            input[sourceLength + i + 1] = target[i];
            wanted[i] = target[i];
        }
        wanted[target.Length] = endId;
        return (Tensor.FromArray(input, input.Length), Tensor.FromArray(wanted, targetLength));
    }

    private Tensor SourceMask(Tensor source) => Attention.PaddingMask(1f - source.Eq(paddingId));
}

/// <summary>Parts shared by the transformers.</summary>
static class TransformerParts {
    /// <summary>Hides padding, but lets every position see itself. Otherwise padding that sees nothing at all, because of a window or because only later tokens are real, has no result. For real tokens this changes nothing.</summary>
    /// <param name="keep">1 for real tokens and 0 for padding, [batch, time].</param>
    /// <returns>A mask shaped [batch, 1, time, time] to add to the scores.</returns>
    public static Tensor PaddingMask(Tensor keep) {
        Tensor places = Tensor.Arange(keep.Size(1));
        return Tensor.Where(places.Unsqueeze(1).Eq(places.Unsqueeze(0)), Tensor.Zeros(1), Attention.PaddingMask(keep));
    }

    /// <summary>Creates layers that see the whole sequence.</summary>
    /// <param name="options">Sizes.</param>
    /// <param name="register">Adds each layer to the model.</param>
    /// <returns>The layers.</returns>
    public static TransformerEncoderLayer[] Encoder(TransformerOptions options, Func<TransformerEncoderLayer, string?, TransformerEncoderLayer> register)
        => Layers(options, i => register(new TransformerEncoderLayer(options.Features, options.Heads, options.HiddenSize, options.Dropout), $"layer{i}"));

    /// <summary>Function of the feed-forward blocks, or null for the usual one.</summary>
    public static Func<Tensor, Tensor>? ActivationOf(TransformerOptions options) => options.Activation switch { FeedForwardActivation.Gelu => Activations.Gelu, FeedForwardActivation.GeluTanh => Activations.GeluTanh, FeedForwardActivation.Relu => Activations.Relu, _ => null };

    /// <summary>What is special about the attention of a layer, or null.</summary>
    static LayerAttention? AttentionOf(TransformerOptions options, int layer) {
        if (options.LayerAttentions is null) {
            return null;
        }
        if (options.LayerAttentions.Count != options.Layers || options.DistinctLayers is not null) {
            throw new ArgumentException($"{nameof(TransformerOptions.LayerAttentions)} needs one entry for each of the {options.Layers} layers, and layers with weights of their own.", nameof(options));
        }
        return options.LayerAttentions[layer];
    }

    public static bool IsRotary(TransformerOptions options, int layer) => AttentionOf(options, layer)?.Rotary ?? true;

    public static float BaseOf(TransformerOptions options, int layer) => AttentionOf(options, layer)?.RotaryBase ?? options.RotaryBase;

    public static RotaryScaling? ScalingOf(TransformerOptions options, int layer) => AttentionOf(options, layer) is LayerAttention own ? own.RotaryScaling ?? (own.RotaryBase is null ? options.RotaryScaling : null) : options.RotaryScaling;

    /// <summary>Details of one layer. Null if nothing is special, so that saved models look as before.</summary>
    /// <param name="options">Sizes.</param>
    /// <param name="layer">Number of the layer.</param>
    /// <param name="isFirstNormed">The token vectors already went through a norm, so the first layer needs none before its attention.</param>
    /// <returns>The details, or null.</returns>
    public static LayerDetails? DetailsOf(TransformerOptions options, int layer, bool isFirstNormed = false) {
        LayerDetails details = options.Details ?? new LayerDetails();
        details = details with { Window = AttentionOf(options, layer)?.Window ?? details.Window, SkipAttentionNorm = details.SkipAttentionNorm || isFirstNormed && layer is 0 };
        return details == new LayerDetails() ? null : details;
    }

    /// <summary>Creates a stack of layers in the order in which they run. Layers that share their weights are the same object.</summary>
    /// <param name="options">Sizes.</param>
    /// <param name="create">Creates a layer with weights of its own and adds it to the model.</param>
    /// <returns>As many entries as the stack has layers.</returns>
    public static TLayer[] Layers<TLayer>(TransformerOptions options, Func<int, TLayer> create) {
        int count = options.Layers, distinct = options.DistinctLayers ?? count;
        if (distinct > count || distinct < 1 && count > 0) {
            throw new ArgumentException($"{nameof(TransformerOptions.DistinctLayers)} must be between 1 and the number of layers ({count}), not {distinct}.", nameof(options));
        }
        TLayer[] own = new TLayer[distinct];
        for (int i = 0; i < distinct; i++) {
            own[i] = create(i);
        }
        return [.. Enumerable.Range(0, count).Select(i => own[(int) ((long) i * distinct / count)])];
    }

    /// <summary>Explains when a sequence is too long.</summary>
    /// <param name="length">Its length.</param>
    /// <param name="maxLength">Longest allowed length.</param>
    public static void CheckLength(int length, int maxLength) {
        if (length > maxLength) {
            throw new ArgumentException($"The sequence has {length} tokens, but the model was made for at most {maxLength}.", nameof(length));
        }
    }
}
