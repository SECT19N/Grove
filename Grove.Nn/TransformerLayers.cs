using Grove.Core;

namespace Grove.Nn;

/// <summary>Keeps the keys and values of earlier tokens, so each new token runs attention only once.</summary>
public interface IKeyValueCache {
    /// <summary>Number of positions stored so far.</summary>
    int Length { get; }

    /// <summary>Adds new keys and values and returns everything stored.</summary>
    /// <param name="newKeys">Keys of the new tokens, [batch, heads, time, headSize].</param>
    /// <param name="newValues">Values of the new tokens.</param>
    /// <returns>All stored keys and values, including the new ones.</returns>
    (Tensor Keys, Tensor Values) Append(Tensor newKeys, Tensor newValues);
}

/// <summary>Keeps the keys and values of a context that stays the same, such as a sound that is written down token by token. Use a new one for each context and layer.</summary>
public sealed class ContextCache {
    internal (Tensor Keys, Tensor Values)? Stored { get; set; }
}

/// <summary>Where the norms of a transformer layer stand.</summary>
public enum NormPlacement {
    /// <summary>Before attention and before the feed-forward block, as in most models.</summary>
    Before,

    /// <summary>After each sum of input and output, as in BERT.</summary>
    AfterSum,

    /// <summary>After attention and after the feed-forward block, but before the sum, as in OLMo 2.</summary>
    AfterBlock,

    /// <summary>Before and after each of the two, as in Gemma 3.</summary>
    Around
}

/// <summary>Kinds of norms in a transformer layer.</summary>
public enum NormKind {
    /// <summary>RMS norm in gated layers and layer norm in others.</summary>
    Usual,

    /// <summary>Layer norm with scale and shift.</summary>
    Layer,

    /// <summary>Layer norm without the learned shift, as in ModernBERT.</summary>
    LayerWithoutShift,

    /// <summary>RMS norm, also in layers without gates, as in T5.</summary>
    Rms
}

/// <summary>Learned vectors for the distances between tokens, for attention that compares contents with distances, as in DeBERTa.</summary>
/// <param name="Vectors">One vector per group of distances, [groups, features].</param>
/// <param name="Groups">Group of each pair of positions, [query, key].</param>
public sealed record DistanceVectors(Tensor Vectors, Tensor Groups);

/// <summary>Less common details of a transformer layer, which some published models need. The defaults change nothing.</summary>
/// <remarks>Use it to rebuild a published model. For a model of your own, the defaults are a good choice.</remarks>
public sealed record LayerDetails {
    /// <summary>Where the norms stand.</summary>
    public NormPlacement Placement { get; init; }

    /// <summary>Kind of the norms.</summary>
    public NormKind Norm { get; init; }

    /// <summary>Leave out the norm before the attention, as in the first layer of ModernBERT.</summary>
    public bool SkipAttentionNorm { get; init; }

    /// <summary>How many positions each one sees on each side, including itself, or null for all. Causal layers see only the earlier side.</summary>
    public int? Window { get; init; }

    /// <summary>Number to multiply the attention scores with, or null for 1 / sqrt(head size).</summary>
    public float? AttentionScale { get; init; }

    /// <summary>Number to multiply the output of attention and feed-forward with before it is added to the input.</summary>
    public float OutputFactor { get; init; } = 1;

    /// <summary>With norms for queries and keys, norm all heads together instead of each one, as OLMo 2 does.</summary>
    public bool JointQueryNorms { get; init; }

    /// <summary>Whether the feed-forward block adds learned offsets, or null for the usual: yes without gates, and no with them. With gates, only the output gets one.</summary>
    public bool? FeedForwardBias { get; init; }

    /// <summary>Bend the attention scores, so that none is further from 0 than this, as Gemma 2 does, or null.</summary>
    public float? ScoreLimit { get; init; }

    /// <summary>Turn only this many numbers at the start of each head by their position, as Phi-4 mini does, or null for all. Must be even.</summary>
    public int? RotarySize { get; init; }

    /// <summary>Make the queries of later tokens larger, as Ministral 3 does, or null.</summary>
    public QueryGrowth? QueryGrowth { get; init; }

    /// <summary>Put several feed-forward blocks in the layer, of which each token uses only a few, as OLMoE does, or null for a single one.</summary>
    public LayerExperts? Experts { get; init; }
}

/// <summary>Several feed-forward blocks in one layer. See <see cref="MixtureOfExperts"/>.</summary>
/// <remarks>Use it to give a language model more weights without more work per token.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="LayerExperts" /></example>
/// <param name="Count">Number of blocks.</param>
/// <param name="PerToken">How many of them each token uses.</param>
/// <param name="SharesAddToOne">Divide the shares of the chosen blocks by their sum.</param>
public sealed record LayerExperts(int Count, int PerToken, bool SharesAddToOne = true);

/// <summary>Attention with several heads over [batch, time, features]. With one input it attends to itself.</summary>
/// <remarks>Use it in blocks of your own. For a complete block with norm and dense layers, use <see cref="TransformerEncoderLayer"/>. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="MultiHeadAttention" /></example>
public sealed class MultiHeadAttention : Module {
    const long ManyScores = 1 << 20;
    private readonly int features;
    private readonly int heads;
    private readonly int keyValueHeads;
    private readonly bool causal;
    private readonly bool rotary;
    private readonly bool skipOutputBias;
    private readonly float rotaryBase;
    private readonly RotaryScaling? rotaryScaling;
    private readonly int? headSize;
    private readonly float? queryNormEpsilon;
    private readonly RmsNorm? queryNorm;
    private readonly RmsNorm? keyNorm;
    private Parameter? queryWeights;
    private Parameter? keyWeights;
    private Parameter? valueWeights;
    private Parameter? outputWeights;
    private readonly bool useBias;
    private Parameter? queryBias;
    private Parameter? keyBias;
    private Parameter? valueBias;
    private Parameter? outputBias;
    private Action<Tensor>? weightWatchers;
    private readonly int? window;
    private readonly float? scoreScale;
    private readonly bool jointQueryNorms;
    private readonly float? scoreLimit;
    private readonly int? rotarySize;
    private readonly QueryGrowth? queryGrowth;

    /// <summary>Creates the layer.</summary>
    /// <param name="features">Size of each input vector. Must divide by the number of heads.</param>
    /// <param name="heads">Number of query heads.</param>
    /// <param name="causal">Stop each position from seeing later ones.</param>
    /// <param name="keyValueHeads">Number of key and value heads, or null for the same as the query heads.</param>
    /// <param name="rotary">Turn queries and keys by their position (RoPE).</param>
    /// <param name="useBias">Add learned offsets to the queries, keys, values and the output, as BERT, ViT and SigLIP do.</param>
    /// <param name="skipOutputBias">With useBias, leave out the offset of the output, as Qwen 2 does.</param>
    /// <param name="rotaryBase">Base of the rotary positions. Published models with long texts use a larger one.</param>
    /// <param name="rotaryScaling">Slows the rotary positions down for longer texts, or null.</param>
    /// <param name="headSize">Size of the queries, keys and values of each head, or null to share the features among the heads.</param>
    /// <param name="queryNormEpsilon">Norm the queries and keys of each head, as Qwen 3 does, with this small number against dividing by zero. Null leaves them as they are.</param>
    /// <param name="window">How many positions each one sees on each side, including itself, or null for all. Only for self-attention.</param>
    /// <param name="scoreScale">Number to multiply the scores with, or null for 1 / sqrt(head size).</param>
    /// <param name="jointQueryNorms">With queryNormEpsilon, norm all heads together instead of each one, as OLMo 2 does.</param>
    /// <param name="scoreLimit">Bend the scores, so that none is further from 0 than this, as Gemma 2 does, or null.</param>
    /// <param name="rotarySize">With rotary, turn only this many numbers at the start of each head, or null for all.</param>
    /// <param name="queryGrowth">Make the queries of later tokens larger, as Ministral 3 does, or null. Only for self-attention.</param>
    public MultiHeadAttention(int features, int heads, bool causal = false, int? keyValueHeads = null, bool rotary = false, bool useBias = false, bool skipOutputBias = false, float rotaryBase = 10000,
                              RotaryScaling? rotaryScaling = null, int? headSize = null, float? queryNormEpsilon = null, int? window = null, float? scoreScale = null, bool jointQueryNorms = false,
                              float? scoreLimit = null, int? rotarySize = null, QueryGrowth? queryGrowth = null) {
        if (window is < 1) {
            throw new ArgumentOutOfRangeException(nameof(window), "A position must at least see itself.");
        }
        this.window = window;
        this.scoreScale = scoreScale;
        this.jointQueryNorms = jointQueryNorms;
        this.scoreLimit = scoreLimit;
        this.rotarySize = rotarySize;
        this.queryGrowth = queryGrowth;
        this.rotaryScaling = rotaryScaling;
        this.headSize = headSize;
        this.queryNormEpsilon = queryNormEpsilon;
        this.skipOutputBias = skipOutputBias;
        this.rotaryBase = rotaryBase;
        this.useBias = useBias;
        this.features = features;
        this.heads = heads;
        this.causal = causal;
        this.keyValueHeads = keyValueHeads ?? heads;
        this.rotary = rotary;
        if (headSize is null && features % heads is not 0 || heads % this.keyValueHeads is not 0) {
            throw new ArgumentException("Features must divide by heads, and heads by key and value heads.", nameof(heads));
        }
        if (rotary && HeadSize % 2 is not 0) {
            throw new ArgumentException("Rotary positions need an even head size.", nameof(rotary));
        }
        if (rotarySize is int turned && (turned < 2 || turned > HeadSize || turned % 2 is not 0)) {
            throw new ArgumentOutOfRangeException(nameof(rotarySize), $"The turned part of a head must be even and at most {HeadSize}, not {turned}.");
        }
        if (queryNormEpsilon is float epsilon) {
            queryNorm = AddChild(new RmsNorm(epsilon), "queryNorm");
            keyNorm = AddChild(new RmsNorm(epsilon), "keyNorm");
        }
    }

    private int HeadSize => headSize ?? features / heads;

    /// <summary>Reports in each run how much every position looks at every other one, [batch, heads, time, contextTime]. Each row adds up to 1.</summary>
    /// <param name="report">Called in each run.</param>
    /// <returns>Dispose it to stop.</returns>
    public IDisposable WatchWeights(Action<Tensor> report) {
        weightWatchers += report;
        return new WeightWatching(this, report);
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, null, null, null, null);

    /// <summary>Attends to another sequence, or uses a mask or a cache.</summary>
    /// <param name="input">Sequence that asks, [batch, time, features].</param>
    /// <param name="context">Sequence that is looked at, or null for the input itself.</param>
    /// <param name="mask">Added to the scores: 0 keeps a position and minus infinity hides it. Must broadcast to [batch, heads, time, contextTime].</param>
    /// <param name="cache">Earlier keys and values, or null. Only for self-attention.</param>
    /// <param name="contextCache">Keys and values of the context, or null to compute them every time.</param>
    /// <param name="distances">Vectors for the distances between tokens, or null. Contents are then also compared with distances, and distances with contents. Only for self-attention without a cache.</param>
    /// <param name="together">1 where a position sees another one even if it is later or outside the window, as in the pictures of Gemma 3, or null. Shaped [time, contextTime], with the positions in the cache first. Only for self-attention.</param>
    /// <returns>The attended sequence, shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor? context, Tensor? mask = null, IKeyValueCache? cache = null, ContextCache? contextCache = null, DistanceVectors? distances = null, Tensor? together = null)
        => Observe(input, () => Run(input, context, mask, cache, contextCache, distances, together));

    private Tensor Run(Tensor input, Tensor? context, Tensor? mask, IKeyValueCache? cache, ContextCache? contextCache, DistanceVectors? distances = null, Tensor? together = null) {
        if (distances is not null && (context is not null || cache is not null || keyValueHeads != heads)) {
            throw new ArgumentException("Vectors for distances work only with self-attention, without a cache and with a key and value head for each query head.", nameof(distances));
        }
        if (context is not null && cache is not null) {
            throw new ArgumentException("A cache works only with self-attention.", nameof(cache));
        }
        if (context is null && contextCache is not null) {
            throw new ArgumentException("There is no context to keep.", nameof(contextCache));
        }
        Tensor source = context ?? input;
        if (queryWeights is null) {
            int querySize = heads * HeadSize, keyValueSize = keyValueHeads * HeadSize;
            queryWeights = AddParameter("queryWeights", Initializers.XavierUniform([input.Size(-1), querySize]), outputsLast: true);
            keyWeights = AddParameter("keyWeights", Initializers.XavierUniform([source.Size(-1), keyValueSize]), outputsLast: true);
            valueWeights = AddParameter("valueWeights", Initializers.XavierUniform([source.Size(-1), keyValueSize]), outputsLast: true);
            outputWeights = AddParameter("outputWeights", Initializers.XavierUniform([querySize, features]), outputsLast: true);
            if (useBias) {
                queryBias = AddParameter("queryBias", Tensor.Zeros(querySize));
                keyBias = AddParameter("keyBias", Tensor.Zeros(keyValueSize));
                valueBias = AddParameter("valueBias", Tensor.Zeros(keyValueSize));
                outputBias = skipOutputBias ? null : AddParameter("outputBias", Tensor.Zeros(features));
            }
        }
        Tensor queries = Split(Project(queryWeights, queryBias, input), heads, queryNorm);
        (Tensor keys, Tensor values) = contextCache?.Stored ?? Look();
        contextCache?.Stored = (keys, values);
        int past = cache?.Length ?? 0, time = input.Size(1);
        if (rotary && context is null) {
            if (past > 0 && rotaryScaling is not null && rotaryScaling.Stage(past) != rotaryScaling.Stage(past + time)) {
                throw new InvalidOperationException($"With {past + time} tokens, this model turns all positions in another way, so the {past} in the cache no longer fit. Start again with an empty cache and the whole text.");
            }
            queries = Positions.Rope(queries, rotaryBase, past, rotaryScaling, rotarySize);
            keys = Positions.Rope(keys, rotaryBase, past, rotaryScaling, rotarySize);
        }
        if (context is null && queryGrowth is not null && past + time > queryGrowth.Every) {
            queries = queries * Tensor.FromArray(queryGrowth.Factors(past, time), time, 1);
        }
        if (cache is not null) {
            (keys, values) = cache.Append(keys, values);
        }
        int length = past + time;
        bool isShort = window is null || length <= window;
        if (context is null && (causal && time > 1 || !isShort)) {      // a single new token may see everything before it, if there is no window
            Tensor own = (causal ? Attention.CausalMask(length, window ?? int.MaxValue) : Attention.NearMask(length, window!.Value)).Slice(0, past, length);
            own = together is null ? own : Tensor.Where(together, Tensor.Zeros(1), own);
            mask = mask is null ? own : mask + own;
        }
        keys = keys.RepeatInterleave(heads / keyValueHeads, 1);
        values = values.RepeatInterleave(heads / keyValueHeads, 1);
        float? scale = scoreScale;
        if (distances is not null) {
            // The vectors of the distances go through the same weights as those of the tokens. A score is then a sum of three products, so it is divided by the root of three times the size.
            Tensor vectors = distances.Vectors.Unsqueeze(0);
            scale ??= 1 / MathF.Sqrt(3 * HeadSize);
            Tensor compared = Attention.DistanceScores(queries, keys, Split(Project(queryWeights, queryBias, vectors), heads, queryNorm), Split(Project(keyWeights!, keyBias, vectors), heads, keyNorm), distances.Groups) * scale.Value;
            mask = mask is null ? compared : mask + compared;
        }
        // The scores of a long sequence need much memory. Without gradients they can go away after each head.
        bool isSplit = heads > 1 && (long) queries.Size(2) * keys.Size(2) >= ManyScores && weightWatchers is null && !Autograd.IsRecording && !OperationTrace.IsOn;
        Tensor attended = isSplit ? Tensor.Cat(1, [.. Enumerable.Range(0, heads).Select(head => Attend(Head(queries, head), Head(keys, head), Head(values, head), mask?.Rank > 2 && mask.Size(-3) > 1 ? mask.Slice(-3, head, head + 1) : mask))])
                                  : Attend(queries, keys, values, mask);
        return Project(outputWeights!, outputBias, Attention.JoinHeads(attended));

        static Tensor Head(Tensor all, int head) => all.Slice(1, head, head + 1);

        Tensor Attend(Tensor queries, Tensor keys, Tensor values, Tensor? mask) {
            Tensor shares = Attention.Weights(queries, keys, mask, scale, scoreLimit);
            weightWatchers?.Invoke(shares);
            return shares.MatMul(values);
        }

        (Tensor, Tensor) Look() => (Split(Project(keyWeights!, keyBias, source), keyValueHeads, keyNorm), Attention.SplitHeads(Project(valueWeights!, valueBias, source), keyValueHeads));

        Tensor Split(Tensor projected, int count, RmsNorm? norm) {
            if (jointQueryNorms) {
                return Attention.SplitHeads(norm?.Forward(projected) ?? projected, count);
            }
            Tensor parts = Attention.SplitHeads(projected, count);
            return norm?.Forward(parts) ?? parts;
        }
    }

    private sealed class WeightWatching(MultiHeadAttention layer, Action<Tensor> report) : IDisposable {
        private bool ended;

        public void Dispose() {
            if (!ended) {
                ended = true;
                layer.weightWatchers -= report;
            }
        }
    }

    private static Tensor Project(Parameter weights, Parameter? bias, Tensor input) => bias is null ? weights.Multiply(input) : weights.Multiply(input) + bias.Value;
}

/// <summary>Sums up a sequence in one vector: a learned query looks at all positions and takes what matters. [batch, time, features] to [batch, features].</summary>
public sealed class AttentionPooling : Module {
    private readonly int features;
    private readonly MultiHeadAttention attention;
    private readonly LayerNorm norm;
    private readonly FeedForward feedForward;
    private Parameter? query;

    /// <summary>Creates the layer.</summary>
    /// <param name="features">Size of each token vector.</param>
    /// <param name="heads">Number of attention heads.</param>
    /// <param name="hiddenSize">Hidden size of the feed-forward block, or null for four times the features.</param>
    /// <param name="activation">Function in the feed-forward block, or null for GELU.</param>
    /// <param name="epsilon">Small number that keeps the norm from dividing by zero.</param>
    public AttentionPooling(int features, int heads, int? hiddenSize = null, Func<Tensor, Tensor>? activation = null, float epsilon = 1e-5f) {
        Remember(new { features, heads, hiddenSize, activation, epsilon });
        this.features = features;
        attention = AddChild(new MultiHeadAttention(features, heads, useBias: true), "attention");
        norm = AddChild(new LayerNorm(epsilon), "norm");
        feedForward = AddChild(new FeedForward(features, hiddenSize, activation), "feedForward");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, null);

    /// <summary>Runs the layer with a mask.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="mask">Added to the attention scores, or null. Must broadcast to [batch, heads, 1, time].</param>
    /// <returns>One vector per sequence.</returns>
    public Tensor Forward(Tensor input, Tensor? mask) => Observe(input, () => Run(input, mask));

    private Tensor Run(Tensor input, Tensor? mask) {
        query ??= AddParameter("query", Initializers.Normal([1, 1, features], 0, 0.02f));
        Tensor seen = attention.Forward(query.Value.Expand(input.Size(0), 1, features), input, mask);
        return (seen + feedForward.Forward(norm.Forward(seen))).Reshape(input.Size(0), features);
    }
}

/// <summary>Two dense layers with an activation in between, applied to each position.</summary>
public sealed class FeedForward : Module {
    private readonly Sequential layers;

    /// <summary>Creates the block.</summary>
    /// <param name="features">Size of the input and output.</param>
    /// <param name="hiddenSize">Size in between, or null for four times the features.</param>
    /// <param name="activation">Function in between, or null for GELU.</param>
    /// <param name="useBias">Add learned offsets.</param>
    public FeedForward(int features, int? hiddenSize = null, Func<Tensor, Tensor>? activation = null, bool useBias = true) {
        Remember(new { features, hiddenSize, activation, useBias });
        layers = AddChild(new Sequential(new Dense(hiddenSize ?? 4 * features, activation ?? Activations.Gelu, useBias), new Dense(features, useBias: useBias)), "layers");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => layers.Forward(input);
}

/// <summary>Feed-forward block whose hidden values are multiplied by a learned gate.</summary>
public sealed class SwiGlu : Module {
    private readonly Func<Tensor, Tensor>? activation;
    private readonly int features;
    private readonly int hiddenSize;
    private readonly bool outputBias;
    private Parameter? inputWeights;
    private Parameter? gateWeights;
    private Parameter? outputWeights;
    private Parameter? offset;

    /// <summary>Creates the block.</summary>
    /// <param name="features">Size of the output.</param>
    /// <param name="hiddenSize">Size in between, or null for 8/3 of the features, which matches the cost of a normal block.</param>
    /// <param name="activation">Function for the gated values, or null for SiLU.</param>
    /// <param name="outputBias">Add a learned offset to the output.</param>
    public SwiGlu(int features, int? hiddenSize = null, Func<Tensor, Tensor>? activation = null, bool outputBias = false) {
        this.outputBias = outputBias;
        this.activation = activation;
        this.features = features;
        this.hiddenSize = hiddenSize ?? 8 * features / 3;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (inputWeights is null) {
            inputWeights = AddParameter("inputWeights", Initializers.XavierUniform([input.Size(-1), hiddenSize]), outputsLast: true);
            gateWeights = AddParameter("gateWeights", Initializers.XavierUniform([input.Size(-1), hiddenSize]), outputsLast: true);
            outputWeights = AddParameter("outputWeights", Initializers.XavierUniform([hiddenSize, features]), outputsLast: true);
            offset = outputBias ? AddParameter("outputBias", Tensor.Zeros(features)) : null;
        }
        Tensor output = outputWeights!.Multiply((activation ?? Activations.Silu)(inputWeights.Multiply(input)) * gateWeights!.Multiply(input));
        return offset is null ? output : output + offset.Value;
    }
}

/// <summary>Self-attention followed by a feed-forward block, usually with a norm before each. Causal layers make a GPT, others a BERT or ViT.</summary>
/// <remarks>Use it for texts, long series and image patches if there is enough data or a pretrained model. It does not know the order of its input, so add <see cref="SinusoidalEncoding"/> or <see cref="PositionalEmbedding"/> before it. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="TransformerEncoderLayer" /></example>
public sealed class TransformerEncoderLayer : Module {
    private readonly MultiHeadAttention attention;
    private readonly Module feedForward;
    private readonly Module? attentionNorm;
    private readonly Module feedForwardNorm;
    private readonly Module? attentionOutputNorm;
    private readonly Module? feedForwardOutputNorm;
    private readonly Dropout dropout;
    private readonly NormPlacement placement;
    private readonly float outputFactor;

    /// <summary>Creates the layer.</summary>
    /// <param name="features">Size of each token vector.</param>
    /// <param name="heads">Number of attention heads.</param>
    /// <param name="hiddenSize">Hidden size of the feed-forward block, or null for its default.</param>
    /// <param name="dropout">Chance of dropping each value after attention and feed-forward.</param>
    /// <param name="causal">Stop each position from seeing later ones.</param>
    /// <param name="gated">Use RMS norm and SwiGLU as in Llama, instead of layer norm and GELU.</param>
    /// <param name="rotary">Turn queries and keys by their position (RoPE).</param>
    /// <param name="keyValueHeads">Number of key and value heads, or null for the same as the query heads.</param>
    /// <param name="attentionBias">Add learned offsets in the attention, as BERT, ViT and SigLIP do.</param>
    /// <param name="activation">Function in the feed-forward block, or null for GELU, and SiLU in gated layers.</param>
    /// <param name="epsilon">Small number that keeps the norms from dividing by zero, or null for their default. It matters for weights from elsewhere.</param>
    /// <param name="skipOutputBias">With attentionBias, leave out the offset of the output, as Qwen 2 does.</param>
    /// <param name="rotaryBase">Base of the rotary positions.</param>
    /// <param name="rotaryScaling">Slows the rotary positions down for longer texts, or null.</param>
    /// <param name="headSize">Size of the queries, keys and values of each head, or null to share the features among the heads.</param>
    /// <param name="queryNorms">Norm the queries and keys of each head, as Qwen 3 does.</param>
    /// <param name="normsLast">Put the norms after attention and feed-forward instead of before, as BERT does. The same as <see cref="NormPlacement.AfterSum"/>.</param>
    /// <param name="details">Less common details for published models, or null.</param>
    public TransformerEncoderLayer(int features, int heads, int? hiddenSize = null, float dropout = 0, bool causal = false, bool gated = false,
                                   bool rotary = false, int? keyValueHeads = null, bool attentionBias = false, Func<Tensor, Tensor>? activation = null, float? epsilon = null,
                                   bool skipOutputBias = false, float rotaryBase = 10000, RotaryScaling? rotaryScaling = null, int? headSize = null, bool queryNorms = false, bool normsLast = false, LayerDetails? details = null) {
        Remember(new { features, heads, hiddenSize, dropout, causal, gated, rotary, keyValueHeads, attentionBias, activation, epsilon, skipOutputBias, rotaryBase, rotaryScaling, headSize, queryNorms, normsLast, details });
        details ??= new LayerDetails();
        if (normsLast && details.Placement is not (NormPlacement.Before or NormPlacement.AfterSum)) {
            throw new ArgumentException("The norms cannot stand in two places. Set either normsLast or details.", nameof(details));
        }
        placement = normsLast ? NormPlacement.AfterSum : details.Placement;
        outputFactor = details.OutputFactor;
        attention = AddChild(new MultiHeadAttention(features, heads, causal, keyValueHeads, rotary, attentionBias, skipOutputBias, rotaryBase, rotaryScaling, headSize, queryNorms ? epsilon ?? 1e-6f : null,
                                                    details.Window, details.AttentionScale, details.JointQueryNorms, details.ScoreLimit, details.RotarySize, details.QueryGrowth), "attention");
        feedForward = AddChild(details.Experts is LayerExperts experts ? new MixtureOfExperts(experts.Count, experts.PerToken, CreateFeedForward, experts.SharesAddToOne) : CreateFeedForward(), "feedForward");
        attentionNorm = details.SkipAttentionNorm ? null : AddChild<Module>(CreateNorm(), "attentionNorm");
        feedForwardNorm = AddChild<Module>(CreateNorm(), "feedForwardNorm");
        if (placement is NormPlacement.Around) {
            attentionOutputNorm = AddChild<Module>(CreateNorm(), "attentionOutputNorm");
            feedForwardOutputNorm = AddChild<Module>(CreateNorm(), "feedForwardOutputNorm");
        }
        this.dropout = AddChild(new Dropout(dropout), "dropout");

        Module CreateNorm() => TransformerNorms.Create(details.Norm, gated, epsilon);
        Module CreateFeedForward() => gated ? new SwiGlu(features, hiddenSize, activation, details.FeedForwardBias ?? false) : new FeedForward(features, hiddenSize, activation, details.FeedForwardBias ?? true);
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, null, null);

    /// <summary>Runs the layer with a mask or a cache.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="mask">Added to the attention scores, or null.</param>
    /// <param name="cache">Earlier keys and values, or null.</param>
    /// <param name="distances">Vectors for the distances between tokens, or null.</param>
    /// <param name="together">1 where a position sees another one even if it is later or outside the window, [time, contextTime], or null.</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor? mask, IKeyValueCache? cache = null, DistanceVectors? distances = null, Tensor? together = null) => Observe(input, () => Run(input, mask, cache, distances, together));

    private Tensor Run(Tensor input, Tensor? mask, IKeyValueCache? cache, DistanceVectors? distances = null, Tensor? together = null) {
        return placement switch {
            NormPlacement.AfterSum => Blocks.EncoderLayerNormsLast(input, Attend, Feed, First, feedForwardNorm.Forward),
            NormPlacement.AfterBlock => Blocks.EncoderLayer(input, hidden => First(Attend(hidden)), hidden => feedForwardNorm.Forward(Feed(hidden)), hidden => hidden, hidden => hidden),
            NormPlacement.Around => Blocks.EncoderLayer(input, hidden => attentionOutputNorm!.Forward(Attend(hidden)), hidden => feedForwardOutputNorm!.Forward(Feed(hidden)), First, feedForwardNorm.Forward),
            _ => Blocks.EncoderLayer(input, Attend, Feed, First, feedForwardNorm.Forward)
        };

        Tensor First(Tensor hidden) => attentionNorm?.Forward(hidden) ?? hidden;
        Tensor Attend(Tensor hidden) => Scale(dropout.Forward(attention.Forward(hidden, null, mask, cache, distances: distances, together: together)));
        Tensor Feed(Tensor hidden) => Scale(dropout.Forward(feedForward.Forward(hidden)));
        Tensor Scale(Tensor output) => outputFactor is 1 ? output : output * outputFactor;
    }
}

/// <summary>Creates the norms of transformers.</summary>
public static class TransformerNorms {
    /// <summary>Creates a norm.</summary>
    /// <param name="kind">Kind of the norm.</param>
    /// <param name="gated">Whether the layers are gated, which decides what is usual.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero, or null for the default.</param>
    /// <returns>A new norm.</returns>
    public static Module Create(NormKind kind, bool gated, float? epsilon)
        => kind is NormKind.Rms || kind is NormKind.Usual && gated ? new RmsNorm(epsilon ?? 1e-6f) : new LayerNorm(epsilon ?? 1e-5f, kind is NormKind.LayerWithoutShift);
}

/// <summary>Causal self-attention, attention to an encoder's output, and a feed-forward block.</summary>
public sealed class TransformerDecoderLayer : Module {
    private readonly MultiHeadAttention selfAttention;
    private readonly MultiHeadAttention crossAttention;
    private readonly FeedForward feedForward;
    private readonly LayerNorm selfNorm;
    private readonly LayerNorm crossNorm;
    private readonly LayerNorm feedForwardNorm;
    private readonly Dropout dropout;

    /// <summary>Creates the layer.</summary>
    /// <param name="features">Size of each token vector.</param>
    /// <param name="heads">Number of attention heads.</param>
    /// <param name="hiddenSize">Hidden size of the feed-forward block, or null for its default.</param>
    /// <param name="dropout">Chance of dropping each value after each part.</param>
    public TransformerDecoderLayer(int features, int heads, int? hiddenSize = null, float dropout = 0, bool attentionBias = false) {
        Remember(new { features, heads, hiddenSize, dropout, attentionBias });
        selfAttention = AddChild(new MultiHeadAttention(features, heads, causal: true, useBias: attentionBias), "selfAttention");
        crossAttention = AddChild(new MultiHeadAttention(features, heads, useBias: attentionBias), "crossAttention");
        feedForward = AddChild(new FeedForward(features, hiddenSize), "feedForward");
        selfNorm = AddChild(new LayerNorm(), "selfNorm");
        crossNorm = AddChild(new LayerNorm(), "crossNorm");
        feedForwardNorm = AddChild(new LayerNorm(), "feedForwardNorm");
        this.dropout = AddChild(new Dropout(dropout), "dropout");
    }

    /// <summary>Runs without an encoder: the input serves as its own context.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <returns>A tensor shaped like the input.</returns>
    protected override Tensor Run(Tensor input) => Run(input, input, null, null, null);

    /// <summary>Runs the layer.</summary>
    /// <param name="input">Output tokens so far, [batch, time, features].</param>
    /// <param name="context">Encoder output, [batch, contextTime, features].</param>
    /// <param name="contextMask">Added to the cross-attention scores, or null.</param>
    /// <param name="cache">Earlier keys and values of the self-attention, or null.</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor context, Tensor? contextMask = null, IKeyValueCache? cache = null, ContextCache? contextCache = null)
        => Observe(input, () => Run(input, context, contextMask, cache, contextCache));

    private Tensor Run(Tensor input, Tensor context, Tensor? contextMask, IKeyValueCache? cache, ContextCache? contextCache)
        => Blocks.DecoderLayer(input, context, normed => dropout.Forward(selfAttention.Forward(normed, null, null, cache)),
                               (normed, source) => dropout.Forward(crossAttention.Forward(normed, source, contextMask, null, contextCache)),
                               normed => dropout.Forward(feedForward.Forward(normed)), selfNorm.Forward, crossNorm.Forward, feedForwardNorm.Forward);
}

/// <summary>Adds a learned vector for each position to [batch, time, features].</summary>
public sealed class PositionalEmbedding : Module {
    private readonly int maxLength;
    private Parameter? table;

    /// <summary>Creates the layer.</summary>
    /// <param name="maxLength">Longest sequence that will be used.</param>
    public PositionalEmbedding(int maxLength) => this.maxLength = maxLength;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, 0);

    /// <summary>Adds the vectors of later positions.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="offset">Position of the first token.</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, int offset) => Observe(input, () => Run(input, offset));

    private Tensor Run(Tensor input, int offset) {
        table ??= AddParameter("table", Initializers.Normal([maxLength, input.Size(-1)], 0, 0.02f));
        return input + table.Value.Slice(0, offset, offset + input.Size(1));
    }
}

/// <summary>Adds fixed sine and cosine waves that tell positions apart. It has nothing to learn.</summary>
public sealed class SinusoidalEncoding : Module {
    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, 0);

    /// <summary>Adds the waves of later positions.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="offset">Position of the first token.</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, int offset) => Observe(input, () => Run(input, offset));

    private Tensor Run(Tensor input, int offset) {
        int length = offset + input.Size(1), features = input.Size(2);
        Tensor waves = Tensor.FromArray([.. Positions.Sinusoidal(length, features).Cast<float>()], length, features);
        return input + waves.Slice(0, offset, length);
    }
}

/// <summary>Cuts images into square patches and turns each into a vector: [batch, channels, height, width] to [batch, patches, features].</summary>
public sealed class PatchEmbedding : Module {
    private readonly int patchSize;
    private readonly Dense projection;

    /// <summary>Creates the layer.</summary>
    /// <param name="patchSize">Side of each patch. Height and width must divide by it.</param>
    /// <param name="features">Size of each patch vector.</param>
    public PatchEmbedding(int patchSize, int features) {
        Remember(new { patchSize, features });
        this.patchSize = patchSize;
        projection = AddChild(new Dense(features), "projection");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => projection.Forward(Bridges.Patchify(input, patchSize));
}

/// <summary>Puts one learned token in front of every sequence. A classifier can collect what it needs there.</summary>
public sealed class ClassToken : Module {
    private Parameter? token;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        token ??= AddParameter("token", Initializers.Normal([1, 1, input.Size(-1)], 0, 0.02f));
        return Tensor.Cat(1, token.Value.Expand(input.Size(0), 1, input.Size(-1)), input);
    }
}

/// <summary>Keeps one token of every sequence, [batch, time, features] to [batch, features].</summary>
public sealed class TakeToken : Module {
    private readonly int position;

    /// <summary>Creates the layer.</summary>
    /// <param name="position">Which token to keep, counted from 0.</param>
    public TakeToken(int position = 0) => this.position = position;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => input.Slice(1, position, position + 1).Squeeze(1);
}
