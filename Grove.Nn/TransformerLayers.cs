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

/// <summary>Attention with several heads over [batch, time, features]. With one input it attends to itself.</summary>
/// <remarks>Use it in blocks of your own. For a complete block with norm and dense layers, use <see cref="TransformerEncoderLayer"/>. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="MultiHeadAttention" /></example>
public sealed class MultiHeadAttention : Module {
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
    public MultiHeadAttention(int features, int heads, bool causal = false, int? keyValueHeads = null, bool rotary = false, bool useBias = false, bool skipOutputBias = false, float rotaryBase = 10000,
                              RotaryScaling? rotaryScaling = null, int? headSize = null, float? queryNormEpsilon = null) {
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
    /// <returns>The attended sequence, shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor? context, Tensor? mask = null, IKeyValueCache? cache = null, ContextCache? contextCache = null) => Observe(input, () => Run(input, context, mask, cache, contextCache));

    private Tensor Run(Tensor input, Tensor? context, Tensor? mask, IKeyValueCache? cache, ContextCache? contextCache) {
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
        Tensor queries = Attention.SplitHeads(Project(queryWeights, queryBias, input), heads);
        queries = queryNorm?.Forward(queries) ?? queries;
        (Tensor keys, Tensor values) = contextCache?.Stored ?? Look();
        contextCache?.Stored = (keys, values);
        int past = cache?.Length ?? 0, time = input.Size(1);
        if (rotary && context is null) {
            queries = Positions.Rope(queries, rotaryBase, past, rotaryScaling);
            keys = Positions.Rope(keys, rotaryBase, past, rotaryScaling);
        }
        if (cache is not null) {
            (keys, values) = cache.Append(keys, values);
        }
        if (causal && context is null && time > 1) {                    // a single new token may see everything before it
            Tensor causalMask = Attention.CausalMask(past + time).Slice(0, past, past + time);
            mask = mask is null ? causalMask : mask + causalMask;
        }
        keys = keys.RepeatInterleave(heads / keyValueHeads, 1);
        values = values.RepeatInterleave(heads / keyValueHeads, 1);
        Tensor shares = Attention.Weights(queries, keys, mask);
        weightWatchers?.Invoke(shares);
        Tensor attended = shares.MatMul(values);
        return Project(outputWeights!, outputBias, Attention.JoinHeads(attended));

        (Tensor, Tensor) Look() {
            Tensor own = Attention.SplitHeads(Project(keyWeights!, keyBias, source), keyValueHeads);
            return (keyNorm?.Forward(own) ?? own, Attention.SplitHeads(Project(valueWeights!, valueBias, source), keyValueHeads));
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
    public FeedForward(int features, int? hiddenSize = null, Func<Tensor, Tensor>? activation = null) {
        Remember(new { features, hiddenSize, activation });
        layers = AddChild(new Sequential(new Dense(hiddenSize ?? 4 * features, activation ?? Activations.Gelu), new Dense(features)), "layers");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => layers.Forward(input);
}

/// <summary>Feed-forward block whose hidden values are multiplied by a learned gate.</summary>
public sealed class SwiGlu : Module {
    private readonly int features;
    private readonly int hiddenSize;
    private Parameter? inputWeights;
    private Parameter? gateWeights;
    private Parameter? outputWeights;

    /// <summary>Creates the block.</summary>
    /// <param name="features">Size of the output.</param>
    /// <param name="hiddenSize">Size in between, or null for 8/3 of the features, which matches the cost of a normal block.</param>
    public SwiGlu(int features, int? hiddenSize = null) {
        this.features = features;
        this.hiddenSize = hiddenSize ?? 8 * features / 3;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (inputWeights is null) {
            inputWeights = AddParameter("inputWeights", Initializers.XavierUniform([input.Size(-1), hiddenSize]), outputsLast: true);
            gateWeights = AddParameter("gateWeights", Initializers.XavierUniform([input.Size(-1), hiddenSize]), outputsLast: true);
            outputWeights = AddParameter("outputWeights", Initializers.XavierUniform([hiddenSize, features]), outputsLast: true);
        }
        return outputWeights!.Multiply(Activations.Silu(inputWeights.Multiply(input)) * gateWeights!.Multiply(input));
    }
}

/// <summary>Self-attention followed by a feed-forward block, usually with a norm before each. Causal layers make a GPT, others a BERT or ViT.</summary>
/// <remarks>Use it for texts, long series and image patches if there is enough data or a pretrained model. It does not know the order of its input, so add <see cref="SinusoidalEncoding"/> or <see cref="PositionalEmbedding"/> before it. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="TransformerEncoderLayer" /></example>
public sealed class TransformerEncoderLayer : Module {
    private readonly MultiHeadAttention attention;
    private readonly Module feedForward;
    private readonly Module attentionNorm;
    private readonly Module feedForwardNorm;
    private readonly Dropout dropout;
    private readonly bool normsLast;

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
    /// <param name="activation">Function in the feed-forward block, or null for GELU. Gated layers always use SiLU.</param>
    /// <param name="epsilon">Small number that keeps the norms from dividing by zero, or null for their default. It matters for weights from elsewhere.</param>
    /// <param name="skipOutputBias">With attentionBias, leave out the offset of the output, as Qwen 2 does.</param>
    /// <param name="rotaryBase">Base of the rotary positions.</param>
    /// <param name="rotaryScaling">Slows the rotary positions down for longer texts, or null.</param>
    /// <param name="headSize">Size of the queries, keys and values of each head, or null to share the features among the heads.</param>
    /// <param name="queryNorms">Norm the queries and keys of each head, as Qwen 3 does.</param>
    /// <param name="normsLast">Put the norms after attention and feed-forward instead of before, as BERT does.</param>
    public TransformerEncoderLayer(int features, int heads, int? hiddenSize = null, float dropout = 0, bool causal = false, bool gated = false,
                                   bool rotary = false, int? keyValueHeads = null, bool attentionBias = false, Func<Tensor, Tensor>? activation = null, float? epsilon = null,
                                   bool skipOutputBias = false, float rotaryBase = 10000, RotaryScaling? rotaryScaling = null, int? headSize = null, bool queryNorms = false, bool normsLast = false) {
        this.normsLast = normsLast;
        Remember(new { features, heads, hiddenSize, dropout, causal, gated, rotary, keyValueHeads, attentionBias, activation, epsilon, skipOutputBias, rotaryBase, rotaryScaling, headSize, queryNorms, normsLast });
        if (gated && activation is not null) {
            throw new ArgumentException("Gated layers have a fixed activation.", nameof(activation));
        }
        attention = AddChild(new MultiHeadAttention(features, heads, causal, keyValueHeads, rotary, attentionBias, skipOutputBias, rotaryBase, rotaryScaling, headSize, queryNorms ? epsilon ?? 1e-6f : null), "attention");
        feedForward = AddChild<Module>(gated ? new SwiGlu(features, hiddenSize) : new FeedForward(features, hiddenSize, activation), "feedForward");
        attentionNorm = AddChild<Module>(CreateNorm(), "attentionNorm");
        feedForwardNorm = AddChild<Module>(CreateNorm(), "feedForwardNorm");
        this.dropout = AddChild(new Dropout(dropout), "dropout");

        Module CreateNorm() => gated ? new RmsNorm(epsilon ?? 1e-6f) : new LayerNorm(epsilon ?? 1e-5f);
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, null, null);

    /// <summary>Runs the layer with a mask or a cache.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="mask">Added to the attention scores, or null.</param>
    /// <param name="cache">Earlier keys and values, or null.</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor? mask, IKeyValueCache? cache = null) => Observe(input, () => Run(input, mask, cache));

    private Tensor Run(Tensor input, Tensor? mask, IKeyValueCache? cache) {
        return normsLast ? Blocks.EncoderLayerNormsLast(input, Attend, Feed, attentionNorm.Forward, feedForwardNorm.Forward) : Blocks.EncoderLayer(input, Attend, Feed, attentionNorm.Forward, feedForwardNorm.Forward);

        Tensor Attend(Tensor hidden) => dropout.Forward(attention.Forward(hidden, null, mask, cache));
        Tensor Feed(Tensor hidden) => dropout.Forward(feedForward.Forward(hidden));
    }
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
