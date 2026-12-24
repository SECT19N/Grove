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

/// <summary>Attention with several heads over [batch, time, features]. With one input it attends to itself.</summary>
public sealed class MultiHeadAttention : Module {
    private readonly int features;
    private readonly int heads;
    private readonly int keyValueHeads;
    private readonly bool causal;
    private readonly bool rotary;
    private Parameter? queryWeights;
    private Parameter? keyWeights;
    private Parameter? valueWeights;
    private Parameter? outputWeights;

    /// <summary>Creates the layer.</summary>
    /// <param name="features">Size of each input vector. Must divide by the number of heads.</param>
    /// <param name="heads">Number of query heads.</param>
    /// <param name="causal">Stop each position from seeing later ones.</param>
    /// <param name="keyValueHeads">Number of key and value heads, or null for the same as the query heads.</param>
    /// <param name="rotary">Turn queries and keys by their position (RoPE).</param>
    public MultiHeadAttention(int features, int heads, bool causal = false, int? keyValueHeads = null, bool rotary = false) {
        this.features = features;
        this.heads = heads;
        this.causal = causal;
        this.keyValueHeads = keyValueHeads ?? heads;
        this.rotary = rotary;
        if (features % heads is not 0 || heads % this.keyValueHeads is not 0) {
            throw new ArgumentException("Features must divide by heads, and heads by key and value heads.", nameof(heads));
        }
        if (rotary && features / heads % 2 is not 0) {
            throw new ArgumentException("Rotary positions need an even head size.", nameof(rotary));
        }
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, null, null, null);

    /// <summary>Attends to another sequence, or uses a mask or a cache.</summary>
    /// <param name="input">Sequence that asks, [batch, time, features].</param>
    /// <param name="context">Sequence that is looked at, or null for the input itself.</param>
    /// <param name="mask">Added to the scores: 0 keeps a position and minus infinity hides it. Must broadcast to [batch, heads, time, contextTime].</param>
    /// <param name="cache">Earlier keys and values, or null. Only for self-attention.</param>
    /// <returns>The attended sequence, shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor? context, Tensor? mask = null, IKeyValueCache? cache = null) => Observe(input, () => Run(input, context, mask, cache));

    private Tensor Run(Tensor input, Tensor? context, Tensor? mask, IKeyValueCache? cache) {
        if (context is not null && cache is not null) {
            throw new ArgumentException("A cache works only with self-attention.", nameof(cache));
        }
        Tensor source = context ?? input;
        if (queryWeights is null) {
            int keyValueSize = keyValueHeads * (features / heads);
            queryWeights = AddParameter("queryWeights", Initializers.XavierUniform([input.Size(-1), features]), outputsLast: true);
            keyWeights = AddParameter("keyWeights", Initializers.XavierUniform([source.Size(-1), keyValueSize]), outputsLast: true);
            valueWeights = AddParameter("valueWeights", Initializers.XavierUniform([source.Size(-1), keyValueSize]), outputsLast: true);
            outputWeights = AddParameter("outputWeights", Initializers.XavierUniform([features, features]), outputsLast: true);
        }
        Tensor queries = Attention.SplitHeads(queryWeights.Multiply(input), heads);
        Tensor keys = Attention.SplitHeads(keyWeights!.Multiply(source), keyValueHeads);
        Tensor values = Attention.SplitHeads(valueWeights!.Multiply(source), keyValueHeads);
        int past = cache?.Length ?? 0, time = input.Size(1);
        if (rotary && context is null) {
            queries = Positions.Rope(queries, offset: past);
            keys = Positions.Rope(keys, offset: past);
        }
        if (cache is not null) {
            (keys, values) = cache.Append(keys, values);
        }
        if (causal && context is null && past + time > 1) {
            Tensor causalMask = Attention.CausalMask(past + time).Slice(0, past, past + time);
            mask = mask is null ? causalMask : mask + causalMask;
        }
        keys = keys.RepeatInterleave(heads / keyValueHeads, 1);
        values = values.RepeatInterleave(heads / keyValueHeads, 1);
        Tensor attended = Attention.ScaledDotProduct(queries, keys, values, mask);
        return outputWeights!.Multiply(Attention.JoinHeads(attended));
    }
}

/// <summary>Two dense layers with an activation in between, applied to each position.</summary>
public sealed class FeedForward : Module {
    private readonly Sequential layers;

    /// <summary>Creates the block.</summary>
    /// <param name="features">Size of the input and output.</param>
    /// <param name="hiddenSize">Size in between, or null for four times the features.</param>
    /// <param name="activation">Function in between, or null for GELU.</param>
    public FeedForward(int features, int? hiddenSize = null, Func<Tensor, Tensor>? activation = null)
        => layers = AddChild(new Sequential(new Dense(hiddenSize ?? 4 * features, activation ?? Activations.Gelu), new Dense(features)), "layers");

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

/// <summary>Self-attention followed by a feed-forward block, each with a norm before it. Causal layers make a GPT, others a BERT or ViT.</summary>
public sealed class TransformerEncoderLayer : Module {
    private readonly MultiHeadAttention attention;
    private readonly Module feedForward;
    private readonly Module attentionNorm;
    private readonly Module feedForwardNorm;
    private readonly Dropout dropout;

    /// <summary>Creates the layer.</summary>
    /// <param name="features">Size of each token vector.</param>
    /// <param name="heads">Number of attention heads.</param>
    /// <param name="hiddenSize">Hidden size of the feed-forward block, or null for its default.</param>
    /// <param name="dropout">Chance of dropping each value after attention and feed-forward.</param>
    /// <param name="causal">Stop each position from seeing later ones.</param>
    /// <param name="gated">Use RMS norm and SwiGLU as in Llama, instead of layer norm and GELU.</param>
    /// <param name="rotary">Turn queries and keys by their position (RoPE).</param>
    /// <param name="keyValueHeads">Number of key and value heads, or null for the same as the query heads.</param>
    public TransformerEncoderLayer(int features, int heads, int? hiddenSize = null, float dropout = 0, bool causal = false, bool gated = false,
                                   bool rotary = false, int? keyValueHeads = null) {
        attention = AddChild(new MultiHeadAttention(features, heads, causal, keyValueHeads, rotary), "attention");
        feedForward = AddChild<Module>(gated ? new SwiGlu(features, hiddenSize) : new FeedForward(features, hiddenSize), "feedForward");
        attentionNorm = AddChild<Module>(gated ? new RmsNorm() : new LayerNorm(), "attentionNorm");
        feedForwardNorm = AddChild<Module>(gated ? new RmsNorm() : new LayerNorm(), "feedForwardNorm");
        this.dropout = AddChild(new Dropout(dropout), "dropout");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, null, null);

    /// <summary>Runs the layer with a mask or a cache.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="mask">Added to the attention scores, or null.</param>
    /// <param name="cache">Earlier keys and values, or null.</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor? mask, IKeyValueCache? cache = null) => Observe(input, () => Run(input, mask, cache));

    private Tensor Run(Tensor input, Tensor? mask, IKeyValueCache? cache)
        => Blocks.EncoderLayer(input, normed => dropout.Forward(attention.Forward(normed, null, mask, cache)),
                               normed => dropout.Forward(feedForward.Forward(normed)), attentionNorm.Forward, feedForwardNorm.Forward);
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
    public TransformerDecoderLayer(int features, int heads, int? hiddenSize = null, float dropout = 0) {
        selfAttention = AddChild(new MultiHeadAttention(features, heads, causal: true), "selfAttention");
        crossAttention = AddChild(new MultiHeadAttention(features, heads), "crossAttention");
        feedForward = AddChild(new FeedForward(features, hiddenSize), "feedForward");
        selfNorm = AddChild(new LayerNorm(), "selfNorm");
        crossNorm = AddChild(new LayerNorm(), "crossNorm");
        feedForwardNorm = AddChild(new LayerNorm(), "feedForwardNorm");
        this.dropout = AddChild(new Dropout(dropout), "dropout");
    }

    /// <summary>Runs without an encoder: the input serves as its own context.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <returns>A tensor shaped like the input.</returns>
    protected override Tensor Run(Tensor input) => Run(input, input, null, null);

    /// <summary>Runs the layer.</summary>
    /// <param name="input">Output tokens so far, [batch, time, features].</param>
    /// <param name="context">Encoder output, [batch, contextTime, features].</param>
    /// <param name="contextMask">Added to the cross-attention scores, or null.</param>
    /// <param name="cache">Earlier keys and values of the self-attention, or null.</param>
    /// <returns>A tensor shaped like the input.</returns>
    public Tensor Forward(Tensor input, Tensor context, Tensor? contextMask = null, IKeyValueCache? cache = null) => Observe(input, () => Run(input, context, contextMask, cache));

    private Tensor Run(Tensor input, Tensor context, Tensor? contextMask, IKeyValueCache? cache)
        => Blocks.DecoderLayer(input, context, normed => dropout.Forward(selfAttention.Forward(normed, null, null, cache)),
                               (normed, source) => dropout.Forward(crossAttention.Forward(normed, source, contextMask)),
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
        this.patchSize = patchSize;
        projection = AddChild(new Dense(features), "projection");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => projection.Forward(Bridges.Patchify(input, patchSize));
}
