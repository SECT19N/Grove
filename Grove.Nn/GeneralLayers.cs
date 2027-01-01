using Grove.Core;

namespace Grove.Nn;

/// <summary>Returns its input unchanged.</summary>
public sealed class Identity : Module {
    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => input;
}

/// <summary>Runs any function that has no weights of its own.</summary>
/// <remarks>Use it for small steps without weights inside a <see cref="Sequential"/>. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Lambda" /></example>
public sealed class Lambda : Module {
    private readonly Func<Tensor, Tensor> function;

    /// <summary>Creates the layer.</summary>
    /// <param name="function">Function to run.</param>
    public Lambda(Func<Tensor, Tensor> function) => this.function = function;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => function(input);
}

/// <summary>Changes the shape of each sample. The batch dimension stays.</summary>
public sealed class Reshape : Module {
    private readonly int[] shape;

    /// <summary>Creates the layer.</summary>
    /// <param name="shape">New sizes after the batch dimension. One of them may be -1.</param>
    public Reshape(params int[] shape) => this.shape = shape;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => input.Reshape([input.Size(0), .. shape]);
}

/// <summary>Reorders dimensions.</summary>
public sealed class Permute : Module {
    private readonly int[] dims;

    /// <summary>Creates the layer.</summary>
    /// <param name="dims">Old dimension to place at each new position, including the batch.</param>
    public Permute(params int[] dims) => this.dims = dims;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => input.Permute(dims);
}

/// <summary>Combines two vectors so that every pair of features has its own weight.</summary>
public sealed class Bilinear : Module {
    private readonly int units;
    private Parameter? weights;
    private Parameter? bias;

    /// <summary>Creates the layer.</summary>
    /// <param name="units">Number of outputs.</param>
    public Bilinear(int units) => this.units = units;

    /// <summary>Combines the input with itself.</summary>
    /// <param name="input">Tensor shaped [batch, features].</param>
    /// <returns>Tensor shaped [batch, units].</returns>
    protected override Tensor Run(Tensor input) => Run(input, input);

    /// <summary>Combines two inputs.</summary>
    /// <param name="first">Tensor shaped [batch, firstFeatures].</param>
    /// <param name="second">Tensor shaped [batch, secondFeatures].</param>
    /// <returns>Tensor shaped [batch, units].</returns>
    public Tensor Forward(Tensor first, Tensor second) => Observe(first, () => Run(first, second));

    private Tensor Run(Tensor first, Tensor second) {
        float limit = 1f / MathF.Sqrt(first.Size(1));
        weights ??= AddParameter("weights", Initializers.Uniform([units, first.Size(1), second.Size(1)], -limit, limit));
        bias ??= AddParameter("bias", Tensor.Zeros(units));
        return Einsum.Apply("bi,uij,bj->bu", first, weights.Value, second) + bias.Value;
    }
}

/// <summary>Several dense layers side by side. Each output is the largest of its candidates.</summary>
public sealed class Maxout : Module {
    private readonly int units;
    private readonly int pieces;
    private readonly Dense dense;

    /// <summary>Creates the layer.</summary>
    /// <param name="units">Number of outputs.</param>
    /// <param name="pieces">Candidates per output.</param>
    public Maxout(int units, int pieces = 2) {
        this.units = units;
        this.pieces = pieces;
        dense = AddChild(new Dense(units * pieces), "dense");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        Tensor candidates = dense.Forward(input);
        return candidates.Reshape([.. input.Shape[..^1], units, pieces]).Max(-1);
    }
}

/// <summary>Sends each token to the few experts that a learned router picks. Works on [..., features]. Only the chosen experts run, and only on their tokens.</summary>
/// <remarks>Use it to give a large model more weights without more work per token. Small models gain nothing. An expert that no token chose has no gradient after a step. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="MixtureOfExperts" /></example>
public sealed class MixtureOfExperts : Module {
    private readonly Module[] experts;
    private readonly int topCount;
    private readonly bool sharesAddToOne;
    private Parameter? routerWeights;

    /// <summary>Creates the layer.</summary>
    /// <param name="expertCount">Number of experts.</param>
    /// <param name="topCount">Experts used per token.</param>
    /// <param name="createExpert">Builds one expert. Its output must have the size of its input, and it must work on every token alone.</param>
    /// <param name="sharesAddToOne">Divide the shares of the chosen experts by their sum. Some published models, such as OLMoE, leave them as they are.</param>
    public MixtureOfExperts(int expertCount, int topCount, Func<Module> createExpert, bool sharesAddToOne = true) {
        if (topCount < 1 || topCount > expertCount) {
            throw new ArgumentOutOfRangeException(nameof(topCount), $"A token can go to 1 to {expertCount} experts, not to {topCount}.");
        }
        this.topCount = topCount;
        this.sharesAddToOne = sharesAddToOne;
        experts = [.. Enumerable.Range(0, expertCount).Select(i => AddChild(createExpert(), $"expert{i}"))];
        Remember(new { expertCount, topCount, createExpert = experts, sharesAddToOne });
    }

    /// <summary>Penalty for using the experts unevenly, from the last run. Add it to the training loss.</summary>
    public Tensor? AuxiliaryLoss { get; private set; }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        int features = input.Size(-1);
        Tensor tokens = input.Reshape(-1, features);
        if (routerWeights is null) {
            routerWeights = AddParameter("routerWeights", Initializers.XavierUniform([features, experts.Length]), outputsLast: true);
            // Also those experts need weights that no token chooses this time.
            BuildWith(() => Array.ForEach(experts, expert => expert.Forward(tokens.Slice(0, 0, 1))));
        }
        Func<Tensor, Tensor>[] functions = Array.ConvertAll(experts, expert => (Func<Tensor, Tensor>) expert.Forward);
        // A network that is stored as a list of steps must do the same ones for every input, so there all experts run.
        (Tensor output, AuxiliaryLoss) = OperationTrace.IsOn ? Experts.MoE(tokens, routerWeights.Value, functions, topCount, sharesAddToOne: sharesAddToOne)
                                                            : Experts.SparseMoE(tokens, routerWeights.Value, functions, topCount, sharesAddToOne: sharesAddToOne);
        return output.Reshape(input.Shape);
    }
}

/// <summary>Graph convolution: each node averages its neighbours. Input is [nodes, features].</summary>
/// <remarks>Use it if the connections between things matter, as in molecules or networks of people. <see cref="GraphAttention"/> also learns which neighbors are important. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="GraphConv" /></example>
public sealed class GraphConv : Module {
    private readonly int units;
    private readonly Tensor adjacency;
    private Parameter? weights;

    /// <summary>Creates the layer.</summary>
    /// <param name="units">Output features per node.</param>
    /// <param name="adjacency">1 where two nodes are linked, else 0. Shaped [nodes, nodes], without self-links.</param>
    public GraphConv(int units, Tensor adjacency) {
        this.units = units;
        this.adjacency = adjacency;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, adjacency);

    /// <summary>Runs on a different graph with the same weights.</summary>
    /// <param name="input">Tensor shaped [nodes, features].</param>
    /// <param name="graph">Links between these nodes.</param>
    /// <returns>Tensor shaped [nodes, units].</returns>
    public Tensor Forward(Tensor input, Tensor graph) => Observe(input, () => Run(input, graph));

    private Tensor Run(Tensor input, Tensor graph) {
        weights ??= AddParameter("weights", Initializers.XavierUniform([input.Size(1), units]), outputsLast: true);
        return Graph.GcnLayer(graph, input, weights.Value);
    }
}

/// <summary>Graph attention: each node learns which neighbours to listen to. Input is [nodes, features].</summary>
public sealed class GraphAttention : Module {
    private readonly int units;
    private readonly Tensor adjacency;
    private Parameter? weights;
    private Parameter? receiverWeights;
    private Parameter? senderWeights;

    /// <summary>Creates the layer.</summary>
    /// <param name="units">Output features per node.</param>
    /// <param name="adjacency">1 where two nodes are linked, else 0. Shaped [nodes, nodes], without self-links.</param>
    public GraphAttention(int units, Tensor adjacency) {
        this.units = units;
        this.adjacency = adjacency;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Run(input, adjacency);

    /// <summary>Runs on a different graph with the same weights.</summary>
    /// <param name="input">Tensor shaped [nodes, features].</param>
    /// <param name="graph">Links between these nodes.</param>
    /// <returns>Tensor shaped [nodes, units].</returns>
    public Tensor Forward(Tensor input, Tensor graph) => Observe(input, () => Run(input, graph));

    private Tensor Run(Tensor input, Tensor graph) {
        weights ??= AddParameter("weights", Initializers.XavierUniform([input.Size(1), units]), outputsLast: true);
        receiverWeights ??= AddParameter("receiverWeights", Initializers.XavierUniform([units, 1]), outputsLast: true);
        senderWeights ??= AddParameter("senderWeights", Initializers.XavierUniform([units, 1]), outputsLast: true);
        return Graph.GatLayer(graph, input, weights.Value, receiverWeights.Value, senderWeights.Value);
    }
}

/// <summary>Splits the main weights of a layer into a direction and a learned length per output.</summary>
public sealed class WeightNorm : Module {
    private readonly Module layer;
    private Parameter? target;
    private Parameter? magnitude;

    /// <summary>Wraps a layer.</summary>
    /// <param name="layer">Layer with a weight called "weights", such as Dense or Conv2D.</param>
    public WeightNorm(Module layer) => this.layer = AddChild(layer, "layer");

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        target ??= MainWeights(layer, input);
        Tensor direction = target.Value, flat = direction.Reshape(direction.Size(0), -1);
        magnitude ??= AddParameter("magnitude", flat.Square().Sum(1, keepDim: true).Sqrt());
        Tensor normalized = Norms.WeightNorm(flat, magnitude.Value).Reshape(direction.Shape);
        return target.With(normalized, () => layer.Forward(input));
    }

    /// <summary>Finds the weight to normalize, running the layer once if it has none yet.</summary>
    /// <param name="layer">The wrapped layer.</param>
    /// <param name="input">Input for the first run.</param>
    /// <returns>The weight called "weights".</returns>
    internal static Parameter MainWeights(Module layer, Tensor input) {
        if (!layer.Parameters().Any()) {
            layer.Build(input);
        }
        return layer.NamedParameters().FirstOrDefault(entry => entry.Name is "weights").Value
            ?? throw new ArgumentException("The wrapped layer has no weight called \"weights\".", nameof(layer));
    }
}

/// <summary>Divides the main weights of a layer by their largest stretch factor. Keeps GAN critics stable.</summary>
public sealed class SpectralNorm : Module {
    private readonly Module layer;
    private readonly int iterations;
    private Parameter? target;

    /// <summary>Wraps a layer.</summary>
    /// <param name="layer">Layer with a weight called "weights", such as Dense or Conv2D.</param>
    /// <param name="iterations">Steps of the estimate. It starts from random numbers each time, so one step is too few.</param>
    public SpectralNorm(Module layer, int iterations = 10) {
        this.layer = AddChild(layer, "layer");
        this.iterations = iterations;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        target ??= WeightNorm.MainWeights(layer, input);
        return target.With(Norms.SpectralNorm(target.Value, iterations), () => layer.Forward(input));
    }
}

/// <summary>State-space sequence layer over [batch, time, features]. Its cost grows linearly with length.</summary>
public sealed class Mamba : Module {
    private readonly int features;
    private readonly int innerSize;
    private readonly int stateSize;
    private readonly int kernelSize;
    private Parameter? inputWeights;
    private Parameter? outputWeights;
    private Parameter? logDecay;
    private Parameter? passThrough;
    private readonly Conv1D convolution;
    private readonly Dense stepSize;
    private readonly Dense inputMatrix;
    private readonly Dense outputMatrix;

    /// <summary>Creates the layer.</summary>
    /// <param name="features">Size of each token vector.</param>
    /// <param name="stateSize">Values remembered per channel.</param>
    /// <param name="kernelSize">Tokens seen by the short convolution.</param>
    /// <param name="expansion">How many times wider the inside is.</param>
    public Mamba(int features, int stateSize = 16, int kernelSize = 4, int expansion = 2) {
        Remember(new { features, stateSize, kernelSize, expansion });
        this.features = features;
        this.stateSize = stateSize;
        this.kernelSize = kernelSize;
        innerSize = features * expansion;
        convolution = AddChild(new Conv1D(innerSize, kernelSize, groups: innerSize), "convolution");
        stepSize = AddChild(new Dense(innerSize), "stepSize");
        inputMatrix = AddChild(new Dense(stateSize, useBias: false), "inputMatrix");
        outputMatrix = AddChild(new Dense(stateSize, useBias: false), "outputMatrix");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        inputWeights ??= AddParameter("inputWeights", Initializers.XavierUniform([features, 2 * innerSize]), outputsLast: true);
        outputWeights ??= AddParameter("outputWeights", Initializers.XavierUniform([innerSize, features]), outputsLast: true);
        logDecay ??= AddParameter("logDecay", (Tensor.Arange(stateSize) + 1f).Log().Expand(innerSize, -1));
        passThrough ??= AddParameter("passThrough", Tensor.Ones(innerSize));
        return Blocks.MambaBlock(input, inputWeights.Value, outputWeights.Value,
            // Padding only the start keeps each step from seeing later ones.
            signal => convolution.Forward(signal.Transpose(1, 2).Pad(2, kernelSize - 1, 0)).Transpose(1, 2),
            signal => SequenceModels.SelectiveScan(signal, (stepSize.Forward(signal) - 4f).Softplus(), -logDecay.Value.Exp(),
                                                   inputMatrix.Forward(signal), outputMatrix.Forward(signal), passThrough.Value));
    }
}

/// <summary>Shifts and scales each channel by fixed numbers. As a part of the model, the preparation that a pretrained network needs cannot be forgotten.</summary>
public sealed class NormalizeChannels : Module {
    private readonly float[] mean;
    private readonly float[] deviation;
    private readonly Tensor offset;
    private readonly Tensor scale;

    /// <summary>Creates the layer.</summary>
    /// <param name="mean">Mean of each channel, which is taken away.</param>
    /// <param name="deviation">Standard deviation of each channel, by which the rest is divided.</param>
    public NormalizeChannels(float[] mean, float[] deviation) {
        this.mean = [.. mean];
        this.deviation = [.. deviation];
        offset = Tensor.FromArray([.. mean], mean.Length, 1, 1);
        scale = Tensor.FromArray([.. deviation], deviation.Length, 1, 1);
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => (input - offset) / scale;
}
