using Grove.Core;

namespace Grove.Nn;

/// <summary>Fully connected layer. The input size is taken from the first call.</summary>
public sealed class Dense : Module {
    private readonly int units;
    private readonly bool useBias;
    private readonly Func<Tensor, Tensor>? activation;
    private Parameter? weights;
    private Parameter? bias;

    /// <summary>Creates the layer.</summary>
    /// <param name="units">Number of outputs.</param>
    /// <param name="activation">Function applied to the output, or null.</param>
    /// <param name="useBias">Add a learned offset.</param>
    public Dense(int units, Func<Tensor, Tensor>? activation = null, bool useBias = true) {
        this.units = units;
        this.activation = activation;
        this.useBias = useBias;
    }

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) {
        if (weights is null) {
            weights = AddParameter("weights", Initializers.XavierUniform([units, input.Size(-1)]));
            if (useBias) {
                bias = AddParameter("bias", Tensor.Zeros(units));
            }
        }
        Tensor output = bias is null ? input.MatMul(weights.Value.T) : Layers.Dense(input, weights.Value, bias.Value);
        return activation is null ? output : activation(output);
    }
}

/// <summary>Looks up a learned vector for each token id.</summary>
public sealed class Embedding : Module {
    private readonly int count;
    private readonly int size;
    private Parameter? weights;

    /// <summary>Creates the layer.</summary>
    /// <param name="count">Number of different ids.</param>
    /// <param name="size">Length of each vector.</param>
    public Embedding(int count, int size) {
        this.count = count;
        this.size = size;
    }

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) {
        weights ??= AddParameter("weights", Tensor.Randn(count, size));
        return Layers.Embedding(input, weights.Value);
    }
}

/// <summary>Joins every dimension after the first into one.</summary>
public sealed class Flatten : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => input.Reshape(input.Size(0), -1);
}

/// <summary>Runs modules one after another.</summary>
public sealed class Sequential : Module {
    private readonly Module[] layers;

    /// <summary>Creates the chain.</summary>
    /// <param name="layers">Modules in the order they run.</param>
    public Sequential(params Module[] layers) {
        this.layers = layers;
        foreach (Module layer in layers) {
            AddChild(layer);
        }
    }

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) {
        foreach (Module layer in layers) {
            input = layer.Forward(input);
        }
        return input;
    }
}

/// <summary>Adds the input back onto the output of a module.</summary>
public sealed class Residual : Module {
    private readonly Module body;

    /// <summary>Creates the wrapper.</summary>
    /// <param name="body">Module whose output has the same shape as its input.</param>
    public Residual(Module body) => this.body = AddChild(body);

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Blocks.Residual(input, body.Forward);
}

/// <summary>Runs modules side by side on the same input and joins their outputs.</summary>
public sealed class Concatenate : Module {
    private readonly Module[] branches;
    private readonly int dim;

    /// <summary>Joins along the last dimension.</summary>
    /// <param name="branches">Modules that each receive the input.</param>
    public Concatenate(params Module[] branches) : this(-1, branches) { }

    /// <summary>Joins along a chosen dimension.</summary>
    /// <param name="dim">Dimension to join. Negative values count from the end.</param>
    /// <param name="branches">Modules that each receive the input.</param>
    public Concatenate(int dim, params Module[] branches) {
        this.dim = dim;
        this.branches = branches;
        foreach (Module branch in branches) {
            AddChild(branch);
        }
    }

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input)
        => Tensor.Cat(dim, branches.Select(branch => branch.Forward(input)).ToArray());
}

/// <summary>Stacks several separate copies of a block, each with its own weights.</summary>
public sealed class Repeat : Module {
    private readonly Sequential copies;

    /// <summary>Creates the stack.</summary>
    /// <param name="count">Number of copies.</param>
    /// <param name="createBlock">Function that builds one new block.</param>
    public Repeat(int count, Func<Module> createBlock) {
        Module[] blocks = new Module[count];
        for (int i = 0; i < count; i++) {
            blocks[i] = createBlock();
        }
        copies = AddChild(new Sequential(blocks));
    }

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => copies.Forward(input);
}
