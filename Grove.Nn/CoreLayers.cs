using Grove.Core;

namespace Grove.Nn;

/// <summary>Fully connected layer. The input size is taken from the first call.</summary>
/// <remarks>The layer for tables and for the end of almost every network. For images use <see cref="Conv2D"/> first, because a dense layer does not know which pixels are neighbors. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Dense" /></example>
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
    protected override Tensor Run(Tensor input) {
        if (weights is null) {
            weights = AddParameter("weights", Initializers.XavierUniform([units, input.Size(-1)]));
            if (useBias) {
                bias = AddParameter("bias", Tensor.Zeros(units));
            }
        }
        Tensor output = weights.Multiply(input);
        output = bias is null ? output : output + bias.Value;
        return activation is null ? output : activation(output);
    }
}

/// <summary>Looks up a learned vector for each token id.</summary>
/// <remarks>The first layer for texts, and for table columns with many categories. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Embedding" /></example>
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
    protected override Tensor Run(Tensor input) {
        weights ??= AddParameter("weights", Tensor.Randn(count, size));
        return weights.Lookup(input);
    }
}

/// <summary>Joins every dimension after the first into one.</summary>
/// <remarks>Use it before a <see cref="Dense"/> layer if the exact place matters. The image size is then fixed. Otherwise use <see cref="GlobalAvgPool"/>. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class Flatten : Module {
    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => input.Reshape(input.Size(0), -1);
}

/// <summary>Runs modules one after another.</summary>
/// <remarks>Use it whenever each layer takes the output of the one before. For anything else, write a <see cref="Module"/>. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Sequential" /></example>
public sealed class Sequential : Module {
    private readonly Module[] layers;

    /// <summary>Creates the chain.</summary>
    /// <param name="layers">Modules in the order they run. Their names are "0", "1" and so on.</param>
    public Sequential(params Module[] layers) : this(layers.Index().Select(entry => (entry.Index.ToString(), entry.Item))) { }

    private Sequential(IEnumerable<(string Name, Module Layer)> parts) {
        foreach ((string name, Module layer) in parts) {
            if (Children.Any(child => child.Name == name)) {
                throw new ArgumentException($"Two layers have the name '{name}'.", nameof(parts));
            }
            AddChild(layer, name);
        }
        layers = [.. Children.Select(child => child.Value)];
    }

    /// <summary>Creates a chain whose layers have names, such as ("body", body) and ("head", new Dense(10)).</summary>
    /// <param name="parts">Names and modules in the order they run.</param>
    /// <returns>The chain.</returns>
    public static Sequential Named(params (string Name, Module Layer)[] parts) => new(parts);

    /// <summary>A layer by its name.</summary>
    /// <param name="name">Name of the layer, or its position in a chain without names.</param>
    public Module this[string name] => layers[Position(name)];

    /// <summary>The first part of the chain, up to and including a layer. It shares its weights with this chain.</summary>
    /// <param name="name">Name of the last layer to keep.</param>
    /// <returns>A shorter chain. The layers keep their names.</returns>
    public Sequential Until(string name) => new(Children.Take(Position(name) + 1));

    /// <summary>The chain without its last layers, for example without the head. It shares its weights with this chain.</summary>
    /// <param name="count">Number of layers to leave out.</param>
    /// <returns>A shorter chain. The layers keep their names.</returns>
    public Sequential WithoutLast(int count = 1) => new(Children.Take(layers.Length - count));

    /// <summary>Fixes the first layers, up to and including the named one, so that only the later ones learn.</summary>
    /// <param name="name">Name of the last layer to fix.</param>
    public void FreezeUntil(string name) => Until(name).Freeze();

    private int Position(string name) {
        int position = Children.Index().FirstOrDefault(entry => entry.Item.Name == name, (-1, default)).Index;
        return position >= 0 ? position : throw new ArgumentException($"There is no layer '{name}'. Layers: {string.Join(", ", Children.Select(child => child.Name))}.", nameof(name));
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        foreach (Module layer in layers) {
            input = layer.Forward(input);
        }
        return input;
    }
}

/// <summary>Adds the input back onto the output of a module.</summary>
/// <remarks>Use it in networks with more than a few layers. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Residual" /></example>
public sealed class Residual : Module {
    private readonly Module body;

    /// <summary>Creates the wrapper.</summary>
    /// <param name="body">Module whose output has the same shape as its input.</param>
    public Residual(Module body) => this.body = AddChild(body);

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Blocks.Residual(input, body.Forward);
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
    protected override Tensor Run(Tensor input)
        => Tensor.Cat(dim, branches.Select(branch => branch.Forward(input)).ToArray());
}

/// <summary>Stacks several separate copies of a block, each with its own weights.</summary>
/// <remarks>Use it for deep networks of equal blocks. To use the same weights several times instead, put the same object into a <see cref="Sequential"/> more than once. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Repeat" /></example>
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
        Remember(new { count, createBlock = blocks });
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => copies.Forward(input);
}
