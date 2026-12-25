using Grove.Core;

namespace Grove.Nn;

/// <summary>One small filter per channel, then a 1 by 1 convolution that mixes the channels. Much cheaper than a full convolution.</summary>
public sealed class DepthwiseSeparableConv : Module {
    private readonly int filters;
    private readonly int kernelSize;
    private readonly int stride;
    private readonly int padding;
    private Conv2D? depthwise;
    private Conv2D? pointwise;

    /// <summary>Creates the layer.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Side of the filters.</param>
    /// <param name="stride">Step of the filters.</param>
    /// <param name="padding">Zeros added on each side.</param>
    public DepthwiseSeparableConv(int filters, int kernelSize, int stride = 1, int padding = 0) {
        this.filters = filters;
        this.kernelSize = kernelSize;
        this.stride = stride;
        this.padding = padding;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        int channels = input.Size(1);
        depthwise ??= AddChild(new Conv2D(channels, kernelSize, stride, padding, groups: channels, useBias: false), "depthwise");
        pointwise ??= AddChild(new Conv2D(filters, 1), "pointwise");
        return pointwise.Forward(depthwise.Forward(input));
    }
}

/// <summary>Scales each channel by a weight worked out from the whole image.</summary>
public sealed class SqueezeExcite : Module {
    private readonly int reduction;
    private Parameter? squeezeWeights;
    private Parameter? exciteWeights;

    /// <summary>Creates the layer.</summary>
    /// <param name="reduction">How many times fewer values than channels are used in between.</param>
    public SqueezeExcite(int reduction = 16) => this.reduction = reduction;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        int channels = input.Size(1), hidden = Math.Max(1, channels / reduction);
        squeezeWeights ??= AddParameter("squeezeWeights", Initializers.HeUniform([channels, hidden]), outputsLast: true);
        exciteWeights ??= AddParameter("exciteWeights", Initializers.XavierUniform([hidden, channels]), outputsLast: true);
        return Blocks.SeBlock(input, squeezeWeights.Value, exciteWeights.Value);
    }
}

/// <summary>Two 3 by 3 convolutions with a shortcut around them, as in ResNet.</summary>
public sealed class ResidualBlock : Module {
    private readonly int filters;
    private readonly int stride;
    private readonly Sequential first;
    private readonly Sequential second;
    private Sequential? shortcut;

    /// <summary>Creates the block.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="stride">2 halves the height and width.</param>
    public ResidualBlock(int filters, int stride = 1) {
        this.filters = filters;
        this.stride = stride;
        first = AddChild(new Sequential(new Conv2D(filters, 3, stride, 1, useBias: false), new BatchNorm()), "first");
        second = AddChild(new Sequential(new Conv2D(filters, 3, 1, 1, useBias: false), new BatchNorm()), "second");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (shortcut is null && (stride is not 1 || input.Size(1) != filters)) {
            shortcut = AddChild(new Sequential(new Conv2D(filters, 1, stride, useBias: false), new BatchNorm()), "shortcut");
        }
        Tensor hidden = Activations.Relu(first.Forward(input));
        return Activations.Relu((shortcut?.Forward(input) ?? input) + second.Forward(hidden));
    }
}

/// <summary>Three convolutions with a shortcut around them, as in ResNet-50: narrow the channels, look at the neighbours, widen again.</summary>
public sealed class BottleneckBlock : Module {
    private readonly int filters;
    private readonly int stride;
    private readonly int expansion;
    private readonly Sequential first;
    private readonly Sequential second;
    private readonly Sequential third;
    private Sequential? shortcut;

    /// <summary>Creates the block.</summary>
    /// <param name="filters">Channels of the narrow part.</param>
    /// <param name="stride">2 halves the height and width.</param>
    /// <param name="expansion">How many times more output channels there are.</param>
    public BottleneckBlock(int filters, int stride = 1, int expansion = 4) {
        this.filters = filters;
        this.stride = stride;
        this.expansion = expansion;
        first = AddChild(VisionParts.ConvNorm(filters, 1), "first");
        second = AddChild(VisionParts.ConvNorm(filters, 3, stride), "second");
        third = AddChild(VisionParts.ConvNorm(filters * expansion, 1), "third");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (shortcut is null && (stride is not 1 || input.Size(1) != filters * expansion)) {
            shortcut = AddChild(VisionParts.ConvNorm(filters * expansion, 1, stride), "shortcut");
        }
        Tensor hidden = Activations.Relu(second.Forward(Activations.Relu(first.Forward(input))));
        return Activations.Relu((shortcut?.Forward(input) ?? input) + third.Forward(hidden));
    }
}

/// <summary>Widens the channels, filters each one on its own, weighs them, and narrows them again. EfficientNet and MobileNet are made of it.</summary>
public sealed class InvertedResidual : Module {
    private readonly int filters;
    private readonly int hiddenSize;
    private readonly int kernelSize;
    private readonly int stride;
    private readonly int squeezedSize;
    private readonly Func<Tensor, Tensor>? activation;
    private readonly Func<Tensor, Tensor>? squeezeActivation;
    private readonly Func<Tensor, Tensor>? gate;
    private Sequential? expand;
    private Sequential? depthwise;
    private Conv2D? reduce;
    private Conv2D? restore;
    private Sequential? project;

    /// <summary>Creates the block. It gets a shortcut when input and output have the same shape.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="hiddenSize">Channels in between. When the input has just as many, nothing is widened.</param>
    /// <param name="kernelSize">Side of the filters. It must be odd.</param>
    /// <param name="stride">2 halves the height and width.</param>
    /// <param name="squeezedSize">Values from which the weight of each channel is worked out, or 0 for no weighing.</param>
    /// <param name="activation">Function after the first two convolutions, or null for SiLU.</param>
    /// <param name="squeezeActivation">Function inside the weighing, or null for the same as <paramref name="activation"/>.</param>
    /// <param name="gate">Function that turns the results of the weighing into weights, or null for sigmoid.</param>
    public InvertedResidual(int filters, int hiddenSize, int kernelSize = 3, int stride = 1, int squeezedSize = 0, Func<Tensor, Tensor>? activation = null,
                            Func<Tensor, Tensor>? squeezeActivation = null, Func<Tensor, Tensor>? gate = null) {
        this.filters = filters;
        this.hiddenSize = hiddenSize;
        this.kernelSize = kernelSize;
        this.stride = stride;
        this.squeezedSize = squeezedSize;
        this.activation = activation;
        this.squeezeActivation = squeezeActivation;
        this.gate = gate;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        Func<Tensor, Tensor> activate = activation ?? Activations.Silu;
        if (depthwise is null) {
            if (input.Size(1) != hiddenSize) {
                expand = AddChild(VisionParts.ConvNorm(hiddenSize, 1), "expand");
            }
            depthwise = AddChild(VisionParts.ConvNorm(hiddenSize, kernelSize, stride, hiddenSize), "depthwise");
            if (squeezedSize > 0) {
                reduce = AddChild(new Conv2D(squeezedSize, 1), "reduce");
                restore = AddChild(new Conv2D(hiddenSize, 1), "restore");
            }
            project = AddChild(VisionParts.ConvNorm(filters, 1), "project");
        }
        Tensor hidden = activate(depthwise.Forward(expand is null ? input : activate(expand.Forward(input))));
        if (reduce is not null) {
            Tensor means = hidden.Mean(-1, keepDim: true).Mean(-2, keepDim: true);
            hidden *= (gate ?? Activations.Sigmoid)(restore!.Forward((squeezeActivation ?? activate)(reduce.Forward(means))));
        }
        Tensor output = project!.Forward(hidden);
        return stride is 1 && input.Size(1) == filters ? input + output : output;
    }
}

/// <summary>Large filters for each channel on its own, then a small network for each pixel, with a shortcut around both. ConvNeXt is made of it.</summary>
public sealed class ConvNextBlock : Module {
    private readonly int kernelSize;
    private readonly int expansion;
    private readonly float startScale;
    private readonly LayerNorm norm;
    private readonly DropPath drop;
    private Conv2D? depthwise;
    private Dense? widen;
    private Dense? narrow;
    private Parameter? scale;

    /// <summary>Creates the block. Input and output have the same shape.</summary>
    /// <param name="kernelSize">Side of the filters. It must be odd.</param>
    /// <param name="expansion">How many times more channels there are inside the small network.</param>
    /// <param name="startScale">Learned factor of the result at the start. A small one lets deep networks begin gently.</param>
    /// <param name="dropPath">Chance of skipping the block for a sample during training.</param>
    public ConvNextBlock(int kernelSize = 7, int expansion = 4, float startScale = 1e-6f, float dropPath = 0) {
        Remember(new { kernelSize, expansion, startScale, dropPath });
        this.kernelSize = kernelSize;
        this.expansion = expansion;
        this.startScale = startScale;
        norm = AddChild(new LayerNorm(1e-6f), "norm");
        drop = AddChild(new DropPath(dropPath), "drop");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        int channels = input.Size(1);
        depthwise ??= AddChild(new Conv2D(channels, kernelSize, padding: kernelSize / 2, groups: channels), "depthwise");
        widen ??= AddChild(new Dense(channels * expansion), "widen");
        narrow ??= AddChild(new Dense(channels), "narrow");
        scale ??= AddParameter("scale", Tensor.Full(startScale, channels));
        Tensor hidden = norm.Forward(depthwise.Forward(input).Permute(0, 2, 3, 1));                 // channels last, so that the small network sees one pixel at a time
        hidden = narrow.Forward(Activations.Gelu(widen.Forward(hidden))) * scale.Value;
        return input + drop.Forward(hidden.Permute(0, 3, 1, 2));
    }
}

/// <summary>Layer norm over the channels of each pixel, for images shaped [batch, channels, height, width].</summary>
public sealed class ChannelNorm : Module {
    private readonly float epsilon;
    private readonly LayerNorm norm;

    /// <summary>Creates the layer.</summary>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public ChannelNorm(float epsilon = 1e-6f) {
        this.epsilon = epsilon;
        norm = AddChild(new LayerNorm(this.epsilon), "norm");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => norm.Forward(input.Permute(0, 2, 3, 1)).Permute(0, 3, 1, 2);
}

/// <summary>Shared pieces of the blocks for images.</summary>
static class VisionParts {
    /// <summary>A convolution that keeps the size (or halves it), and a batch norm.</summary>
    public static Sequential ConvNorm(int filters, int kernelSize, int stride = 1, int groups = 1)
        => new(new Conv2D(filters, kernelSize, stride, kernelSize / 2, groups: groups, useBias: false), new BatchNorm());
}

/// <summary>Average pooling to a fixed output size, whatever the input size.</summary>
public sealed class AdaptiveAvgPool : Module {
    private readonly int[] size;

    /// <summary>Creates the layer.</summary>
    /// <param name="size">Output length of each spatial dimension.</param>
    public AdaptiveAvgPool(params int[] size) => this.size = size;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Convolution.AdaptivePool(input, size, average: true);
}

/// <summary>Max pooling to a fixed output size, whatever the input size.</summary>
public sealed class AdaptiveMaxPool : Module {
    private readonly int[] size;

    /// <summary>Creates the layer.</summary>
    /// <param name="size">Output length of each spatial dimension.</param>
    public AdaptiveMaxPool(params int[] size) => this.size = size;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Convolution.AdaptivePool(input, size, average: false);
}

/// <summary>Adds a border around the spatial dimensions of [batch, channels, ...].</summary>
public sealed class Pad : Module {
    private readonly int amount;
    private readonly PadMode mode;
    private readonly float value;

    /// <summary>Creates the layer.</summary>
    /// <param name="amount">Elements added on each side.</param>
    /// <param name="mode">What to fill with.</param>
    /// <param name="value">Fill value of the constant mode.</param>
    public Pad(int amount, PadMode mode = PadMode.Constant, float value = 0) {
        this.amount = amount;
        this.mode = mode;
        this.value = value;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        for (int dim = 2; dim < input.Rank; dim++) {
            input = input.Pad(dim, amount, amount, mode, value);
        }
        return input;
    }
}

/// <summary>Trades channels for resolution: [batch, channels * scale², height, width] to [batch, channels, height * scale, width * scale].</summary>
public sealed class PixelShuffle : Module {
    private readonly int scale;

    /// <summary>Creates the layer.</summary>
    /// <param name="scale">How many times height and width grow.</param>
    public PixelShuffle(int scale) => this.scale = scale;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        int batch = input.Size(0), channels = input.Size(1) / (scale * scale), height = input.Size(2), width = input.Size(3);
        return input.Reshape(batch, channels, scale, scale, height, width)
                    .Permute(0, 1, 4, 2, 5, 3)                  // [batch, channels, height, scale, width, scale]
                    .Reshape(batch, channels, height * scale, width * scale);
    }
}
