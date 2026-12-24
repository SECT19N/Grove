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
