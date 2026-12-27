using Grove.Core;

namespace Grove.Nn;

/// <summary>Shared code of the convolution layers. Input is [batch, channels, ...spatial].</summary>
public abstract class ConvolutionLayer : Module {
    private readonly int dimensions;
    private readonly int filters;
    private readonly int kernelSize;
    private readonly int stride;
    private readonly int padding;
    private readonly int dilation;
    private readonly int groups;
    private readonly bool useBias;
    private readonly bool transposed;
    private Parameter? weights;
    private Parameter? bias;

    /// <summary>Stores the settings shared by all convolution layers.</summary>
    /// <param name="dimensions">Number of spatial dimensions.</param>
    /// <param name="transposed">Use a transposed convolution.</param>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Kernel length on every axis.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="useBias">Add a learned offset.</param>
    private protected ConvolutionLayer(int dimensions, bool transposed, int filters, int kernelSize, int stride, int padding,
                                       int dilation, int groups, bool useBias) {
        this.dimensions = dimensions;
        this.transposed = transposed;
        this.filters = filters;
        this.kernelSize = kernelSize;
        this.stride = stride;
        this.padding = padding;
        this.dilation = dilation;
        this.groups = groups;
        this.useBias = useBias;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (input.Rank != dimensions + 2) {
            throw new ArgumentException($"Expected {dimensions + 2} dimensions, got {input.Rank}.", nameof(input));
        }
        if (weights is null) {
            int inChannels = input.Size(1);
            int[] shape = new int[dimensions + 2];
            Array.Fill(shape, kernelSize);
            shape[0] = transposed ? inChannels : filters;
            shape[1] = (transposed ? filters : inChannels) / groups;
            weights = AddParameter("weights", Initializers.HeUniform(shape));
            if (useBias) {
                bias = AddParameter("bias", Tensor.Zeros(filters));
            }
        }
        if (weights.Packed is not null && !transposed && weights.Convolve(input, stride, padding, dilation, groups) is Tensor output) {
            return bias is null ? output : output + bias.Value.Reshape(-1, 1, 1);
        }
        return transposed
            ? Convolution.ConvTranspose(input, weights.Value, bias?.Value, stride, padding, dilation, groups)
            : Convolution.Conv(input, weights.Value, bias?.Value, stride, padding, dilation, groups);
    }
}

/// <summary>Convolution over one spatial dimension.</summary>
/// <remarks>Use it for series and sounds, [batch, channels, time], when patterns are short. For long memory use <see cref="Lstm"/> or attention. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class Conv1D : ConvolutionLayer {
    /// <summary>Creates the layer. The number of input channels is taken from the first call.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Kernel length on every axis.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="useBias">Add a learned offset.</param>
    public Conv1D(int filters, int kernelSize, int stride = 1, int padding = 0, int dilation = 1, int groups = 1, bool useBias = true)
        : base(1, false, filters, kernelSize, stride, padding, dilation, groups, useBias) { }
}

/// <summary>Convolution over two spatial dimensions.</summary>
/// <remarks>The layer for images. Small filters of size 3 with padding 1 are the usual choice. Use a stride of 2 to halve the image. For sounds and series use <see cref="Conv1D"/>. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Conv2D" /></example>
public sealed class Conv2D : ConvolutionLayer {
    /// <summary>Creates the layer. The number of input channels is taken from the first call.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Kernel length on every axis.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="useBias">Add a learned offset.</param>
    public Conv2D(int filters, int kernelSize, int stride = 1, int padding = 0, int dilation = 1, int groups = 1, bool useBias = true)
        : base(2, false, filters, kernelSize, stride, padding, dilation, groups, useBias) { }
}

/// <summary>Convolution over three spatial dimensions.</summary>
/// <remarks>Use it for volumes such as medical scans, and for short videos. It needs much memory. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class Conv3D : ConvolutionLayer {
    /// <summary>Creates the layer. The number of input channels is taken from the first call.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Kernel length on every axis.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="useBias">Add a learned offset.</param>
    public Conv3D(int filters, int kernelSize, int stride = 1, int padding = 0, int dilation = 1, int groups = 1, bool useBias = true)
        : base(3, false, filters, kernelSize, stride, padding, dilation, groups, useBias) { }
}

/// <summary>Transposed convolution over one spatial dimension.</summary>
public sealed class ConvTranspose1D : ConvolutionLayer {
    /// <summary>Creates the layer. The number of input channels is taken from the first call.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Kernel length on every axis.</param>
    /// <param name="stride">Gap between the outputs of neighbouring inputs.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="useBias">Add a learned offset.</param>
    public ConvTranspose1D(int filters, int kernelSize, int stride = 1, int padding = 0, int dilation = 1, int groups = 1,
                           bool useBias = true)
        : base(1, true, filters, kernelSize, stride, padding, dilation, groups, useBias) { }
}

/// <summary>Transposed convolution over two spatial dimensions.</summary>
/// <remarks>Use it to make images larger inside a network, for example in a generator. <see cref="Upsample"/> followed by <see cref="Conv2D"/> avoids the checkerboard patterns it can leave. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="ConvTranspose2D" /></example>
public sealed class ConvTranspose2D : ConvolutionLayer {
    /// <summary>Creates the layer. The number of input channels is taken from the first call.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Kernel length on every axis.</param>
    /// <param name="stride">Gap between the outputs of neighbouring inputs.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="useBias">Add a learned offset.</param>
    public ConvTranspose2D(int filters, int kernelSize, int stride = 1, int padding = 0, int dilation = 1, int groups = 1,
                           bool useBias = true)
        : base(2, true, filters, kernelSize, stride, padding, dilation, groups, useBias) { }
}

/// <summary>Transposed convolution over three spatial dimensions.</summary>
public sealed class ConvTranspose3D : ConvolutionLayer {
    /// <summary>Creates the layer. The number of input channels is taken from the first call.</summary>
    /// <param name="filters">Number of output channels.</param>
    /// <param name="kernelSize">Kernel length on every axis.</param>
    /// <param name="stride">Gap between the outputs of neighbouring inputs.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="useBias">Add a learned offset.</param>
    public ConvTranspose3D(int filters, int kernelSize, int stride = 1, int padding = 0, int dilation = 1, int groups = 1,
                           bool useBias = true)
        : base(3, true, filters, kernelSize, stride, padding, dilation, groups, useBias) { }
}

/// <summary>Shared code of the pooling layers. Input is [batch, channels, ...spatial].</summary>
public abstract class PoolingLayer : Module {
    private readonly int size;
    private readonly int stride;
    private readonly int padding;
    private readonly bool average;
    private readonly int dimensions;

    /// <summary>Stores the settings shared by all pooling layers.</summary>
    /// <param name="dimensions">Number of spatial dimensions.</param>
    /// <param name="average">Average the window instead of taking the maximum.</param>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">Step of the window, or null for the window length.</param>
    /// <param name="padding">Extra positions on each side.</param>
    private protected PoolingLayer(int dimensions, bool average, int size, int? stride, int padding) {
        this.dimensions = dimensions;
        this.average = average;
        this.size = size;
        this.stride = stride ?? size;
        this.padding = padding;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (input.Rank != dimensions + 2) {
            throw new ArgumentException($"Expected {dimensions + 2} dimensions, got {input.Rank}.", nameof(input));
        }
        return average ? Convolution.AvgPool(input, size, stride, padding) : Convolution.MaxPool(input, size, stride, padding);
    }
}

/// <summary>Max pooling over one spatial dimension.</summary>
public sealed class MaxPool1D : PoolingLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="size">Window length.</param>
    /// <param name="stride">Step of the window, or null for the window length.</param>
    /// <param name="padding">Extra positions on each side.</param>
    public MaxPool1D(int size, int? stride = null, int padding = 0) : base(1, false, size, stride, padding) { }
}

/// <summary>Max pooling over two spatial dimensions.</summary>
/// <remarks>Use it between convolutions to make images smaller. It keeps the strongest answer of each square, wherever it was. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="MaxPool2D" /></example>
public sealed class MaxPool2D : PoolingLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">Step of the window, or null for the window length.</param>
    /// <param name="padding">Extra positions on each side.</param>
    public MaxPool2D(int size, int? stride = null, int padding = 0) : base(2, false, size, stride, padding) { }
}

/// <summary>Max pooling over three spatial dimensions.</summary>
public sealed class MaxPool3D : PoolingLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">Step of the window, or null for the window length.</param>
    /// <param name="padding">Extra positions on each side.</param>
    public MaxPool3D(int size, int? stride = null, int padding = 0) : base(3, false, size, stride, padding) { }
}

/// <summary>Average pooling over one spatial dimension.</summary>
public sealed class AvgPool1D : PoolingLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="size">Window length.</param>
    /// <param name="stride">Step of the window, or null for the window length.</param>
    /// <param name="padding">Zeros added on each side.</param>
    public AvgPool1D(int size, int? stride = null, int padding = 0) : base(1, true, size, stride, padding) { }
}

/// <summary>Average pooling over two spatial dimensions.</summary>
public sealed class AvgPool2D : PoolingLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">Step of the window, or null for the window length.</param>
    /// <param name="padding">Zeros added on each side.</param>
    public AvgPool2D(int size, int? stride = null, int padding = 0) : base(2, true, size, stride, padding) { }
}

/// <summary>Average pooling over three spatial dimensions.</summary>
public sealed class AvgPool3D : PoolingLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">Step of the window, or null for the window length.</param>
    /// <param name="padding">Zeros added on each side.</param>
    public AvgPool3D(int size, int? stride = null, int padding = 0) : base(3, true, size, stride, padding) { }
}

/// <summary>Averages each channel over all spatial positions.</summary>
/// <remarks>Use it at the end of a CNN. Unlike <see cref="Flatten"/>, it works for every image size and needs far fewer weights after it. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="GlobalAvgPool" /></example>
public sealed class GlobalAvgPool : Module {
    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => input.Reshape(input.Size(0), input.Size(1), -1).Mean(-1);
}

/// <summary>Takes the largest value of each channel over all spatial positions.</summary>
public sealed class GlobalMaxPool : Module {
    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => input.Reshape(input.Size(0), input.Size(1), -1).Max(-1);
}

/// <summary>Makes spatial dimensions larger.</summary>
public sealed class Upsample : Module {
    private readonly int scale;
    private readonly bool smooth;

    /// <summary>Creates the layer.</summary>
    /// <param name="scale">How many times each spatial dimension grows.</param>
    /// <param name="smooth">Interpolate between values (bilinear for images) instead of repeating them.</param>
    public Upsample(int scale, bool smooth = false) {
        this.scale = scale;
        this.smooth = smooth;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        for (int dim = 2; dim < input.Rank; dim++) {
            input = smooth ? Resampling.Linear(input, dim, input.Size(dim) * scale) : input.RepeatInterleave(scale, dim);
        }
        return input;
    }
}
