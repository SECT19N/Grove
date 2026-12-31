namespace Grove.Core;

public sealed partial class Tensor {
    /// <summary>Slides filters over signals or images.</summary>
    /// <param name="input">Tensor shaped [batch, channels, length] or [batch, channels, height, width].</param>
    /// <param name="weights">Tensor shaped [filters, channels / groups, ...kernel].</param>
    /// <param name="stride">How far the filters move each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Distance between kernel elements.</param>
    /// <param name="groups">Number of channel groups that do not see each other.</param>
    /// <returns>Tensor shaped [batch, filters, ...output].</returns>
    public static Tensor Convolve(Tensor input, Tensor weights, int stride = 1, int padding = 0, int dilation = 1, int groups = 1)
        => Convolve(input, weights, (stride, stride), (padding, padding), (dilation, dilation), groups);

    /// <summary>Slides filters over images, with numbers of their own for height and width. Signals use only those for the width.</summary>
    /// <param name="input">Tensor shaped [batch, channels, length] or [batch, channels, height, width].</param>
    /// <param name="weights">Tensor shaped [filters, channels / groups, ...kernel].</param>
    /// <param name="stride">How far the filters move each step.</param>
    /// <param name="padding">Zeros added on each side: above and below, and left and right.</param>
    /// <param name="dilation">Distance between kernel elements.</param>
    /// <param name="groups">Number of channel groups that do not see each other.</param>
    /// <returns>Tensor shaped [batch, filters, ...output].</returns>
    /// <remarks>Use it if the height should shrink slower or faster than the width, as in networks that read lines of text. A graphics chip leaves uneven windows to the processor.</remarks>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="UnevenConvolution" /></example>
    public static Tensor Convolve(Tensor input, Tensor weights, (int Height, int Width) stride, (int Height, int Width) padding, (int Height, int Width) dilation, int groups = 1) {
        CheckConvolution(input, weights, input.Size(1), weights.Size(1), weights.Size(0), groups, nameof(input));
        bool flat = input.Rank is 3;
        int height = flat ? 1 : input.Size(2), kernelHeight = flat ? 1 : weights.Size(2), top = flat ? 0 : padding.Height;
        WindowShape shape = new(input.Size(1), height, input.Size(-1), weights.Size(0),
                                OutputLength(height, kernelHeight, stride.Height, top, dilation.Height), OutputLength(input.Size(-1), weights.Size(-1), stride.Width, padding.Width, dilation.Width),
                                kernelHeight, weights.Size(-1), top, padding.Width, stride, dilation, 1, groups);
        int batch = input.Size(0);
        int[] outputShape = flat ? [batch, shape.Filters, shape.OutputWidth] : [batch, shape.Filters, shape.OutputHeight, shape.OutputWidth];
        return OperationTrace.Add("Conv", Record(ConvolveForward("Conv", input, weights, batch, shape, outputShape),
            new Edge(input, gradient => ConvolveInputGradient("Conv", gradient, weights, batch, shape, input.shape)),
            new Edge(weights, gradient => ConvolveWeightGradient("Conv", input, gradient, batch, shape, weights.shape))), input, weights, stride.Height, stride.Width, padding.Height, padding.Width, dilation.Height, dilation.Width, groups);
    }

    /// <summary>Transposed convolution: spreads every input value over the output through a filter.</summary>
    /// <param name="input">Tensor shaped [batch, channels, length] or [batch, channels, height, width].</param>
    /// <param name="weights">Tensor shaped [channels, filters / groups, ...kernel].</param>
    /// <param name="stride">Distance between the outputs of neighbouring inputs.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Distance between kernel elements.</param>
    /// <param name="groups">Number of channel groups that do not see each other.</param>
    /// <returns>Tensor shaped [batch, filters, ...output].</returns>
    public static Tensor ConvolveTransposed(Tensor input, Tensor weights, int stride = 1, int padding = 0, int dilation = 1, int groups = 1)
        => ConvolveTransposed(input, weights, (stride, stride), (padding, padding), (dilation, dilation), groups);

    /// <summary>Transposed convolution with numbers of their own for height and width. Signals use only those for the width.</summary>
    /// <param name="input">Tensor shaped [batch, channels, length] or [batch, channels, height, width].</param>
    /// <param name="weights">Tensor shaped [channels, filters / groups, ...kernel].</param>
    /// <param name="stride">Distance between the outputs of neighbouring inputs.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Distance between kernel elements.</param>
    /// <param name="groups">Number of channel groups that do not see each other.</param>
    /// <returns>Tensor shaped [batch, filters, ...output].</returns>
    public static Tensor ConvolveTransposed(Tensor input, Tensor weights, (int Height, int Width) stride, (int Height, int Width) padding, (int Height, int Width) dilation, int groups = 1) {
        CheckConvolution(input, weights, input.Size(1), weights.Size(0) / groups, weights.Size(1) * groups, groups, nameof(input));
        bool flat = input.Rank is 3;
        int height = flat ? 1 : input.Size(2), kernelHeight = flat ? 1 : weights.Size(2), top = flat ? 0 : padding.Height;
        static int Grown(int size, int kernel, int cut, int stride, int dilation) => Math.Max(0, (size - 1) * stride - 2 * cut + dilation * (kernel - 1) + 1);
        // This is the convolution that would turn the output back into the input, run in reverse.
        WindowShape reverse = new(weights.Size(1) * groups, Grown(height, kernelHeight, top, stride.Height, dilation.Height), Grown(input.Size(-1), weights.Size(-1), padding.Width, stride.Width, dilation.Width), input.Size(1),
                                  height, input.Size(-1), kernelHeight, weights.Size(-1), top, padding.Width, stride, dilation, 1, groups);
        int batch = input.Size(0);
        int[] outputShape = flat ? [batch, reverse.Channels, reverse.Width] : [batch, reverse.Channels, reverse.Height, reverse.Width];
        return OperationTrace.Add("ConvTranspose", Record(ConvolveInputGradient("ConvTranspose", input, weights, batch, reverse, outputShape),
            new Edge(input, gradient => ConvolveForward("ConvTranspose", gradient, weights, batch, reverse, input.shape)),
            new Edge(weights, gradient => ConvolveWeightGradient("ConvTranspose", gradient, input, batch, reverse, weights.shape))), input, weights, stride.Height, stride.Width, padding.Height, padding.Width, dilation.Height, dilation.Width, groups);
    }

    /// <summary>Largest value in each window. Padding never wins, and of equal values the first gets the gradient.</summary>
    /// <param name="input">Tensor shaped [batch, channels, length] or [batch, channels, height, width].</param>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">How far the window moves each step.</param>
    /// <param name="padding">Extra positions on each side.</param>
    /// <returns>The largest values.</returns>
    public static Tensor SlidingMax(Tensor input, int size, int stride, int padding = 0) => SlidingMax(input, (size, size), (stride, stride), (padding, padding), (1, 1));

    /// <summary>Largest value in each window, with numbers of their own for height and width. Signals use only those for the width.</summary>
    /// <param name="input">Tensor shaped [batch, channels, length] or [batch, channels, height, width].</param>
    /// <param name="size">Number of values in a window.</param>
    /// <param name="stride">How far the window moves each step.</param>
    /// <param name="padding">Extra positions on each side. They never win.</param>
    /// <param name="dilation">Distance between the values of a window.</param>
    /// <returns>The largest values.</returns>
    public static Tensor SlidingMax(Tensor input, (int Height, int Width) size, (int Height, int Width) stride, (int Height, int Width) padding, (int Height, int Width) dilation) {
        bool flat = input.Rank is 3;
        int height = flat ? 1 : input.Size(2), kernelHeight = flat ? 1 : size.Height, top = flat ? 0 : padding.Height, planes = input.Size(0) * input.Size(1);
        WindowShape shape = new(1, height, input.Size(-1), 1, OutputLength(height, kernelHeight, stride.Height, top, dilation.Height), OutputLength(input.Size(-1), size.Width, stride.Width, padding.Width, dilation.Width),
                                kernelHeight, size.Width, top, padding.Width, stride, dilation, 1, 1);
        int[] outputShape = flat ? [input.Size(0), input.Size(1), shape.OutputWidth] : [input.Size(0), input.Size(1), shape.OutputHeight, shape.OutputWidth];
        using OperationStep? step = OperationMeter.Step("MaxPool", input.storage.Length);
        if (MaxPoolOnDevice(input, planes, shape, outputShape) is Tensor onDevice) {
            return onDevice;
        }
        (float[] values, int[] positions) = ConvolutionKernels.MaxPool(input.data, planes, shape);
        return OperationTrace.Add("MaxPool", Record(new Tensor(values, outputShape), new Edge(input, null, (gradient, total) => {
            float[] own = gradient.data;
            for (int i = 0; i < positions.Length; i++) {
                total[positions[i]] += own[i];
            }
        }, "MaxPool")), input, size.Height, size.Width, stride.Height, stride.Width, padding.Height, padding.Width, dilation.Height, dilation.Width);
    }

    /// <summary>Output length of a sliding window, or 0 when it does not fit.</summary>
    private static int OutputLength(int size, int kernelSize, int stride, int padding, int dilation) {
        int room = size + 2 * padding - dilation * (kernelSize - 1) - 1;
        return room < 0 ? 0 : room / stride + 1;
    }

    /// <summary>Gives clear errors for sizes that do not fit together.</summary>
    private static void CheckConvolution(Tensor input, Tensor weights, int channels, int channelsPerGroup, int filters, int groups, string name) {
        if (input.Rank is not (3 or 4) || weights.Rank != input.Rank) {
            throw new ArgumentException($"Input and weights must both have 3 or both have 4 dimensions, got {input.Rank} and {weights.Rank}.", name);
        }
        if (channels != channelsPerGroup * groups || filters % groups is not 0) {
            throw new ArgumentException($"The weights expect {channelsPerGroup * groups} input channels in {groups} groups, but the input has {channels}.", name);
        }
    }
}
