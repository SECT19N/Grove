using Grove.Core;

namespace Grove.Nn;

/// <summary>Convolution and pooling over any number of spatial dimensions, built from tensor operations so gradients can flow.</summary>
public static class Convolution {
    /// <summary>For every output position and kernel element, the flat input position it reads. Positions outside the input get the element count of the input.</summary>
    /// <param name="inputShape">Spatial size of the input.</param>
    /// <param name="kernelShape">Spatial size of the kernel.</param>
    /// <param name="outputShape">Spatial size of the output.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <returns>Flat positions, ordered by output position and then kernel element.</returns>
    public static int[] WindowIndices(int[] inputShape, int[] kernelShape, int[] outputShape, int stride, int padding, int dilation)
        => WindowIndices(inputShape, kernelShape, outputShape, Alike(stride, inputShape), Alike(padding, inputShape), Alike(dilation, inputShape));

    static int[] WindowIndices(int[] inputShape, int[] kernelShape, int[] outputShape, int[] stride, int[] padding, int[] dilation)
        => Indices(inputShape, kernelShape, outputShape, (axis, output, kernel) => output * stride[axis] - padding[axis] + kernel * dilation[axis]);

    /// <summary>The same table for a transposed convolution, which spreads each input value over the output.</summary>
    /// <param name="inputShape">Spatial size of the input.</param>
    /// <param name="kernelShape">Spatial size of the kernel.</param>
    /// <param name="outputShape">Spatial size of the output.</param>
    /// <param name="stride">Gap between the outputs of neighbouring inputs.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <returns>Flat positions, ordered by output position and then kernel element.</returns>
    public static int[] TransposedWindowIndices(int[] inputShape, int[] kernelShape, int[] outputShape, int stride, int padding,
                                                int dilation)
        => TransposedWindowIndices(inputShape, kernelShape, outputShape, Alike(stride, inputShape), Alike(padding, inputShape), Alike(dilation, inputShape));

    static int[] TransposedWindowIndices(int[] inputShape, int[] kernelShape, int[] outputShape, int[] stride, int[] padding, int[] dilation)
        => Indices(inputShape, kernelShape, outputShape, (axis, output, kernel) => {
            int shifted = output + padding[axis] - kernel * dilation[axis];
            return shifted % stride[axis] is 0 ? shifted / stride[axis] : -1;
        });

    static int[] Alike(int value, int[] spatial) => [.. Enumerable.Repeat(value, spatial.Length)];

    /// <summary>Convolution of [batch, inChannels, ...spatial] with weights [outChannels, inChannels / groups, ...kernel].</summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="weights">Kernel weights.</param>
    /// <param name="bias">One value per output channel, or null.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups. Each output sees only its own group.</param>
    /// <returns>Tensor shaped [batch, outChannels, ...spatial].</returns>
    public static Tensor Conv(Tensor input, Tensor weights, Tensor? bias, int stride = 1, int padding = 0, int dilation = 1,
                              int groups = 1)
        => input.Rank is 3 or 4
            ? AddBias(Tensor.Convolve(input, weights, stride, padding, dilation, groups), bias)
            : ConvByWindows(input, weights, bias, stride, padding, dilation, groups);

    /// <summary>Convolution with numbers of their own for each spatial dimension.</summary>
    /// <param name="input">Tensor shaped [batch, inChannels, ...spatial].</param>
    /// <param name="weights">Kernel weights.</param>
    /// <param name="bias">One value per output channel, or null.</param>
    /// <param name="stride">How far the kernel moves each step, one number per spatial dimension.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups. Each output sees only its own group.</param>
    /// <returns>Tensor shaped [batch, outChannels, ...spatial].</returns>
    public static Tensor Conv(Tensor input, Tensor weights, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups = 1) {
        CheckSides(input, stride, padding, dilation);
        return input.Rank is 3 or 4 ? AddBias(Tensor.Convolve(input, weights, Flat(stride), Flat(padding), Flat(dilation), groups), bias) : ConvByWindows(input, weights, bias, stride, padding, dilation, groups);
    }

    /// <summary>The numbers for height and width. A signal has only a width.</summary>
    static (int Height, int Width) Flat(int[] sides) => (sides[0], sides[^1]);

    static void CheckSides(Tensor input, params int[][] settings) {
        if (settings.Any(sides => sides.Length != input.Rank - 2)) {
            throw new ArgumentException($"An input with {input.Rank} dimensions needs {input.Rank - 2} numbers for each setting, one per spatial dimension.");
        }
    }

    internal static Tensor ConvByWindows(Tensor input, Tensor weights, Tensor? bias, int stride, int padding, int dilation, int groups)
        => ConvByWindows(input, weights, bias, Alike(stride, SpatialShape(input.Shape)), Alike(padding, SpatialShape(input.Shape)), Alike(dilation, SpatialShape(input.Shape)), groups);

    /// <summary>The same convolution for any number of dimensions, built from general tensor operations. Slower, and used to check the fast one.</summary>
    internal static Tensor ConvByWindows(Tensor input, Tensor weights, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) {
        int[] inputShape = SpatialShape(input.Shape);
        int[] kernelShape = SpatialShape(weights.Shape);
        int[] outputShape = new int[inputShape.Length];
        for (int axis = 0; axis < inputShape.Length; axis++) {
            outputShape[axis] = OutputSize(inputShape[axis], kernelShape[axis], stride[axis], padding[axis], dilation[axis]);
        }
        int[] indices = WindowIndices(inputShape, kernelShape, outputShape, stride, padding, dilation);
        Tensor patches = Patches(input, indices, Product(outputShape), Product(kernelShape), 0);

        int outChannelsPerGroup = weights.Size(0) / groups;
        if (groups > 1 && groups == input.Size(1) && outChannelsPerGroup is 1) {
            // One filter per channel needs no matrix multiply.
            return Finish((patches * weights.Reshape(groups, 1, -1)).Sum(-1), bias, outputShape);
        }
        Tensor[] perGroup = new Tensor[groups];
        for (int group = 0; group < groups; group++) {
            Tensor groupWeights = weights.Slice(0, group * outChannelsPerGroup, (group + 1) * outChannelsPerGroup)
                                         .Reshape(outChannelsPerGroup, -1);
            perGroup[group] = ApplyKernel(patches, groupWeights, group, groups);
        }
        return Finish(Tensor.Cat(1, perGroup), bias, outputShape);
    }

    /// <summary>Transposed convolution with weights [inChannels, outChannels / groups, ...kernel].</summary>
    /// <param name="input">Input tensor shaped [batch, inChannels, ...spatial].</param>
    /// <param name="weights">Kernel weights.</param>
    /// <param name="bias">One value per output channel, or null.</param>
    /// <param name="stride">Gap between the outputs of neighbouring inputs.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <returns>Tensor shaped [batch, outChannels, ...spatial].</returns>
    public static Tensor ConvTranspose(Tensor input, Tensor weights, Tensor? bias, int stride = 1, int padding = 0,
                                       int dilation = 1, int groups = 1)
        => input.Rank is 3 or 4
            ? AddBias(Tensor.ConvolveTransposed(input, weights, stride, padding, dilation, groups), bias)
            : ConvTransposeByWindows(input, weights, bias, stride, padding, dilation, groups);

    /// <summary>Transposed convolution with numbers of their own for each spatial dimension.</summary>
    /// <param name="input">Input tensor shaped [batch, inChannels, ...spatial].</param>
    /// <param name="weights">Kernel weights.</param>
    /// <param name="bias">One value per output channel, or null.</param>
    /// <param name="stride">Gap between the outputs of neighbouring inputs, one number per spatial dimension.</param>
    /// <param name="padding">Values cut from each side of the output.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <returns>Tensor shaped [batch, outChannels, ...spatial].</returns>
    public static Tensor ConvTranspose(Tensor input, Tensor weights, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups = 1) {
        CheckSides(input, stride, padding, dilation);
        return input.Rank is 3 or 4 ? AddBias(Tensor.ConvolveTransposed(input, weights, Flat(stride), Flat(padding), Flat(dilation), groups), bias) : ConvTransposeByWindows(input, weights, bias, stride, padding, dilation, groups);
    }

    internal static Tensor ConvTransposeByWindows(Tensor input, Tensor weights, Tensor? bias, int stride, int padding, int dilation, int groups)
        => ConvTransposeByWindows(input, weights, bias, Alike(stride, SpatialShape(input.Shape)), Alike(padding, SpatialShape(input.Shape)), Alike(dilation, SpatialShape(input.Shape)), groups);

    /// <summary>The same transposed convolution for any number of dimensions, built from general tensor operations.</summary>
    internal static Tensor ConvTransposeByWindows(Tensor input, Tensor weights, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) {
        int[] inputShape = SpatialShape(input.Shape);
        int[] kernelShape = SpatialShape(weights.Shape);
        int[] outputShape = new int[inputShape.Length];
        for (int axis = 0; axis < inputShape.Length; axis++) {
            outputShape[axis] = (inputShape[axis] - 1) * stride[axis] - 2 * padding[axis] + dilation[axis] * (kernelShape[axis] - 1) + 1;
        }
        int[] indices = TransposedWindowIndices(inputShape, kernelShape, outputShape, stride, padding, dilation);
        Tensor patches = Patches(input, indices, Product(outputShape), Product(kernelShape), 0);

        int inChannelsPerGroup = weights.Size(0) / groups, outChannelsPerGroup = weights.Size(1);
        Tensor[] perGroup = new Tensor[groups];
        for (int group = 0; group < groups; group++) {
            Tensor groupWeights = weights.Slice(0, group * inChannelsPerGroup, (group + 1) * inChannelsPerGroup)
                                         .Permute(SwapFirstTwo(weights.Rank))
                                         .Reshape(outChannelsPerGroup, -1);
            perGroup[group] = ApplyKernel(patches, groupWeights, group, groups);
        }
        return Finish(Tensor.Cat(1, perGroup), bias, outputShape);
    }

    /// <summary>Largest value in each window. Padding never wins.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...spatial].</param>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">How far the window moves each step.</param>
    /// <param name="padding">Extra positions on each side.</param>
    /// <returns>The pooled tensor.</returns>
    public static Tensor MaxPool(Tensor input, int size, int stride, int padding = 0)
        => input.Rank is 3 or 4 ? Tensor.SlidingMax(input, size, stride, padding) : PoolAlike(input, size, stride, padding, float.NegativeInfinity, patches => patches.Max(-1));

    /// <summary>Largest value in each window, with numbers of their own for each spatial dimension. Padding never wins.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...spatial].</param>
    /// <param name="size">Number of values in a window, one number per spatial dimension.</param>
    /// <param name="stride">How far the window moves each step.</param>
    /// <param name="padding">Extra positions on each side.</param>
    /// <param name="dilation">Gap between the values of a window.</param>
    /// <returns>The pooled tensor.</returns>
    public static Tensor MaxPool(Tensor input, int[] size, int[] stride, int[] padding, int[] dilation) {
        CheckSides(input, size, stride, padding, dilation);
        return input.Rank is 3 or 4 ? Tensor.SlidingMax(input, Flat(size), Flat(stride), Flat(padding), Flat(dilation)) : Pool(input, size, stride, padding, dilation, float.NegativeInfinity, patches => patches.Max(-1));
    }

    /// <summary>Average of each window. Padding counts as zeros.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...spatial].</param>
    /// <param name="size">Window length on every axis.</param>
    /// <param name="stride">How far the window moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <returns>The pooled tensor.</returns>
    public static Tensor AvgPool(Tensor input, int size, int stride, int padding = 0)
        => PoolAlike(input, size, stride, padding, 0, patches => patches.Mean(-1));

    static Tensor PoolAlike(Tensor input, int size, int stride, int padding, float outsideValue, Func<Tensor, Tensor> reduce) {
        int[] spatial = SpatialShape(input.Shape);
        return Pool(input, Alike(size, spatial), Alike(stride, spatial), Alike(padding, spatial), Alike(1, spatial), outsideValue, reduce);
    }

    /// <summary>Gathers every window and reduces it to one value.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...spatial].</param>
    /// <param name="kernelShape">Number of values in a window.</param>
    /// <param name="stride">How far the window moves each step.</param>
    /// <param name="padding">Extra positions on each side.</param>
    /// <param name="dilation">Gap between the values of a window.</param>
    /// <param name="outsideValue">Value read by positions outside the input.</param>
    /// <param name="reduce">Turns the last dimension, one window, into one value.</param>
    /// <returns>The pooled tensor.</returns>
    static Tensor Pool(Tensor input, int[] kernelShape, int[] stride, int[] padding, int[] dilation, float outsideValue, Func<Tensor, Tensor> reduce) {
        int[] inputShape = SpatialShape(input.Shape);
        int[] outputShape = new int[inputShape.Length];
        for (int axis = 0; axis < inputShape.Length; axis++) {
            outputShape[axis] = OutputSize(inputShape[axis], kernelShape[axis], stride[axis], padding[axis], dilation[axis]);
        }
        int[] indices = WindowIndices(inputShape, kernelShape, outputShape, stride, padding, dilation);
        Tensor patches = Patches(input, indices, Product(outputShape), Product(kernelShape), outsideValue);
        return reduce(patches).Reshape(FullShape(input.Size(0), input.Size(1), outputShape));
    }

    /// <summary>Builds the table of input positions read by every output position and kernel element.</summary>
    /// <param name="inputShape">Spatial size of the input.</param>
    /// <param name="kernelShape">Spatial size of the kernel.</param>
    /// <param name="outputShape">Spatial size of the output.</param>
    /// <param name="inputCoordinate">Maps an axis and an output and kernel coordinate on it to an input coordinate.</param>
    /// <returns>Flat positions. Positions outside the input get the element count of the input.</returns>
    static int[] Indices(int[] inputShape, int[] kernelShape, int[] outputShape, Func<int, int, int, int> inputCoordinate) {
        int outputCount = Product(outputShape), kernelCount = Product(kernelShape), outside = Product(inputShape);
        int[] indices = new int[outputCount * kernelCount];
        for (int output = 0; output < outputCount; output++) {
            for (int kernel = 0; kernel < kernelCount; kernel++) {
                int outputRest = output, kernelRest = kernel, flat = 0, step = 1;
                bool inside = true;
                for (int axis = inputShape.Length - 1; axis >= 0; axis--) {
                    int coordinate = inputCoordinate(axis, outputRest % outputShape[axis], kernelRest % kernelShape[axis]);
                    outputRest /= outputShape[axis];
                    kernelRest /= kernelShape[axis];
                    inside &= coordinate >= 0 && coordinate < inputShape[axis];
                    flat += coordinate * step;
                    step *= inputShape[axis];
                }
                indices[output * kernelCount + kernel] = inside ? flat : outside;
            }
        }
        return indices;
    }

    /// <summary>Gathers the windows into [batch, channels, outputPositions, kernelElements].</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...spatial].</param>
    /// <param name="indices">Table of input positions to read.</param>
    /// <param name="outputCount">Number of output positions.</param>
    /// <param name="kernelCount">Number of kernel elements.</param>
    /// <param name="outsideValue">Value read by positions outside the input.</param>
    /// <returns>Tensor shaped [batch, channels, outputCount, kernelCount].</returns>
    static Tensor Patches(Tensor input, int[] indices, int outputCount, int kernelCount, float outsideValue) {
        int batch = input.Size(0), channels = input.Size(1);
        Tensor flat = Tensor.Cat(2, input.Reshape(batch, channels, -1), Tensor.Full(outsideValue, batch, channels, 1));
        float[] positions = Array.ConvertAll(indices, index => (float) index);
        return flat.IndexSelect(2, Tensor.FromArray(positions, positions.Length))
                   .Reshape(batch, channels, outputCount, kernelCount);
    }

    /// <summary>Multiplies one group's patches by its weights, giving [batch, outChannelsPerGroup, outputPositions].</summary>
    /// <param name="patches">Windows of all channels.</param>
    /// <param name="groupWeights">Weights of this group, shaped [outChannelsPerGroup, inChannelsPerGroup * kernelElements].</param>
    /// <param name="group">Index of the group.</param>
    /// <param name="groups">Number of groups.</param>
    /// <returns>Tensor shaped [batch, outChannelsPerGroup, outputPositions].</returns>
    static Tensor ApplyKernel(Tensor patches, Tensor groupWeights, int group, int groups) {
        int batch = patches.Size(0), channelsPerGroup = patches.Size(1) / groups;
        int outputCount = patches.Size(2), kernelCount = patches.Size(3);
        Tensor rows = patches.Slice(1, group * channelsPerGroup, (group + 1) * channelsPerGroup)
                             .Permute(0, 2, 1, 3)
                             .Reshape(batch, outputCount, channelsPerGroup * kernelCount);
        return rows.MatMul(groupWeights.T).Transpose(1, 2);
    }

    /// <summary>Adds one offset per channel.</summary>
    static Tensor AddBias(Tensor output, Tensor? bias) {
        if (bias is null) {
            return output;
        }
        int[] shape = new int[output.Rank];
        Array.Fill(shape, 1);
        shape[1] = -1;
        return output + bias.Reshape(shape);
    }

    /// <summary>Adds the bias and restores the spatial shape.</summary>
    /// <param name="output">Tensor shaped [batch, channels, outputPositions].</param>
    /// <param name="bias">One value per channel, or null.</param>
    /// <param name="outputShape">Spatial size of the output.</param>
    /// <returns>Tensor shaped [batch, channels, ...spatial].</returns>
    static Tensor Finish(Tensor output, Tensor? bias, int[] outputShape) {
        if (bias is not null) {
            output = output + bias.Reshape(1, -1, 1);
        }
        return output.Reshape(FullShape(output.Size(0), output.Size(1), outputShape));
    }

    /// <summary>Output length of a sliding window along one axis.</summary>
    /// <param name="size">Input length.</param>
    /// <param name="kernelSize">Window length.</param>
    /// <param name="stride">How far the window moves each step.</param>
    /// <param name="padding">Extra positions on each side.</param>
    /// <param name="dilation">Gap between window elements.</param>
    /// <returns>The output length, or 0 when the window does not fit.</returns>
    static int OutputSize(int size, int kernelSize, int stride, int padding, int dilation) {
        int room = size + 2 * padding - dilation * (kernelSize - 1) - 1;
        return room < 0 ? 0 : room / stride + 1;
    }

    /// <summary>Drops the first two dimensions.</summary>
    /// <param name="shape">Full shape.</param>
    /// <returns>The spatial dimensions.</returns>
    static int[] SpatialShape(int[] shape) => shape.Skip(2).ToArray();

    /// <summary>Puts batch and channels in front of the spatial dimensions.</summary>
    /// <param name="batch">Batch size.</param>
    /// <param name="channels">Number of channels.</param>
    /// <param name="spatial">Spatial dimensions.</param>
    /// <returns>The full shape.</returns>
    static int[] FullShape(int batch, int channels, int[] spatial) => [batch, channels, .. spatial];

    /// <summary>Dimension order that swaps the first two dimensions.</summary>
    /// <param name="rank">Number of dimensions.</param>
    /// <returns>The order to pass to Permute.</returns>
    static int[] SwapFirstTwo(int rank) {
        int[] order = Enumerable.Range(0, rank).ToArray();
        order[0] = 1;
        order[1] = 0;
        return order;
    }

    /// <summary>Multiplies sizes together.</summary>
    /// <param name="sizes">Sizes to multiply.</param>
    /// <returns>The product.</returns>
    static int Product(int[] sizes) {
        int product = 1;
        foreach (int size in sizes) {
            product *= size;
        }
        return product;
    }

    /// <summary>Pools to a fixed output size. Each output covers an equal share of the input.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...spatial].</param>
    /// <param name="outputSize">Output length of each spatial dimension.</param>
    /// <param name="average">Average each region instead of taking the maximum.</param>
    /// <returns>Tensor shaped [batch, channels, ...outputSize].</returns>
    public static Tensor AdaptivePool(Tensor input, int[] outputSize, bool average) {
        if (outputSize.Length != input.Rank - 2) {
            throw new ArgumentException($"Expected {input.Rank - 2} output sizes, got {outputSize.Length}.", nameof(outputSize));
        }
        for (int axis = 0; axis < outputSize.Length; axis++) {
            int dim = axis + 2, size = input.Size(dim), wanted = outputSize[axis];
            Tensor[] regions = new Tensor[wanted];
            for (int i = 0; i < wanted; i++) {
                Tensor region = input.Slice(dim, i * size / wanted, ((i + 1) * size + wanted - 1) / wanted);
                regions[i] = average ? region.Mean(dim, keepDim: true) : region.Max(dim, keepDim: true);
            }
            input = Tensor.Cat(dim, regions);
        }
        return input;
    }
}
