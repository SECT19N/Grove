namespace Grove.Core;

// The places where a tensor operation may run on a device. Each returns null to let the CPU do the work.
public sealed partial class Tensor {
    /// <summary>Below this many elements, element-wise work is faster on the CPU, even with the copy.</summary>
    internal const int SmallestDeviceTensor = 4096;

    /// <summary>Multiplications from which a device beats the CPU although everything has to be copied. Measured on an Iris Xe.</summary>
    const long WorthCopying = 30_000_000;

    /// <summary>The same for matrix products.</summary>
    const long WorthCopyingMatrix = 16_000_000;

    private static Tensor? On(DeviceArray? result, int[] shape) {
        if (result is null) {
            return null;
        }
        OperationMeter.RanOnDevice();
        return new Tensor(new Storage(result, Kernels.Count(shape)), shape);
    }

    /// <summary>The device, if one is in use and the numbers are already there.</summary>
    private static Device? DeviceWith(params ReadOnlySpan<Tensor> tensors) {
        if (Device.Current is not Device device) {
            return null;
        }
        bool isLarge = false;
        foreach (Tensor tensor in tensors) {
            if (tensor.storage.Length >= SmallestDeviceTensor) {
                if (tensor.storage.IsOnlyOnDevice) {
                    OperationMeter.Because(OperationMeter.NoKernel);         // unless the device does it after all
                    return device;
                }
                isLarge = true;
            }
        }
        OperationMeter.Because(isLarge ? OperationMeter.NotOnChip : OperationMeter.TooSmall);
        return null;
    }

    /// <summary>The same numbers with another shape, without a history.</summary>
    internal Tensor Viewed(int[] target) => new(storage, target);

    /// <summary>Adds two tensors of the same shape on the device, or returns null.</summary>
    internal static Tensor? AddOnDevice(Tensor a, Tensor b) => CombineOnDevice<AddOperation>(a, b, a.shape);

    private static Tensor? CombineOnDevice<TOperation>(Tensor a, Tensor b, int[] result) where TOperation : struct, IBinaryOperation {
        if (DeviceWith(a, b) is not Device device) {
            return null;
        }
        if (Kernels.Count(result) < SmallestDeviceTensor) {
            OperationMeter.Because(OperationMeter.TooSmall);
            return null;
        }
        PairOperation? operation = (object) default(TOperation) switch {
            AddOperation => PairOperation.Add, SubtractOperation => PairOperation.Subtract, MultiplyOperation => PairOperation.Multiply, DivideOperation => PairOperation.Divide,
            LeftOperation => PairOperation.Left, MaximumOperation => PairOperation.Maximum, MinimumOperation => PairOperation.Minimum, GreaterOperation => PairOperation.Greater,
            GreaterOrEqualOperation => PairOperation.GreaterOrEqual, EqualOperation => PairOperation.Equal, _ => null
        };
        (int[] sizes, int[] aStrides, int[] bStrides) = Kernels.MergeDimensions(result, Kernels.BroadcastStrides(a.shape, result), Kernels.BroadcastStrides(b.shape, result));
        return operation is PairOperation known ? On(device.Pair(known, a.storage, b.storage, sizes, aStrides, bStrides), result) : null;
    }

    private Tensor? OnDevice(PairOperation operation) => On(DeviceWith(this)?.Pair(operation, storage, Scalar(0).storage, [storage.Length], [1], [0]), shape);

    private static Device? DeviceForConvolution(Tensor input, int batch, WindowShape shape) {
        if (shape.Groups > 1) {
            return shape.Groups == shape.Channels && shape.Channels == shape.Filters ? DeviceWith(input) : null;
        }
        if (Device.Current is not Device device) {
            return null;
        }
        long work = (long) batch * shape.Filters * shape.OutputHeight * shape.OutputWidth * shape.Terms;
        if (work >= (input.storage.IsOnlyOnDevice ? WorthCopying / 10 : WorthCopying)) {
            OperationMeter.Because(OperationMeter.NoKernel);         // unless the device does it after all
            return device;
        }
        OperationMeter.Because(work >= WorthCopying / 10 ? OperationMeter.NotOnChip : OperationMeter.TooSmall);
        return null;
    }

    private static Tensor ConvolveForward(string name, Tensor input, Tensor weights, int batch, WindowShape shape, int[] outputShape) {
        using OperationStep? step = OperationMeter.Step(name, input.storage.Length);
        return On(DeviceForConvolution(input, batch, shape)?.Convolve(input.storage, weights.storage, batch, shape), outputShape)
            ?? new Tensor(ConvolutionKernels.Forward(input.data, weights.data, batch, shape), outputShape);
    }

    private static Tensor ConvolveInputGradient(string name, Tensor gradient, Tensor weights, int batch, WindowShape shape, int[] inputShape) {
        using OperationStep? step = OperationMeter.Step(name, gradient.storage.Length);
        return On(DeviceForConvolution(gradient, batch, shape)?.ConvolveInputGradient(gradient.storage, weights.storage, batch, shape), inputShape)
            ?? new Tensor(ConvolutionKernels.InputGradient(gradient.data, weights.data, batch, shape), inputShape);
    }

    private static Tensor ConvolveWeightGradient(string name, Tensor input, Tensor gradient, int batch, WindowShape shape, int[] weightShape) {
        using OperationStep? step = OperationMeter.Step(name, input.storage.Length);
        return On(DeviceForConvolution(input, batch, shape)?.ConvolveWeightGradient(input.storage, gradient.storage, batch, shape), weightShape)
            ?? new Tensor(ConvolutionKernels.WeightGradient(input.data, gradient.data, batch, shape), weightShape);
    }

    private static Tensor? MatMulOnDevice(Tensor left, Tensor right, int rows, int inner, int columns, int[] result) {
        if (Device.Current is not Device device) {
            return null;
        }
        long work = (long) rows * inner * columns;
        if (work >= WorthCopyingMatrix && left.storage.Length == (long) rows * inner && right.storage.Length == (long) inner * columns) {
            OperationMeter.Because(OperationMeter.NoKernel);         // unless the device does it after all
            return On(device.MatMul(left.storage, right.storage, rows, inner, columns), result);
        }
        // A product with a batch has no kernel. It counts as small only if all of its matrices together are.
        long matrices = Kernels.Count(result.AsSpan(0, Math.Max(0, result.Length - 2)));
        OperationMeter.Because(work * matrices >= WorthCopyingMatrix ? OperationMeter.NoKernel : OperationMeter.TooSmall);
        return null;
    }

    /// <summary>input.MatMul(weights.T) on the device. Turning the weights around costs little next to a product of this size.</summary>
    private static Tensor? MultiplyRowsOnDevice(Tensor input, Tensor weights, int rows, int[] result) {
        int outputs = weights.shape[0], inputs = weights.shape[1];
        if (Device.Current is null) {
            return null;
        }
        if ((long) rows * inputs * outputs < WorthCopyingMatrix) {
            OperationMeter.Because(OperationMeter.TooSmall);
            return null;
        }
        Tensor turned = new(Kernels.Permute(weights.data, weights.shape, [1, 0]), [inputs, outputs]);
        return MatMulOnDevice(input, turned, rows, inputs, outputs, result);
    }

    private static Tensor? MaxPoolOnDevice(Tensor input, int planes, WindowShape shape, int[] outputShape) {
        if (DeviceWith(input) is not Device device || device.MaxPool(input.storage, planes, shape) is not (DeviceArray values, DeviceArray positions)) {
            return null;
        }
        return Record(On(values, outputShape)!, new Edge(input, gradient => {
            using OperationStep? step = OperationMeter.Step("MaxPool", input.storage.Length);
            if (Device.Current is Device current && On(current.MaxPoolGradient(gradient.storage, positions, planes, shape), input.shape) is Tensor result) {
                return result;
            }
            // Without the device, the CPU finds the largest values again.
            (_, int[] places) = ConvolutionKernels.MaxPool(input.data, planes, shape);
            float[] total = new float[input.storage.Length], own = gradient.data;
            for (int i = 0; i < places.Length; i++) {
                total[places[i]] += own[i];
            }
            return new Tensor(total, input.shape);
        }));
    }

    /// <summary>Batch normalization whose large steps run on the device. The few sums per channel are finished on the CPU in double precision.</summary>
    private static (Tensor Output, Tensor Mean, Tensor Variance)? NormalizeBatchOnDevice(Tensor input, Tensor scale, Tensor shift, float epsilon, int[] statisticsShape) {
        if (DeviceWith(input) is not Device device) {
            return null;
        }
        int batch = input.Size(0), channels = input.Size(1), run = input.storage.Length / (batch * channels), count = batch * run;
        float[] means = new float[channels], variances = new float[channels], inverse = new float[channels], none = new float[channels];
        (float[] parts, int partLength) = device.ChannelSums(input.storage, null, none, batch, channels, run);
        int partCount = (run + partLength - 1) / partLength;
        for (int channel = 0; channel < channels; channel++) {
            double sum = 0, squares = 0;
            ForEachPart(channel, (first, _, length) => sum += (double) first * length);
            double mean = sum / count;
            ForEachPart(channel, (first, second, length) => squares += second + length * (first - mean) * (first - mean));
            means[channel] = (float) mean;
            variances[channel] = (float) (squares / count);
            inverse[channel] = 1 / MathF.Sqrt(variances[channel] + epsilon);
        }
        float[] factors = [.. inverse.Select((value, channel) => scale.data[channel] * value)];
        Tensor output = On(device.Rescale(input.storage, null, means, factors, shift.data, none, batch, channels, run), input.shape)!;

        (Tensor Gradient, float[] Sums, float[] Products)? kept = null;
        Tensor result = Record(output,
            new Edge(input, gradient => {
                (float[] sums, float[] products) = Statistics(gradient);
                using OperationStep? step = OperationMeter.Step("BatchNormalization", input.storage.Length);
                float[] offsets = [.. sums.Select(sum => -sum / count)], slopes = [.. products.Select((product, channel) => product / count * inverse[channel])];
                return On(device.Rescale(input.storage, gradient.storage, means, factors, offsets, slopes, batch, channels, run), input.shape)!;
            }),
            new Edge(scale, gradient => new Tensor(Statistics(gradient).Products, scale.shape)),
            new Edge(shift, gradient => new Tensor(Statistics(gradient).Sums, shift.shape)));
        return (result, new Tensor(means, statisticsShape), new Tensor(variances, statisticsShape));

        void ForEachPart(int channel, Action<float, float, int> add) {
            for (int row = 0; row < batch; row++) {
                for (int part = 0; part < partCount; part++) {
                    int place = 2 * ((row * channels + channel) * partCount + part);
                    add(parts[place], parts[place + 1], Math.Min(partLength, run - part * partLength));
                }
            }
        }

        (float[] Sums, float[] Products) Statistics(Tensor gradient) {
            if (kept is { } known && ReferenceEquals(known.Gradient, gradient)) {
                return (known.Sums, known.Products);
            }
            using OperationStep? step = OperationMeter.Step("BatchNormalization", input.storage.Length);
            (parts, _) = device.ChannelSums(input.storage, gradient.storage, means, batch, channels, run);
            OperationMeter.RanOnDevice();
            float[] sums = new float[channels], products = new float[channels];
            for (int channel = 0; channel < channels; channel++) {
                double sum = 0, product = 0;
                ForEachPart(channel, (first, second, _) => (sum, product) = (sum + first, product + second));
                sums[channel] = (float) sum;
                products[channel] = (float) (product * inverse[channel]);
            }
            kept = (gradient, sums, products);
            return (sums, products);
        }
    }
}
