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

    /// <summary>The device, if one is in use and some of the numbers are only there. Even a few stay there, because reading them means waiting for everything that was started before.</summary>
    private static Device? DeviceWith(params ReadOnlySpan<Tensor> tensors) {
        if (Device.Current is not Device device) {
            return null;
        }
        bool isLarge = false;
        foreach (Tensor tensor in tensors) {
            if (tensor.storage.IsOnlyOnDevice) {
                OperationMeter.Because(OperationMeter.NoKernel);             // unless the device does it after all
                return device;
            }
            isLarge |= tensor.storage.Length >= SmallestDeviceTensor;
        }
        OperationMeter.Because(isLarge ? OperationMeter.NotOnChip : OperationMeter.TooSmall);
        return null;
    }

    /// <summary>The same numbers with another shape, without a history.</summary>
    internal Tensor Viewed(int[] target) => new(storage, target);

    /// <summary>Adds two tensors of the same shape on the device, or returns null.</summary>
    internal static Tensor? AddOnDevice(Tensor a, Tensor b) => CombineOnDevice<AddOperation>(a, b, a.shape);

    private static Tensor? CombineOnDevice<TOperation>(Tensor a, Tensor b, int[] result) where TOperation : struct, IBinaryOperation {
        if (Device.Current is null) {
            return null;
        }
        return CombineOnDevice((object) default(TOperation) switch {
            AddOperation => PairOperation.Add, SubtractOperation => PairOperation.Subtract, MultiplyOperation => PairOperation.Multiply, DivideOperation => PairOperation.Divide,
            LeftOperation => PairOperation.Left, MaximumOperation => PairOperation.Maximum, MinimumOperation => PairOperation.Minimum, GreaterOperation => PairOperation.Greater,
            GreaterOrEqualOperation => PairOperation.GreaterOrEqual, EqualOperation => PairOperation.Equal, _ => throw new NotSupportedException($"{typeof(TOperation).Name} has no name for devices.")
        }, a, b, result);
    }

    private static Tensor? CombineOnDevice(PairOperation operation, Tensor a, Tensor b, int[] result) {
        if (DeviceWith(a, b) is not Device device) {
            return null;
        }
        (int[] sizes, int[] aStrides, int[] bStrides) = Kernels.MergeDimensions(result, Kernels.BroadcastStrides(a.shape, result), Kernels.BroadcastStrides(b.shape, result));
        return On(device.Pair(operation, a.storage, b.storage, sizes, aStrides, bStrides), result);
    }

    /// <summary>Applies an operation to every element on the device, or returns null. Some operations need a second number.</summary>
    private Tensor? OnDevice(PairOperation operation, float second = 0) => On(DeviceWith(this)?.Pair(operation, storage, Scalar(second).storage, [storage.Length], [1], [0]), shape);

    /// <summary>Reorders the dimensions on the device, or returns null. This is a copy that reads with other steps.</summary>
    private Tensor? ReorderOnDevice(int[] order, int[] result) {
        if (DeviceWith(this) is not Device device) {
            return null;
        }
        int[] own = Strides.Contiguous(shape), moved = Array.ConvertAll(order, dim => own[dim]);
        (int[] sizes, int[] strides, _) = Kernels.MergeDimensions(result, moved, Strides.Contiguous(result));
        return On(device.Pair(PairOperation.Left, storage, Scalar(0).storage, sizes, strides, new int[sizes.Length]), result);
    }

    private static Tensor? ChooseOnDevice(Tensor condition, Tensor a, Tensor b, int[] result) {
        if (DeviceWith(condition, a, b) is not Device device) {
            return null;
        }
        // Dimensions that all three walk through evenly become one.
        int[][] strides = Array.ConvertAll([condition, a, b], tensor => Kernels.BroadcastStrides(tensor.shape, result));
        List<int> sizes = [];
        List<int>[] merged = [[], [], []];
        for (int dim = 0; dim < result.Length; dim++) {
            if (result[dim] is 1) {
                continue;
            }
            bool joins = sizes.Count > 0;
            for (int i = 0; joins && i < 3; i++) {
                joins = merged[i][^1] == strides[i][dim] * result[dim];
            }
            if (joins) {
                sizes[^1] *= result[dim];
            } else {
                sizes.Add(result[dim]);
            }
            for (int i = 0; i < 3; i++) {
                if (joins) {
                    merged[i][^1] = strides[i][dim];
                } else {
                    merged[i].Add(strides[i][dim]);
                }
            }
        }
        return On(device.Choose(condition.storage, a.storage, b.storage, [.. sizes], [.. merged[0]], [.. merged[1]], [.. merged[2]]), result);
    }

    /// <summary>The device, if the gradient of an input should be added up there. It should if any of the numbers are there already.</summary>
    /// <param name="gradient">Gradient of the result.</param>
    /// <param name="input">The input.</param>
    /// <param name="isSumThere">True if the sum for the input is on the device.</param>
    internal static Device? DeviceForGradient(Tensor gradient, Tensor input, bool isSumThere)
        => Device.Current is Device device && input.storage.Length >= SmallestDeviceTensor
            && (isSumThere || input.storage.IsOnlyOnDevice || gradient.storage.IsOnlyOnDevice) ? device : null;

    /// <summary>The numbers, wherever they are.</summary>
    internal Storage Numbers => storage;

    /// <summary>One step of an optimizer with one running value for each weight, or null if the processor should do it.</summary>
    /// <param name="kind">The optimizer.</param>
    /// <param name="weights">Current weights.</param>
    /// <param name="gradient">Their gradient.</param>
    /// <param name="state">The running value, or null at the start.</param>
    /// <param name="rate">Step size.</param>
    /// <param name="first">Momentum or decay, or for Adagrad the small number that avoids dividing by zero.</param>
    /// <param name="second">The small number of RMSprop, or the second decay of Lion.</param>
    /// <param name="third">Weight decay of Lion.</param>
    internal static (Tensor Weights, Tensor State)? UpdateOnDevice(UpdateKind kind, Tensor weights, Tensor gradient, Tensor? state, float rate, float first, float second = 0, float third = 0) {
        if (DeviceWith(weights, gradient) is not Device device) {
            return null;
        }
        using OperationStep? step = OperationMeter.Step("UpdateStep", weights.storage.Length);
        (DeviceArray newWeights, DeviceArray newState) = device.Update(kind, weights.storage, gradient.storage, state?.storage, rate, first, second, third);
        return (On(newWeights, weights.shape)!, On(newState, weights.shape)!);
    }

    private static Device? DeviceForConvolution(Tensor input, int batch, WindowShape shape) {
        if (shape.Groups > 1 && shape.Groups == shape.Channels && shape.Channels == shape.Filters) {
            return DeviceWith(input);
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

    /// <summary>Matrix products on the device, or null. A turned side is stored with its last two dimensions swapped.</summary>
    private static Tensor? MatMulOnDevice(Tensor left, bool isLeftTurned, Tensor right, bool isRightTurned, int rows, int inner, int columns, int[] result) {
        if (DeviceForProducts((long) Kernels.Count(result) * inner, left, right) is not Device device) {
            return null;
        }
        // The rows of a dense layer may already include the batch, so the shape of the result does not tell.
        int batch = (int) (Kernels.Count(result) / ((long) rows * columns));
        return On(device.MatMul(left.storage, isLeftTurned, right.storage, isRightTurned, batch, rows, inner, columns), result);
    }

    /// <summary>The device, if products with this many multiplications are worth it.</summary>
    private static Device? DeviceForProducts(long work, params ReadOnlySpan<Tensor> tensors) {
        if (Device.Current is not Device device) {
            return null;
        }
        bool isThere = false;
        foreach (Tensor tensor in tensors) {
            isThere |= tensor.storage.IsOnlyOnDevice;
        }
        if (isThere || work >= WorthCopyingMatrix) {
            OperationMeter.Because(OperationMeter.NoKernel);         // unless the device does it after all
            return device;
        }
        OperationMeter.Because(work >= WorthCopyingMatrix / 10 ? OperationMeter.NotOnChip : OperationMeter.TooSmall);
        return null;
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

    /// <summary>Batch normalization on the device. The processor waits for nothing, not even for the statistics.</summary>
    private static (Tensor Output, Tensor Mean, Tensor Variance)? NormalizeBatchOnDevice(Tensor input, Tensor scale, Tensor shift, float epsilon, int[] statisticsShape) {
        if (DeviceWith(input) is not Device device) {
            return null;
        }
        int batch = input.Size(0), channels = input.Size(1), run = input.storage.Length / (batch * channels);
        (DeviceArray values, DeviceArray means, DeviceArray variances, DeviceArray factors) = device.NormalizeChannels(input.storage, scale.storage, shift.storage, epsilon, batch, channels, run);
        // All three gradients need the same two sums per channel, so they are kept for the last seen gradient.
        (Tensor Gradient, DeviceArray Scale, DeviceArray Shift)? kept = null;
        Tensor result = Record(On(values, input.shape)!,
            new Edge(input, gradient => {
                (DeviceArray scales, DeviceArray shifts) = Products(gradient);
                using OperationStep? step = OperationMeter.Step("BatchNormalization", input.storage.Length);
                return On(device.NormalizeChannelsGradient(input.storage, gradient.storage, scale.storage, factors, scales, shifts, batch, channels, run), input.shape)!;
            }),
            new Edge(scale, gradient => On(Products(gradient).Scale, scale.shape)!),
            new Edge(shift, gradient => On(Products(gradient).Shift, shift.shape)!));
        return (result, On(means, statisticsShape)!, On(variances, statisticsShape)!);

        (DeviceArray Scale, DeviceArray Shift) Products(Tensor gradient) {
            if (kept is { } known && ReferenceEquals(known.Gradient, gradient)) {
                return (known.Scale, known.Shift);
            }
            using OperationStep? step = OperationMeter.Step("BatchNormalization", input.storage.Length);
            (DeviceArray scales, DeviceArray shifts) = device.NormalizeChannelsProducts(input.storage, gradient.storage, factors, batch, channels, run);
            OperationMeter.RanOnDevice();
            kept = (gradient, scales, shifts);
            return (scales, shifts);
        }
    }
}
