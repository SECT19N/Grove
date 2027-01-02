namespace Grove.Core;

public sealed partial class Tensor {
    /// <summary>The same as input.MatMul(weights.T), but without the cost of turning the weights around.</summary>
    /// <param name="input">Tensor shaped [..., inputs].</param>
    /// <param name="weights">Tensor shaped [outputs, inputs].</param>
    /// <returns>Tensor shaped [..., outputs].</returns>
    internal static Tensor MultiplyRows(Tensor input, Tensor weights) {
        int inputs = weights.Size(1), outputs = weights.Size(0);
        if (input.Rank is 0 || input.Size(-1) != inputs) {
            throw new ArgumentException($"The weights expect {inputs} inputs, but the tensor is [{string.Join(", ", input.shape)}].", nameof(input));
        }
        int rows = input.storage.Length / Math.Max(1, inputs);
        int[] result = [.. input.shape[..^1], outputs];
        using OperationStep? step = OperationMeter.Step("MultiplyRows", Math.Max(input.storage.Length, weights.storage.Length));
        return OperationTrace.Add("MultiplyRows", Record(MatMulOnDevice(input, false, weights, true, rows, inputs, outputs, result) ?? new Tensor(Kernels.MatMulTransposed(input.data, weights.data, rows, inputs, outputs), result),
            new Edge(input, gradient => gradient.MatMul(weights)),
            new Edge(weights, gradient => ProductOfTurned(gradient.Reshape(-1, outputs), true, input.Reshape(-1, inputs), false))), input, weights);
    }

    /// <summary>Multiplies with packed weights. The gradient passes as if nothing had been rounded, and unpacks the weights again, so nothing large is kept in between.</summary>
    /// <param name="input">Tensor shaped [..., inputs].</param>
    /// <param name="weights">Packed matrix.</param>
    /// <returns>Tensor shaped [..., outputs].</returns>
    internal static Tensor MultiplyPacked(Tensor input, PackedWeights weights) {
        int inputs = weights.OutputsLast ? weights.Shape[0] : weights.Shape[1], outputs = weights.OutputsLast ? weights.Shape[1] : weights.Shape[0];
        if (input.Rank is 0 || input.Size(-1) != inputs) {
            throw new ArgumentException($"The weights expect {inputs} inputs, but the tensor is [{string.Join(", ", input.shape)}].", nameof(input));
        }
        using OperationStep? step = OperationMeter.Step("MultiplyPacked", Math.Max(input.storage.Length, (long) inputs * outputs));
        int rows = input.storage.Length / Math.Max(1, inputs);
        int[] result = [.. input.shape[..^1], outputs];
        return OperationTrace.Add("MultiplyPacked", Record(PackedOnDevice(input, weights, rows, isBack: false, result) ?? OperationTrace.Hidden(OnProcessor), new Edge(input, gradient => {
            using (OperationStep? step = OperationMeter.Step("MultiplyPacked", Math.Max(gradient.storage.Length, (long) inputs * outputs))) {
                if (PackedOnDevice(gradient, weights, rows, isBack: true, input.shape) is Tensor onDevice) {
                    return onDevice;
                }
            }
            return weights.OutputsLast ? MultiplyRows(gradient, weights.Unpack()) : gradient.MatMul(weights.Unpack());
        })), input, weights);

        Tensor OnProcessor() {
            if (weights.Multiply(input.data, rows) is float[] output) {
                return new Tensor(output, result);
            }
            using IDisposable pause = Autograd.NoGrad();
            return new Tensor((weights.OutputsLast ? input.Reshape(-1, inputs).MatMul(weights.Unpack()) : MultiplyRows(input, weights.Unpack())).data, result);
        }
    }

    /// <summary>The product with packed weights on the device, or its way back. Null if the processor should do it.</summary>
    private static Tensor? PackedOnDevice(Tensor values, PackedWeights weights, int rows, bool isBack, int[] result)
        => DeviceForProducts((long) rows * weights.Shape[0] * weights.Shape[1], values) is Device device && weights.ForDevice() is PackedCodes codes
            ? On(device.MultiplyPacked(values.storage, codes, rows, isBack), result) : null;

    /// <summary>Convolution with 8-bit filters, or null if it cannot run directly. Gradients need the normal way.</summary>
    /// <param name="input">Tensor shaped [batch, channels, height, width].</param>
    /// <param name="weights">Packed filters.</param>
    /// <param name="stride">How far the filters move each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Distance between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <returns>Tensor shaped [batch, filters, height, width], or null.</returns>
    internal static Tensor? ConvolvePacked(Tensor input, PackedWeights weights, int stride, int padding, int dilation, int groups) {
        int[] shape = weights.Shape;
        if (weights.Matrix is not { CanMultiply: true } matrix || groups is not 1 || shape.Length is not 4 || input.Rank is not 4 || input.Size(1) != shape[1] || (input.RequiresGrad && Autograd.IsRecording)) {
            return null;
        }
        WindowShape window = new(shape[1], input.Size(2), input.Size(3), shape[0], OutputLength(input.Size(2), shape[2], stride, padding, dilation),
                                 OutputLength(input.Size(3), shape[3], stride, padding, dilation), shape[2], shape[3], padding, padding, stride, dilation, 1, 1);
        using OperationStep? step = OperationMeter.Step("ConvPacked", input.storage.Length);
        return new Tensor(matrix.Convolve(input.data, input.Size(0), window, weights.Scales), [input.Size(0), shape[0], window.OutputHeight, window.OutputWidth]);
    }
}
