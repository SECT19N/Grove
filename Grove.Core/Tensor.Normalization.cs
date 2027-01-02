using System.Numerics;

namespace Grove.Core;

public sealed partial class Tensor {
    /// <summary>Batch normalization in one step, with the statistics of the batch itself.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...].</param>
    /// <param name="scale">One multiplier per channel.</param>
    /// <param name="shift">One offset per channel.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <returns>The normalized tensor, and the mean and variance of each channel, shaped [1, channels, 1, ...] and without gradients.</returns>
    public static (Tensor Output, Tensor Mean, Tensor Variance) NormalizeBatch(Tensor input, Tensor scale, Tensor shift, float epsilon = 1e-5f) {
        int channels = input.Size(1), batch = input.Size(0);
        if (scale.storage.Length != channels || shift.storage.Length != channels || input.storage.Length is 0) {
            throw new ArgumentException($"Batch normalization needs a batch that is not empty, and one scale and one shift for each of the {channels} channels.", nameof(scale));
        }
        int[] statisticsShape = new int[input.Rank];
        Array.Fill(statisticsShape, 1);
        statisticsShape[1] = channels;
        using OperationStep? step = OperationMeter.Step("BatchNormalization", input.storage.Length);
        if (NormalizeBatchOnDevice(input, scale, shift, epsilon, statisticsShape) is { } onDevice) {
            return onDevice;
        }
        int run = input.data.Length / (batch * channels), count = batch * run;
        // All numbers are read before the work is split. A copy from a device on another thread would be missing in a report.
        float[] values = input.data, scales = scale.data, shifts = shift.data, output = Arrays.Unfilled(values.Length), means = new float[channels], variances = new float[channels], inverse = new float[channels];
        ForEachChannel(channel => {
            double sum = 0, squares = 0;
            for (int row = 0; row < batch; row++) {
                sum += Total(values.AsSpan((row * channels + channel) * run, run));
            }
            float mean = (float) (sum / count);
            for (int row = 0; row < batch; row++) {
                squares += SquaredDistance(values.AsSpan((row * channels + channel) * run, run), mean);
            }
            means[channel] = mean;
            variances[channel] = (float) (squares / count);
            inverse[channel] = 1 / MathF.Sqrt(variances[channel] + epsilon);
            float factor = scales[channel] * inverse[channel], offset = shifts[channel];
            for (int row = 0; row < batch; row++) {
                int start = (row * channels + channel) * run;
                Rescale(values.AsSpan(start, run), mean, factor, offset, output.AsSpan(start, run));
            }
        });
        // All three gradients need the same two sums per channel, so they are kept for the last seen gradient.
        (Tensor Gradient, float[] Sums, float[] Products)? kept = null;
        Tensor result = Record(new Tensor(output, input.shape),
            new Edge(input, gradient => {
                (float[] sums, float[] products) = Statistics(gradient);
                using OperationStep? step = OperationMeter.Step("BatchNormalization", values.Length);
                float[] wanted = gradient.data, changes = Arrays.Unfilled(values.Length);
                ForEachChannel(channel => {
                    float factor = scales[channel] * inverse[channel], average = sums[channel] / count, slope = products[channel] / count * inverse[channel];
                    Vector<float> factors = new(factor), averages = new(average), slopes = new(slope), channelMean = new(means[channel]);
                    for (int row = 0; row < batch; row++) {
                        int position = (row * channels + channel) * run, end = position + run;
                        for (; position <= end - Vector<float>.Count; position += Vector<float>.Count) {
                            Vector<float> change = new Vector<float>(wanted, position) - averages - (new Vector<float>(values, position) - channelMean) * slopes;
                            (change * factors).CopyTo(changes, position);
                        }
                        for (; position < end; position++) {
                            changes[position] = (wanted[position] - average - (values[position] - means[channel]) * slope) * factor;
                        }
                    }
                });
                return new Tensor(changes, input.shape);
            }),
            new Edge(scale, gradient => new Tensor(Statistics(gradient).Products, scale.shape)),
            new Edge(shift, gradient => new Tensor(Statistics(gradient).Sums, shift.shape)));
        return (result, new Tensor(means, statisticsShape), new Tensor(variances, statisticsShape));

        void ForEachChannel(Action<int> body) => Kernels.Split(channels, values.Length, (start, end) => {
            for (int channel = start; channel < end; channel++) {
                body(channel);
            }
        });

        (float[] Sums, float[] Products) Statistics(Tensor gradient) {
            if (kept is { } known && ReferenceEquals(known.Gradient, gradient)) {
                return (known.Sums, known.Products);
            }
            using OperationStep? step = OperationMeter.Step("BatchNormalization", values.Length);
            float[] wanted = gradient.data, sums = new float[channels], products = new float[channels];
            ForEachChannel(channel => {
                double sum = 0, product = 0;
                for (int row = 0; row < batch; row++) {
                    int start = (row * channels + channel) * run;
                    sum += Total(wanted.AsSpan(start, run));
                    product += CenteredProduct(values.AsSpan(start, run), means[channel], wanted.AsSpan(start, run));
                }
                sums[channel] = (float) sum;
                products[channel] = (float) (product * inverse[channel]);
            });
            kept = (gradient, sums, products);
            return (sums, products);
        }
    }

    /// <summary>Brings each run of numbers to mean 0 and deviation 1, or only divides it by its root mean square. This is the part that layer, group, instance and RMS norm have in common.</summary>
    /// <param name="input">Any tensor whose length divides by the size.</param>
    /// <param name="size">Neighbouring numbers that belong together.</param>
    /// <param name="isCentered">False leaves the mean as it is and divides by the root mean square.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="name">Name of the norm for reports.</param>
    /// <returns>A tensor of the same shape.</returns>
    internal static Tensor NormalizeRows(Tensor input, int size, bool isCentered, float epsilon, string name) {
        int rows = input.storage.Length / size;
        using OperationStep? step = OperationMeter.Step(name, input.storage.Length);
        if (DeviceWith(input) is Device device) {
            (DeviceArray normal, DeviceArray numbers) = device.NormalizeRows(input.storage, rows, size, isCentered, epsilon);
            Tensor remote = On(normal, input.shape)!;
            return Record(remote, new Edge(input, gradient => NormalizeRowsGradient(gradient, remote, size, isCentered, name, null, numbers)));
        }
        float[] values = input.data, output = Arrays.Unfilled(values.Length), factors = new float[rows];
        Kernels.Split(rows, values.Length * 2L, (start, end) => {
            for (int row = start; row < end; row++) {
                ReadOnlySpan<float> own = values.AsSpan(row * size, size);
                double sum = 0, squares = 0;
                for (int first = 0; first < size && isCentered; first += SumPart) {
                    sum += Total(own[first..Math.Min(first + SumPart, size)]);
                }
                float mean = (float) (sum / size);
                for (int first = 0; first < size; first += SumPart) {
                    squares += SquaredDistance(own[first..Math.Min(first + SumPart, size)], mean);
                }
                factors[row] = 1 / MathF.Sqrt((float) (squares / size) + epsilon);
                Rescale(own, mean, factors[row], 0, output.AsSpan(row * size, size));
            }
        });
        Tensor result = new(output, input.shape);
        return Record(result, new Edge(input, gradient => NormalizeRowsGradient(gradient, result, size, isCentered, name, factors, null)));
    }

    /// <summary>Numbers that are added up in single precision before the sum goes on in double precision.</summary>
    const int SumPart = 4096;

    private static Tensor NormalizeRowsGradient(Tensor gradient, Tensor result, int size, bool isCentered, string name, float[]? factors, DeviceArray? remoteFactors) {
        int rows = result.storage.Length / size;
        using OperationStep? step = OperationMeter.Step(name, result.storage.Length);
        if (remoteFactors is not null && Device.Current is Device device) {
            return On(device.NormalizeRowsGradient(gradient.storage, result.storage, remoteFactors, rows, size, isCentered), result.shape)!;
        }
        OperationMeter.Because(OperationMeter.NotOnChip);
        // The device keeps two numbers for each row, and the second one is the factor.
        float[] own = factors ?? [.. remoteFactors!.Read(2 * rows).Where((_, i) => i % 2 is 1)], wanted = gradient.data, normal = result.data, changes = Arrays.Unfilled(normal.Length);
        Kernels.Split(rows, normal.Length * 2L, (start, end) => {
            for (int row = start; row < end; row++) {
                ReadOnlySpan<float> slopes = wanted.AsSpan(row * size, size), values = normal.AsSpan(row * size, size);
                Span<float> target = changes.AsSpan(row * size, size);
                double sum = 0, products = 0;
                for (int first = 0; first < size; first += SumPart) {
                    Range part = first..Math.Min(first + SumPart, size);
                    sum += isCentered ? Total(slopes[part]) : 0;
                    products += CenteredProduct(values[part], 0, slopes[part]);
                }
                float average = (float) (sum / size), slope = (float) (products / size), factor = own[row];
                int i = 0;
                for (; i <= size - Vector<float>.Count; i += Vector<float>.Count) {
                    ((new Vector<float>(slopes[i..]) - new Vector<float>(average) - new Vector<float>(values[i..]) * slope) * factor).CopyTo(target[i..]);
                }
                for (; i < size; i++) {
                    target[i] = (slopes[i] - average - values[i] * slope) * factor;
                }
            }
        });
        return new Tensor(changes, result.shape);
    }

    private static float Total(ReadOnlySpan<float> values) {
        Vector<float> lanes = Vector<float>.Zero;
        int i = 0;
        for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count) {
            lanes += new Vector<float>(values[i..]);
        }
        float total = Vector.Sum(lanes);
        for (; i < values.Length; i++) {
            total += values[i];
        }
        return total;
    }

    private static float SquaredDistance(ReadOnlySpan<float> values, float center) {
        Vector<float> lanes = Vector<float>.Zero, centers = new(center);
        int i = 0;
        for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count) {
            Vector<float> distance = new Vector<float>(values[i..]) - centers;
            lanes += distance * distance;
        }
        float total = Vector.Sum(lanes);
        for (; i < values.Length; i++) {
            total += (values[i] - center) * (values[i] - center);
        }
        return total;
    }

    private static float CenteredProduct(ReadOnlySpan<float> values, float center, ReadOnlySpan<float> weights) {
        Vector<float> lanes = Vector<float>.Zero, centers = new(center);
        int i = 0;
        for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count) {
            lanes += (new Vector<float>(values[i..]) - centers) * new Vector<float>(weights[i..]);
        }
        float total = Vector.Sum(lanes);
        for (; i < values.Length; i++) {
            total += (values[i] - center) * weights[i];
        }
        return total;
    }

    private static void Rescale(ReadOnlySpan<float> values, float center, float factor, float offset, Span<float> output) {
        Vector<float> centers = new(center), factors = new(factor), offsets = new(offset);
        int i = 0;
        for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count) {
            ((new Vector<float>(values[i..]) - centers) * factors + offsets).CopyTo(output[i..]);
        }
        for (; i < values.Length; i++) {
            output[i] = (values[i] - center) * factor + offset;
        }
    }
}
