using System.Numerics;

namespace Grove.Core;

// Common calculations of several steps, done in one pass. They give the same as their single steps, with far less memory to go through.
public sealed partial class Tensor {
    /// <summary>Probabilities over the last dimension, or their logarithms.</summary>
    /// <param name="input">Raw scores.</param>
    /// <param name="isLogarithm">True for the logarithms.</param>
    /// <returns>A tensor of the same shape.</returns>
    internal static Tensor SoftmaxOverLast(Tensor input, bool isLogarithm) {
        using OperationStep? step = OperationMeter.Step(isLogarithm ? "LogSoftmax" : "Softmax", input.storage.Length);
        int size = input.Size(-1), width = Vector<float>.Count;
        if (size > 0 && DeviceWith(input) is Device device) {
            Tensor remote = On(device.Softmax(input.storage, input.storage.Length / size, size, isLogarithm), input.shape)!;
            return OperationTrace.Add(isLogarithm ? "LogSoftmax" : "Softmax", Record(remote, new Edge(input, gradient => SoftmaxGradient(gradient, remote, size, isLogarithm))), input);
        }
        float[] scores = input.data, output = Arrays.Unfilled(scores.Length);
        Kernels.Split(size is 0 ? 0 : scores.Length / size, scores.Length * 8L, (start, end) => {
            for (int row = start; row < end; row++) {
                ReadOnlySpan<float> own = scores.AsSpan(row * size, size);
                Span<float> target = output.AsSpan(row * size, size);
                float largest = float.NegativeInfinity;
                foreach (float score in own) {
                    largest = MathF.Max(largest, score);
                }
                Vector<float> sums = default, most = new(largest);
                float sum = 0;
                int i = 0;
                for (; i <= size - width; i += width) {
                    Vector<float> shifted = new Vector<float>(own[i..]) - most, power = Vector.Exp(shifted);
                    sums += power;
                    (isLogarithm ? shifted : power).CopyTo(target[i..]);
                }
                for (; i < size; i++) {
                    float shifted = own[i] - largest, power = MathF.Exp(shifted);
                    sum += power;
                    target[i] = isLogarithm ? shifted : power;
                }
                sum += Vector.Sum(sums);
                (float factor, float offset) = isLogarithm ? (1f, -MathF.Log(sum)) : (1 / sum, 0f);
                Vector<float> factors = new(factor), offsets = new(offset);
                for (i = 0; i <= size - width; i += width) {
                    (new Vector<float>(target[i..]) * factors + offsets).CopyTo(target[i..]);
                }
                for (; i < size; i++) {
                    target[i] = target[i] * factor + offset;
                }
            }
        });
        Tensor result = new(output, input.shape);
        return OperationTrace.Add(isLogarithm ? "LogSoftmax" : "Softmax", Record(result, new Edge(input, gradient => SoftmaxGradient(gradient, result, size, isLogarithm))), input);
    }

    private static Tensor SoftmaxGradient(Tensor gradient, Tensor result, int size, bool isLogarithm) {
        using OperationStep? step = OperationMeter.Step(isLogarithm ? "LogSoftmax" : "Softmax", gradient.storage.Length);
        if (DeviceWith(gradient, result) is Device device) {
            return On(device.SoftmaxGradient(gradient.storage, result.storage, gradient.storage.Length / size, size, isLogarithm), gradient.shape)!;
        }
        int width = Vector<float>.Count;
        float[] output = result.data, wanted = gradient.data, total = Arrays.Unfilled(wanted.Length);
        Kernels.Split(size is 0 ? 0 : wanted.Length / size, wanted.Length * 8L, (start, end) => {
            for (int row = start; row < end; row++) {
                ReadOnlySpan<float> own = wanted.AsSpan(row * size, size), values = output.AsSpan(row * size, size);
                Span<float> target = total.AsSpan(row * size, size);
                Vector<float> sums = default;
                float sum = 0;
                int i = 0;
                for (; i <= size - width; i += width) {
                    Vector<float> part = new(own[i..]);
                    sums += isLogarithm ? part : part * new Vector<float>(values[i..]);
                }
                for (; i < size; i++) {
                    sum += isLogarithm ? own[i] : own[i] * values[i];
                }
                sum += Vector.Sum(sums);
                Vector<float> all = new(sum);
                for (i = 0; i <= size - width; i += width) {
                    Vector<float> part = new(own[i..]), value = new(values[i..]);
                    (isLogarithm ? part - Vector.Exp(value) * all : value * (part - all)).CopyTo(target[i..]);
                }
                for (; i < size; i++) {
                    target[i] = isLogarithm ? own[i] - MathF.Exp(values[i]) * sum : values[i] * (own[i] - sum);
                }
            }
        });
        return new Tensor(total, gradient.shape);
    }

    /// <summary>Whether several operations can run as one on the processor. A device has its own kernels for the single steps, and a network that is being written down keeps the steps that other programs know.</summary>
    internal static bool CanCombine => Device.Current is null && !OperationTrace.IsOn;

    /// <summary>Cross-entropy: the mean over all rows of -log(softmax(scores)[target]), by weight. Rows with weight 0 are skipped.</summary>
    /// <param name="scores">Raw scores, [rows, classes], with at least one of each.</param>
    /// <param name="targets">Class of each row.</param>
    /// <param name="weights">Weight of each row, or null for the same. No gradient reaches them.</param>
    /// <returns>The loss.</returns>
    internal static Tensor CrossEntropyOfRows(Tensor scores, Tensor targets, Tensor? weights) {
        using OperationStep? step = OperationMeter.Step("CrossEntropy", scores.storage.Length);
        int rows = scores.shape[0], size = scores.shape[1], width = Vector<float>.Count;
        int[] classes = targets.AsIndices(size);
        float[] values = scores.data, losses = new float[rows], offsets = new float[rows];
        float[]? shares = weights?.data;
        Kernels.Split(rows, values.Length * 8L, (start, end) => {
            for (int row = start; row < end; row++) {
                float share = shares?[row] ?? 1;
                if (share is 0) {
                    continue;
                }
                ReadOnlySpan<float> own = values.AsSpan(row * size, size);
                float largest = float.NegativeInfinity, sum = 0;
                foreach (float score in own) {
                    largest = MathF.Max(largest, score);
                }
                Vector<float> sums = default, most = new(largest);
                int i = 0;
                for (; i <= size - width; i += width) {
                    sums += Vector.Exp(new Vector<float>(own[i..]) - most);
                }
                for (; i < size; i++) {
                    sum += MathF.Exp(own[i] - largest);
                }
                offsets[row] = MathF.Log(sum + Vector.Sum(sums));
                losses[row] = (own[classes[row]] - largest - offsets[row]) * share;
                offsets[row] += largest;                                    // score - offset is the logarithm of the probability
            }
        });
        float total = shares is null ? rows : MathF.Max((float) Kernels.Sum(shares), 1e-12f);
        return Record(Scalar(-(float) Kernels.Sum(losses) / total), new Edge(scores, gradient => {
            using OperationStep? step = OperationMeter.Step("CrossEntropy", values.Length);
            float[] changes = Arrays.Zeros(values.Length);
            float slope = gradient.data[0] / total;
            Kernels.Split(rows, values.Length * 8L, (start, end) => {
                for (int row = start; row < end; row++) {
                    float share = (shares?[row] ?? 1) * slope, offset = offsets[row];
                    if (share is 0) {
                        continue;
                    }
                    ReadOnlySpan<float> own = values.AsSpan(row * size, size);
                    Span<float> target = changes.AsSpan(row * size, size);
                    Vector<float> shareOfAll = new(share), offsetOfAll = new(offset);
                    int i = 0;
                    for (; i <= size - width; i += width) {
                        (Vector.Exp(new Vector<float>(own[i..]) - offsetOfAll) * shareOfAll).CopyTo(target[i..]);
                    }
                    for (; i < size; i++) {
                        target[i] = MathF.Exp(own[i] - offset) * share;
                    }
                    target[classes[row]] -= share;
                }
            });
            return new Tensor(changes, scores.shape);
        }));
    }

    /// <summary>Each element times its sigmoid.</summary>
    /// <param name="input">Any tensor.</param>
    /// <returns>A tensor of the same shape.</returns>
    internal static Tensor TimesSigmoid(Tensor input) {
        using OperationStep? step = OperationMeter.Step("Silu", input.storage.Length);
        return Record(new Tensor(Kernels.Unary<SiluOperation>(input.data), input.shape), new Edge(input, gradient => {
            using OperationStep? step = OperationMeter.Step("Silu", input.storage.Length);
            float[] values = input.data, wanted = gradient.data, changes = Arrays.Unfilled(values.Length);
            Kernels.Split(values.Length, values.Length * 4L, (start, end) => {
                int i = start, width = Vector<float>.Count;
                for (; i <= end - width; i += width) {
                    Vector<float> value = new(values, i), share = SigmoidOperation.Apply(value);
                    (new Vector<float>(wanted, i) * share * (Vector<float>.One + value * (Vector<float>.One - share))).CopyTo(changes, i);
                }
                for (; i < end; i++) {
                    float share = SigmoidOperation.Apply(values[i]);
                    changes[i] = wanted[i] * share * (1 + values[i] * (1 - share));
                }
            });
            return new Tensor(changes, input.shape);
        }));
    }

    /// <summary>Turns pairs of features by an angle. The partner of a feature in the first half is in the second half.</summary>
    /// <param name="input">Tensor shaped [..., time, features] with an even number of features.</param>
    /// <param name="cosines">Cosine for each time and pair, [time, features / 2].</param>
    /// <param name="sines">The same for the sine.</param>
    /// <returns>A tensor of the same shape.</returns>
    internal static Tensor TurnPairs(Tensor input, Tensor cosines, Tensor sines) {
        return Record(Turn(input, 1), new Edge(input, gradient => Turn(gradient, -1)));        // the way back turns the other way

        Tensor Turn(Tensor tensor, float direction) {
            using OperationStep? step = OperationMeter.Step("Rope", tensor.storage.Length);
            int size = tensor.shape[^1], time = tensor.shape[^2], half = size / 2, width = Vector<float>.Count;
            float[] values = tensor.data, across = cosines.data, up = sines.data, output = Arrays.Unfilled(values.Length);
            Kernels.Split(values.Length / size, values.Length * 2L, (start, end) => {
                for (int row = start; row < end; row++) {
                    int first = row * size, second = first + half, angle = row % time * half, i = 0;
                    for (; i <= half - width; i += width) {
                        Vector<float> x = new(values, first + i), y = new(values, second + i), cosine = new(across, angle + i), sine = new Vector<float>(up, angle + i) * direction;
                        (x * cosine - y * sine).CopyTo(output, first + i);
                        (y * cosine + x * sine).CopyTo(output, second + i);
                    }
                    for (; i < half; i++) {
                        float x = values[first + i], y = values[second + i], cosine = across[angle + i], sine = up[angle + i] * direction;
                        output[first + i] = x * cosine - y * sine;
                        output[second + i] = y * cosine + x * sine;
                    }
                }
            });
            return new Tensor(output, tensor.shape);
        }
    }

    /// <summary>One step of Adam. Every result is a new tensor, so copies of the weights and of the state that someone kept stay as they are.</summary>
    /// <param name="weights">Current weights.</param>
    /// <param name="gradient">Their gradient.</param>
    /// <param name="first">Running average of gradients, or null for zeros.</param>
    /// <param name="second">Running average of squared gradients, or null for zeros.</param>
    /// <param name="step">Step number, from 1.</param>
    /// <param name="rate">Step size.</param>
    /// <param name="beta1">Decay of the first average.</param>
    /// <param name="beta2">Decay of the second average.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="decay">Pull of the weights toward zero, apart from the gradient.</param>
    /// <returns>New weights and averages.</returns>
    internal static (Tensor Weights, Tensor First, Tensor Second) AdamStep(Tensor weights, Tensor gradient, Tensor? first, Tensor? second, int step, float rate, float beta1, float beta2, float epsilon, float decay) {
        float scale1 = 1 / (1 - MathF.Pow(beta1, step)), scale2 = 1 / (1 - MathF.Pow(beta2, step)), rest1 = 1 - beta1, rest2 = 1 - beta2;
        using OperationStep? measured = OperationMeter.Step("AdamStep", weights.storage.Length);
        if (DeviceWith(weights, gradient) is Device device) {
            (DeviceArray remote, DeviceArray remoteFirst, DeviceArray remoteSecond) = device.AdamStep(weights.storage, gradient.storage, first?.storage, second?.storage, scale1, scale2, rate, beta1, beta2, epsilon, decay);
            return (On(remote, weights.shape)!, On(remoteFirst, weights.shape)!, On(remoteSecond, weights.shape)!);
        }
        float[] own = weights.data, slopes = gradient.data, zeros = [];
        float[] oldFirst = first?.data ?? zeros, oldSecond = second?.data ?? zeros;
        float[] newWeights = new float[own.Length], newFirst = new float[own.Length], newSecond = new float[own.Length];
        Kernels.Split(own.Length, own.Length * 4L, (start, end) => {
            int i = start, width = Vector<float>.Count;
            Vector<float> small = new(epsilon);
            for (; i <= end - width; i += width) {
                Vector<float> value = new(own, i), slope = new(slopes, i);
                Vector<float> average = rest1 * slope, square = rest2 * slope * slope;
                if (oldFirst.Length > 0) {
                    average += beta1 * new Vector<float>(oldFirst, i);
                }
                if (oldSecond.Length > 0) {
                    square += beta2 * new Vector<float>(oldSecond, i);
                }
                average.CopyTo(newFirst, i);
                square.CopyTo(newSecond, i);
                (value - rate * (scale1 * average / (Vector.SquareRoot(scale2 * square) + small) + decay * value)).CopyTo(newWeights, i);
            }
            for (; i < end; i++) {
                float average = newFirst[i] = rest1 * slopes[i] + (oldFirst.Length > 0 ? beta1 * oldFirst[i] : 0);
                float square = newSecond[i] = rest2 * slopes[i] * slopes[i] + (oldSecond.Length > 0 ? beta2 * oldSecond[i] : 0);
                newWeights[i] = own[i] - rate * (scale1 * average / (MathF.Sqrt(scale2 * square) + epsilon) + decay * own[i]);
            }
        });
        return (new Tensor(newWeights, weights.shape), new Tensor(newFirst, weights.shape), new Tensor(newSecond, weights.shape));
    }
}
