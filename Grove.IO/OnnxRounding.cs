using System.Numerics;
using System.Runtime.InteropServices;
using Grove.Core;

namespace Grove.IO;

/// <summary>Weights with 8 bits, arranged for multiplying rows of 8-bit numbers with them. The sums are exact.</summary>
sealed class OnnxWeights {
    private readonly int[] shape;
    private readonly bool isSigned, outputsLast;
    private readonly Int8Matrix[]? fast;
    /// <summary>For processors without the instructions for <see cref="Int8Matrix"/>: each part as [inputs, outputs].</summary>
    private readonly sbyte[][]? plain;

    /// <summary>Arranges weights.</summary>
    /// <param name="codes">The numbers, signed ones with their usual bits.</param>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="isSigned">Whether they have a sign. Without one they are moved by 128, see <see cref="Moved"/>.</param>
    /// <param name="groups">Number of equal parts along the first dimension.</param>
    /// <param name="outputsLast">True if the last dimension stands for the outputs, false for the first.</param>
    /// <param name="isFast">Whether to use the fast instructions, or null to decide by the processor.</param>
    public OnnxWeights(byte[] codes, int[] shape, bool isSigned, int groups, bool outputsLast, bool? isFast = null) {
        (this.shape, this.isSigned, this.outputsLast, Groups) = (shape, isSigned, outputsLast, groups);
        int size = codes.Length / groups;
        Outputs = outputsLast ? shape[^1] : shape[0] / groups;
        Inputs = Outputs is 0 ? 0 : size / Outputs;
        sbyte[] moved = Moved is 0 ? MemoryMarshal.Cast<byte, sbyte>(codes).ToArray() : Array.ConvertAll(codes, code => (sbyte) (code - Moved));
        int[] flat = outputsLast ? [Inputs, Outputs] : [Outputs, Inputs];
        Int8Matrix[] matrices = isFast ?? Int8Matrix.IsFast ? [.. Enumerable.Range(0, groups).Select(group => new Int8Matrix(moved.AsSpan(group * size, size), flat, outputsLast))] : [];
        if (matrices.Length > 0 && matrices[0].CanMultiply) {
            fast = matrices;
        } else {
            plain = [.. Enumerable.Range(0, groups).Select(group => outputsLast ? moved[(group * size)..((group + 1) * size)] : Turn(moved.AsSpan(group * size, size)))];
        }
    }

    /// <summary>Number of parts.</summary>
    public int Groups { get; }

    /// <summary>Weights per output.</summary>
    public int Inputs { get; }

    /// <summary>Outputs of each part.</summary>
    public int Outputs { get; }

    /// <summary>How much smaller the arranged weights are than the real ones.</summary>
    public int Moved => isSigned ? 0 : 128;

    /// <summary>Whether they are arranged this way.</summary>
    public bool Fits(int groups, bool isLast) => Groups == groups && outputsLast == isLast;

    /// <summary>Brings the numbers back to their first order.</summary>
    public byte[] Unpack() {
        byte[] codes = new byte[OnnxValue.Count(shape)];
        int size = codes.Length / Groups;
        for (int i = 0; i < codes.Length; i++) {
            int group = i / size, place = i % size;
            sbyte code = fast is not null ? fast[group].CodeAt(place) : plain![group][outputsLast ? place : place % Inputs * Outputs + place / Inputs];
            codes[i] = (byte) (code + Moved);
        }
        return codes;
    }

    /// <summary>Multiplies rows with one part.</summary>
    /// <param name="rows">Numbers from 0 to 255, shaped [rows, inputs].</param>
    /// <param name="group">The part.</param>
    /// <param name="zero">The number that stands for zero in the rows.</param>
    /// <param name="zeros">The numbers that stand for zero in the real weights, one for all or one per output.</param>
    /// <returns>Exact sums, shaped [rows, outputs].</returns>
    public int[] Multiply(byte[] rows, int group, int zero, ReadOnlySpan<long> zeros) {
        int count = Inputs is 0 ? 0 : rows.Length / Inputs;
        int[] result = fast is not null ? fast[group].MultiplyWhole(rows, count) : MultiplySlowly(rows, count, plain![group]);
        int[] sums = fast is not null ? fast[group].Sums.ToArray() : SumsOf(plain![group]);
        int[] shifts = new int[Outputs];
        for (int output = 0; output < Outputs; output++) {
            shifts[output] = (int) zeros[zeros.Length is 1 ? 0 : output] - Moved;
        }
        // (row - zero) * (weight - shift) = row * weight - zero * weight - shift * (row - zero)
        bool isShifted = shifts.AsSpan().ContainsAnyExcept(0);
        for (int row = 0; row < count && (isShifted || zero is not 0); row++) {
            int all = -Inputs * zero;
            if (isShifted) {
                foreach (byte value in rows.AsSpan(row * Inputs, Inputs)) {
                    all += value;
                }
            }
            Span<int> own = result.AsSpan(row * Outputs, Outputs);
            int output = 0;
            for (; output <= Outputs - Vector<int>.Count; output += Vector<int>.Count) {
                (new Vector<int>(own[output..]) - new Vector<int>(sums, output) * zero - new Vector<int>(shifts, output) * all).CopyTo(own[output..]);
            }
            for (; output < Outputs; output++) {
                own[output] -= zero * sums[output] + shifts[output] * all;
            }
        }
        return result;
    }

    private sbyte[] Turn(ReadOnlySpan<sbyte> source) {
        sbyte[] turned = new sbyte[source.Length];
        for (int i = 0; i < source.Length; i++) {
            turned[i % Inputs * Outputs + i / Inputs] = source[i];
        }
        return turned;
    }

    private int[] SumsOf(sbyte[] weights) {
        int[] sums = new int[Outputs];
        for (int i = 0; i < weights.Length; i++) {
            sums[i % Outputs] += weights[i];
        }
        return sums;
    }

    private int[] MultiplySlowly(byte[] rows, int count, sbyte[] weights) {
        int[] result = new int[checked(count * Outputs)];
        Kernels.Split(count, (long) count * Inputs * Outputs / 4, (start, end) => {
            for (int row = start; row < end; row++) {
                Span<int> own = result.AsSpan(row * Outputs, Outputs);
                for (int input = 0; input < Inputs; input++) {
                    short value = rows[row * Inputs + input];
                    ReadOnlySpan<sbyte> line = weights.AsSpan(input * Outputs, Outputs);
                    int output = 0;
                    for (; value is not 0 && output <= Outputs - Vector<sbyte>.Count; output += Vector<sbyte>.Count) {
                        Vector.Widen(new Vector<sbyte>(line[output..]), out Vector<short> low, out Vector<short> high);
                        Add(own[output..], low * value);                                          // at most 255 * 128, so it fits
                        Add(own[(output + Vector<short>.Count)..], high * value);
                    }
                    for (; output < Outputs; output++) {
                        own[output] += value * line[output];
                    }
                }
            }
        });
        return result;

        static void Add(Span<int> target, Vector<short> products) {
            Vector.Widen(products, out Vector<int> low, out Vector<int> high);
            (new Vector<int>(target) + low).CopyTo(target);
            (new Vector<int>(target[Vector<int>.Count..]) + high).CopyTo(target[Vector<int>.Count..]);
        }
    }
}

/// <summary>The operations of ONNX for numbers that are rounded to 8 or 16 bits. Halves are rounded to the even number, and results outside the range are cut off.</summary>
static class OnnxRounding {
    /// <summary>Smallest and largest number of a type.</summary>
    static (int Low, int High) RangeOf(int type) => type switch {
        OnnxReader.UnsignedByte => (0, 255), OnnxReader.SignedByte => (-128, 127), OnnxReader.UnsignedShort => (0, 65535), OnnxReader.SignedShort => (-32768, 32767),
        _ => throw new NotSupportedException($"numbers of the type {type} cannot be the result of rounding. 8 and 16 bits can.")
    };

    /// <summary>Divides by a scale and rounds.</summary>
    public static OnnxOperation Quantize(OnnxStep step) {
        CheckBlocks(step);
        return inputs => {
            (OnnxValue value, OnnxValue scale, OnnxValue? zero) = (inputs[0]!, inputs[1]!, inputs.ElementAtOrDefault(2));
            int type = zero is { Type: not 0 } ? zero.Type : step.Whole("output_dtype", 0) is int wanted and not 0 ? wanted : OnnxReader.UnsignedByte;
            (int low, int high) = RangeOf(type);
            using OperationStep? measured = OperationMeter.Step("QuantizeLinear", OnnxValue.Count(value.Shape));
            float[] values = value.Tensor.ToArray(), scales = scale.Tensor.ToArray();
            int[] zeros = ZerosOf(zero, scales.Length);
            (int parts, int inner) = Parts(step, value.Shape, scales.Length);
            if (type is OnnxReader.UnsignedByte or OnnxReader.SignedByte) {
                return [new OnnxValue(All<byte>(), value.Shape, type is OnnxReader.SignedByte, value.Sources)];
            }
            return [new OnnxValue(Tensor.WithoutGradient(Tensor.FromArray(All<float>(), value.Shape), "QuantizeLinear", value.Sources), OnnxKind.Whole) { Type = type }];

            T[] All<T>() where T : struct, INumber<T> {
                T[] rounded = new T[values.Length];
                Kernels.Split(values.Length / Math.Max(1, inner), values.Length, (start, end) => {
                    for (int run = start; run < end; run++) {
                        Round(values.AsSpan(run * inner, inner), rounded.AsSpan(run * inner, inner), scales[run % parts], zeros[run % parts], low, high);
                    }
                });
                return rounded;
            }
        };
    }

    /// <summary>Turns rounded numbers back into floats.</summary>
    public static OnnxOperation Dequantize(OnnxStep step) {
        CheckBlocks(step);
        OnnxValue? stored = null;
        return inputs => {
            if (stored is not null) {
                return [stored];
            }
            (OnnxValue value, OnnxValue scale, OnnxValue? zero) = (inputs[0]!, inputs[1]!, inputs.ElementAtOrDefault(2));
            using OperationStep? measured = OperationMeter.Step("DequantizeLinear", OnnxValue.Count(value.Shape));
            float[] scales = scale.Tensor.ToArray();
            int[] zeros = ZerosOf(zero, scales.Length);
            (int parts, int inner) = Parts(step, value.Shape, scales.Length);
            float[] result = new float[OnnxValue.Count(value.Shape)];
            byte[]? codes = value.IsSmall ? value.Codes : null;
            long[]? numbers = codes is null ? value.Numbers : null;
            bool isSigned = value.Type is OnnxReader.SignedByte;
            Kernels.Split(result.Length / Math.Max(1, inner), result.Length, (start, end) => {
                for (int run = start; run < end; run++) {
                    (float factor, int shift) = (scales[run % parts], zeros[run % parts]);
                    for (int i = run * inner; i < (run + 1) * inner; i++) {
                        result[i] = (codes is null ? numbers![i] - shift : (isSigned ? (sbyte) codes[i] : codes[i]) - shift) * factor;
                    }
                }
            });
            OnnxValue floats = new(Tensor.WithoutGradient(Tensor.FromArray(result, value.Shape), "DequantizeLinear", value.Sources));
            if (inputs.All(input => input is null or { IsFixed: true })) {
                stored = floats;                                    // weights of the file are the same each time
            }
            return [floats];
        };
    }

    /// <summary>Rounds to 0..255 over the range of the input, in which zero is always exact.</summary>
    public static OnnxValue[] QuantizeByRange(OnnxValue?[] inputs) {
        OnnxValue value = inputs[0]!;
        using OperationStep? measured = OperationMeter.Step("DynamicQuantizeLinear", OnnxValue.Count(value.Shape));
        float[] values = value.Tensor.ToArray();
        (float low, float high) = Int8Matrix.LimitsOf(values);
        float scale = (high - low) / 255;
        scale = scale is 0 ? 1 : scale;
        int zero = (int) Math.Clamp(MathF.Round(-low / scale), 0, 255);
        byte[] rounded = new byte[values.Length];
        Kernels.Split(values.Length, values.Length, (start, end) => Round(values.AsSpan(start, end - start), rounded.AsSpan(start, end - start), scale, zero, 0, 255));
        Tensor[] sources = value.Sources;
        return [new OnnxValue(rounded, value.Shape, false, sources), new OnnxValue(Tensor.WithoutGradient(Tensor.FromArray([scale]).Reshape([]), "DynamicQuantizeLinear", sources)),
            new OnnxValue([(byte) zero], [], false, sources)];
    }

    /// <summary>Matrix product of 8-bit numbers. The sums are exact.</summary>
    public static OnnxValue[] Multiply(OnnxValue?[] inputs) {
        (OnnxValue left, OnnxValue right) = (inputs[0]!.ToSmall(), inputs[1]!.ToSmall());
        using OperationStep? measured = OperationMeter.Step("MatMulInteger", Math.Max(OnnxValue.Count(left.Shape), OnnxValue.Count(right.Shape)));
        if (left.Rank < 2 || right.Rank < 2) {
            throw new NotSupportedException("a product with a single row or column that is not a matrix.");
        }
        (byte[] rows, int zero) = ToRows(left, inputs.ElementAtOrDefault(2));
        long[] zeros = inputs.ElementAtOrDefault(3)?.Numbers ?? [0];
        int columns = left.Shape[^1], outputs = right.Shape[^1];
        if (columns != right.Shape[^2] || zeros.Length != 1 && zeros.Length != outputs) {
            throw new ArgumentException($"[{string.Join(", ", left.Shape)}] and [{string.Join(", ", right.Shape)}] do not fit together.");
        }
        int[] product;
        int[] shape;
        if (right.Rank is 2) {
            product = right.AsWeights(1, outputsLast: true).Multiply(rows, 0, zero, zeros);
            shape = [.. left.Shape[..^1], outputs];
        } else {
            // Both have a batch, as in attention. Each pair of matrices is multiplied on its own.
            int[] batch = OnnxValue.Common(left.Shape[..^2], right.Shape[..^2]);
            shape = [.. batch, left.Shape[^2], outputs];
            product = new int[OnnxValue.Count(shape)];
            int leftSize = left.Shape[^2] * columns, rightSize = columns * outputs, size = left.Shape[^2] * outputs;
            int[] leftPlaces = OnnxValue.Places(left.Shape[..^2], batch), rightPlaces = OnnxValue.Places(right.Shape[..^2], batch);
            byte[] codes = right.Codes;
            Kernels.Split(leftPlaces.Length, (long) product.Length * columns / 16, (start, end) => {
                for (int i = start; i < end; i++) {
                    OnnxWeights weights = new(codes[(rightPlaces[i] * rightSize)..((rightPlaces[i] + 1) * rightSize)], [columns, outputs], right.Type is OnnxReader.SignedByte, 1, outputsLast: true);
                    weights.Multiply(rows[(leftPlaces[i] * leftSize)..((leftPlaces[i] + 1) * leftSize)], 0, zero, zeros).CopyTo(product, i * size);
                }
            });
        }
        return [Sums(product, shape, "MatMulInteger", left, right)];
    }

    /// <summary>Convolution of 8-bit numbers. Each window becomes a row of a matrix product.</summary>
    public static OnnxOperation Convolve(OnnxStep step) {
        int groups = step.Whole("group", 1);
        if ((step.Wholes("kernel_shape") ?? step.Wholes("strides"))?.Length > 2) {
            throw new NotSupportedException("three-dimensional filters");
        }
        return inputs => {
            (OnnxValue images, OnnxValue filters) = (inputs[0]!.ToSmall(), inputs[1]!.ToSmall());
            using OperationStep? measured = OperationMeter.Step("ConvInteger", OnnxValue.Count(images.Shape));
            (byte[] pixels, int zero) = ToRows(images, inputs.ElementAtOrDefault(2));
            long[] zeros = inputs.ElementAtOrDefault(3)?.Numbers ?? [0];
            if (images.Rank > 4) {
                throw new NotSupportedException("three-dimensional filters with 8 bits.");
            }
            int[] stride = OnnxOperations.PerSide(step, "strides", images.Rank - 2), dilation = OnnxOperations.PerSide(step, "dilations", images.Rank - 2);
            (int Before, int After)[] sides = OnnxOperations.Sides(step, images.Shape[2..], filters.Shape[2..], stride, dilation);
            // Networks for sounds and texts have only a width.
            bool isLine = images.Rank is 3;
            (int height, int width, int kernelHeight, int kernelWidth) = isLine ? (1, images.Shape[2], 1, filters.Shape[2]) : (images.Shape[2], images.Shape[3], filters.Shape[2], filters.Shape[3]);
            (int top, int left) = isLine ? (0, sides[0].Before) : (sides[0].Before, sides[1].Before);
            int[] sizes = [.. sides.Select((side, i) => (images.Shape[i + 2] + side.Before + side.After - dilation[i] * (filters.Shape[i + 2] - 1) - 1) / stride[i] + 1)];
            int across = sizes[^1], positions = OnnxValue.Count(sizes), batch = images.Shape[0], channels = images.Shape[1] / groups;
            if (channels != filters.Shape[1] || images.Shape[1] % groups is not 0) {
                throw new ArgumentException($"The filters need {filters.Shape[1] * groups} channels, and there are {images.Shape[1]}.");
            }
            OnnxWeights weights = filters.AsWeights(groups, outputsLast: false);
            int[] result = new int[checked(batch * filters.Shape[0] * positions)];
            for (int image = 0; image < batch; image++) {
                for (int group = 0; group < groups; group++) {
                    int source = (image * groups + group) * channels * height * width, target = (image * groups + group) * weights.Outputs * positions;
                    int[] sums = weights.Multiply(Windows(source), group, zero, zeros.Length is 1 ? zeros : zeros.AsSpan(group * weights.Outputs, weights.Outputs));
                    for (int i = 0; i < sums.Length; i++) {
                        result[target + i % weights.Outputs * positions + i / weights.Outputs] = sums[i];
                    }
                }
            }
            return [Sums(result, [batch, filters.Shape[0], .. sizes], "ConvInteger", images, filters)];

            byte[] Windows(int source) {
                byte[] windows = new byte[checked(positions * weights.Inputs)];
                Kernels.Split(positions, windows.Length, (start, end) => {
                    for (int position = start; position < end; position++) {
                        int place = position * weights.Inputs, firstRow = position / across * stride[0] - top, firstColumn = position % across * stride[^1] - left;
                        for (int channel = 0; channel < channels; channel++) {
                            for (int i = 0; i < kernelHeight; i++) {
                                int row = firstRow + i * dilation[0];
                                for (int j = 0; j < kernelWidth; j++, place++) {
                                    int column = firstColumn + j * dilation[^1];
                                    windows[place] = row < 0 || row >= height || column < 0 || column >= width ? (byte) zero : pixels[source + (channel * height + row) * width + column];
                                }
                            }
                        }
                    }
                });
                return windows;
            }
        };
    }

    /// <summary>Numbers from 0 to 255, and which of them stands for zero.</summary>
    static (byte[] Rows, int Zero) ToRows(OnnxValue value, OnnxValue? zero) {
        long own = zero is null ? 0 : zero.Numbers is [long only] ? only : throw new NotSupportedException("another zero for each row.");
        return value.Type is OnnxReader.SignedByte ? (Array.ConvertAll(value.Codes, code => (byte) (code + 128)), (int) own + 128) : (value.Codes, (int) own);
    }

    static OnnxValue Sums(int[] sums, int[] shape, string name, OnnxValue first, OnnxValue second) {
        float[] floats = new float[sums.Length];
        int i = 0;
        for (; i <= sums.Length - Vector<int>.Count; i += Vector<int>.Count) {
            Vector.ConvertToSingle(new Vector<int>(sums, i)).CopyTo(floats, i);
        }
        for (; i < sums.Length; i++) {
            floats[i] = sums[i];
        }
        return new OnnxValue(Tensor.WithoutGradient(Tensor.FromArray(floats, shape), name, [.. first.Sources, .. second.Sources]), OnnxKind.Whole) { Type = OnnxReader.SignedInteger };
    }

    static void CheckBlocks(OnnxStep step) {
        if (step.Whole("block_size", 0) is not 0) {
            throw new NotSupportedException("one scale for each block (block_size)");
        }
        if (step.Whole("output_dtype", OnnxReader.UnsignedByte) is not (0 or 1 or OnnxReader.UnsignedByte or OnnxReader.SignedByte or OnnxReader.UnsignedShort or OnnxReader.SignedShort)) {
            throw new NotSupportedException("a number type for results that is not 8 or 16 bits");
        }
    }

    static int[] ZerosOf(OnnxValue? zero, int count) => zero is null ? new int[count] : zero.Numbers.Length == count ? Array.ConvertAll(zero.Numbers, number => (int) number) : throw new ArgumentException("There are not as many zeros as scales.");

    /// <summary>With several scales, each belongs to one entry of a dimension.</summary>
    static (int Parts, int Inner) Parts(OnnxStep step, int[] shape, int scales) {
        if (scales is 1) {
            return (1, OnnxValue.Count(shape));
        }
        int axis = step.Whole("axis", 1);
        axis = axis < 0 ? axis + shape.Length : axis;
        return axis < shape.Length && shape[axis] == scales ? (scales, OnnxValue.Count(shape[(axis + 1)..])) : throw new ArgumentException($"{scales} scales do not fit [{string.Join(", ", shape)}].");
    }

    /// <summary>Rounds numbers. Signed results in bytes have their usual bits.</summary>
    static void Round<T>(ReadOnlySpan<float> values, Span<T> target, float scale, int zero, int low, int high) where T : struct, INumber<T> {
        Vector<float> scales = new(scale), least = new(low - zero), most = new(high - zero);
        Vector<int> zeros = new(zero);
        int width = Vector<float>.Count, i = 0;
        if (typeof(T) == typeof(byte)) {
            Span<byte> bytes = MemoryMarshal.Cast<T, byte>(target);
            for (; i <= values.Length - 4 * width; i += 4 * width) {
                Vector<short> first = Vector.Narrow(Whole(values[i..]), Whole(values[(i + width)..])), second = Vector.Narrow(Whole(values[(i + 2 * width)..]), Whole(values[(i + 3 * width)..]));
                Vector.AsVectorByte(Vector.Narrow(first, second)).CopyTo(bytes[i..]);
            }
        }
        for (; i < values.Length; i++) {
            target[i] = T.CreateTruncating((int) Math.Clamp(MathF.Round(values[i] / scale), low - zero, high - zero) + zero);
        }

        Vector<int> Whole(ReadOnlySpan<float> part) => Vector.ConvertToInt32(Vector.Min(Vector.Max(Vector.Round(new Vector<float>(part) / scales), least), most)) + zeros;
    }
}
