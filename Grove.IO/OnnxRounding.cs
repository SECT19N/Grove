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
        OnnxReader.UnsignedByte => (0, 255), OnnxReader.SignedByte => (-128, 127), OnnxReader.UnsignedShort => (0, 65535), OnnxReader.SignedShort => (-32768, 32767), OnnxReader.UnsignedHalf => (0, 15), OnnxReader.SignedHalf => (-8, 7),
        _ => throw new NotSupportedException($"numbers of the type {type} cannot be the result of rounding. 4, 8 and 16 bits can.")
    };

    /// <summary>Divides by a scale and rounds.</summary>
    public static OnnxOperation Quantize(OnnxStep step) {
        CheckType(step);
        return inputs => {
            (OnnxValue value, OnnxValue scale, OnnxValue? zero) = (inputs[0]!, inputs[1]!, inputs.ElementAtOrDefault(2));
            int type = zero is { Bits: 4 } ? zero.Type is OnnxReader.SignedByte ? OnnxReader.SignedHalf : OnnxReader.UnsignedHalf : zero is { Type: not 0 } ? zero.Type : step.Whole("output_dtype", 0) is int wanted and not 0 ? wanted : OnnxReader.UnsignedByte;
            (int low, int high) = RangeOf(type);
            using OperationStep? measured = OperationMeter.Step("QuantizeLinear", OnnxValue.Count(value.Shape));
            float[] values = value.Tensor.ToArray(), scales = scale.Tensor.ToArray();
            int[] zeros = ZerosOf(zero, scales.Length);
            int[]? places = BlockPlaces(step, value.Shape, scale.Shape);
            (int parts, int inner) = places is null ? Parts(step, value.Shape, scales.Length) : (1, 1);
            if (type is not (OnnxReader.UnsignedShort or OnnxReader.SignedShort)) {
                return [new OnnxValue(All<byte>(), value.Shape, type is OnnxReader.SignedByte or OnnxReader.SignedHalf, value.Sources) { Bits = type is OnnxReader.UnsignedHalf or OnnxReader.SignedHalf ? 4 : 8 }];
            }
            return [new OnnxValue(Tensor.WithoutGradient(Tensor.FromArray(All<float>(), value.Shape), "QuantizeLinear", value.Sources), OnnxKind.Whole) { Type = type }];

            T[] All<T>() where T : struct, INumber<T> {
                T[] rounded = new T[values.Length];
                Kernels.Split(values.Length / Math.Max(1, inner), values.Length, (start, end) => {
                    for (int run = start; run < end; run++) {
                        int part = places is null ? run % parts : places[run];
                        Round(values.AsSpan(run * inner, inner), rounded.AsSpan(run * inner, inner), scales[part], zeros[part], low, high);
                    }
                });
                return rounded;
            }
        };
    }

    /// <summary>Turns rounded numbers back into floats.</summary>
    public static OnnxOperation Dequantize(OnnxStep step) {
        CheckType(step);
        OnnxValue? stored = null;
        return inputs => {
            if (stored is not null) {
                return [stored];
            }
            (OnnxValue value, OnnxValue scale, OnnxValue? zero) = (inputs[0]!, inputs[1]!, inputs.ElementAtOrDefault(2));
            using OperationStep? measured = OperationMeter.Step("DequantizeLinear", OnnxValue.Count(value.Shape));
            float[] scales = scale.Tensor.ToArray();
            int[] zeros = ZerosOf(zero, scales.Length);
            int[]? places = BlockPlaces(step, value.Shape, scale.Shape);
            (int parts, int inner) = places is null ? Parts(step, value.Shape, scales.Length) : (1, 1);
            float[] result = new float[OnnxValue.Count(value.Shape)];
            byte[]? codes = value.IsSmall ? value.Codes : null;
            long[]? numbers = codes is null ? value.Numbers : null;
            bool isSigned = value.Type is OnnxReader.SignedByte;
            Kernels.Split(result.Length / Math.Max(1, inner), result.Length, (start, end) => {
                for (int run = start; run < end; run++) {
                    int part = places is null ? run % parts : places[run];
                    (float factor, int shift) = (scales[part], zeros[part]);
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
        (int[] sums, int[] shape) = Product(inputs[0]!, inputs.ElementAtOrDefault(2), inputs[1]!, inputs.ElementAtOrDefault(3));
        return [Sums(sums, shape, "MatMulInteger", inputs[0]!, inputs[1]!)];
    }

    /// <summary>The exact sums of a matrix product.</summary>
    static (int[] Sums, int[] Shape) Product(OnnxValue left, OnnxValue? leftZero, OnnxValue right, OnnxValue? rightZeros) {
        (left, right) = (left.ToSmall(), right.ToSmall());
        using OperationStep? measured = OperationMeter.Step("MatMulInteger", Math.Max(OnnxValue.Count(left.Shape), OnnxValue.Count(right.Shape)));
        if (left.Rank < 2 || right.Rank < 2) {
            throw new NotSupportedException("a product with a single row or column that is not a matrix.");
        }
        (byte[] rows, int zero) = ToRows(left, leftZero);
        long[] zeros = rightZeros?.Numbers ?? [0];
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
        return (product, shape);
    }

    /// <summary>Convolution of 8-bit numbers. Each window becomes a row of a matrix product.</summary>
    public static OnnxOperation Convolve(OnnxStep step) {
        Func<OnnxValue, OnnxValue?, OnnxValue, OnnxValue?, (int[] Sums, int[] Shape)> convolve = Windows(step);
        return inputs => {
            (int[] sums, int[] shape) = convolve(inputs[0]!, inputs.ElementAtOrDefault(2), inputs[1]!, inputs.ElementAtOrDefault(3));
            return [Sums(sums, shape, "ConvInteger", inputs[0]!, inputs[1]!)];
        };
    }

    /// <summary>The exact sums of a convolution, from images, their zero, filters and their zeros.</summary>
    static Func<OnnxValue, OnnxValue?, OnnxValue, OnnxValue?, (int[] Sums, int[] Shape)> Windows(OnnxStep step) {
        int groups = step.Whole("group", 1);
        if ((step.Wholes("kernel_shape") ?? step.Wholes("strides"))?.Length > 2) {
            throw new NotSupportedException("three-dimensional filters");
        }
        return (images, imageZero, filters, filterZeros) => {
            (images, filters) = (images.ToSmall(), filters.ToSmall());
            using OperationStep? measured = OperationMeter.Step("ConvInteger", OnnxValue.Count(images.Shape));
            (byte[] pixels, int zero) = ToRows(images, imageZero);
            long[] zeros = filterZeros?.Numbers ?? [0];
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
                    int[] sums = weights.Multiply(Cut(source), group, zero, zeros.Length is 1 ? zeros : zeros.AsSpan(group * weights.Outputs, weights.Outputs));
                    for (int i = 0; i < sums.Length; i++) {
                        result[target + i % weights.Outputs * positions + i / weights.Outputs] = sums[i];
                    }
                }
            }
            return (result, [batch, filters.Shape[0], .. sizes]);

            byte[] Cut(int source) {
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

    /// <summary>A matrix product with the result rounded to 8 bits again. Its inputs are two times numbers, scale and zero, and then the scale and zero of the result.</summary>
    public static OnnxValue[] MultiplyAndRound(OnnxValue?[] inputs) {
        (int[] sums, int[] shape) = Product(inputs[0]!, inputs[2], inputs[3]!, inputs[5]);
        int outputs = shape[^1];
        return [RoundSums(sums, shape, inputs, place => place % outputs)];
    }

    /// <summary>A convolution with the result rounded to 8 bits again. It can add a number with 32 bits to each channel first.</summary>
    public static OnnxOperation ConvolveAndRound(OnnxStep step) {
        Func<OnnxValue, OnnxValue?, OnnxValue, OnnxValue?, (int[] Sums, int[] Shape)> convolve = Windows(step);
        return inputs => {
            (int[] sums, int[] shape) = convolve(inputs[0]!, inputs[2], inputs[3]!, inputs[5]);
            int positions = Math.Max(1, OnnxValue.Count(shape[2..])), channels = shape[1];
            if (inputs.ElementAtOrDefault(8) is OnnxValue shift) {
                long[] shifts = shift.Numbers;
                for (int i = 0; i < sums.Length; i++) {
                    sums[i] += (int) shifts[i / positions % channels];
                }
            }
            return [RoundSums(sums, shape, inputs, place => place / positions % channels)];
        };
    }

    /// <summary>Brings exact sums to the scale of the result. The weights can have a scale for each output.</summary>
    static OnnxValue RoundSums(int[] sums, int[] shape, OnnxValue?[] inputs, Func<int, int> outputOf) {
        if (inputs[1]!.Tensor.ToArray() is not [float first] || inputs[6]!.Tensor.ToArray() is not [float last]) {
            throw new NotSupportedException("another scale for each row.");
        }
        float[] factors = Array.ConvertAll(inputs[4]!.Tensor.ToArray(), scale => first * scale / last);
        bool isSigned = inputs[7]?.Type is OnnxReader.SignedByte;
        (int low, int high) = isSigned ? (-128, 127) : (0, 255);
        int zero = inputs[7] is OnnxValue own ? (int) own.Numbers[0] : 0;
        byte[] rounded = new byte[sums.Length];
        Kernels.Split(sums.Length, sums.Length, (start, end) => {
            for (int i = start; i < end; i++) {
                rounded[i] = (byte) (int) (Math.Clamp(MathF.Round(sums[i] * factors[factors.Length is 1 ? 0 : outputOf(i)]), low - zero, high - zero) + zero);
            }
        });
        return new OnnxValue(rounded, shape, isSigned, [.. inputs[0]!.Sources, .. inputs[3]!.Sources]);
    }

    /// <summary>A product of 8-bit numbers that gives floats. The scales of the weights can differ for each output.</summary>
    static OnnxValue[] MultiplyToReal(string name, OnnxValue left, OnnxValue leftScale, OnnxValue? leftZero, OnnxValue right, OnnxValue rightScale, OnnxValue? rightZero, OnnxValue? shift) {
        (int[] sums, int[] shape) = Product(left, leftZero, right, rightZero);
        float first = leftScale.Tensor.ToArray() is [float only] ? only : throw new NotSupportedException("another scale for each row.");
        float[] factors = Array.ConvertAll(rightScale.Tensor.ToArray(), scale => first * scale), result = new float[sums.Length];
        for (int i = 0; i < result.Length; i++) {
            result[i] = sums[i] * factors[factors.Length is 1 ? 0 : i % shape[^1]];
        }
        Tensor product = Tensor.WithoutGradient(Tensor.FromArray(result, shape), name, [.. left.Sources, .. right.Sources]);
        return [new OnnxValue(shift is null ? product : product + shift.Tensor)];
    }

    /// <summary>A product of 8-bit numbers that gives floats.</summary>
    public static OnnxValue[] MultiplyToReal(OnnxValue?[] inputs)
        => MultiplyToReal("MatMulIntegerToFloat", inputs[0]!, inputs[2]!, inputs.ElementAtOrDefault(4), inputs[1]!, inputs[3]!, inputs.ElementAtOrDefault(5), inputs.ElementAtOrDefault(6));

    /// <summary>The same for floats on the left, which are rounded over their own range first.</summary>
    public static OnnxValue[] RoundAndMultiply(OnnxValue?[] inputs) {
        OnnxValue[] left = QuantizeByRange([inputs[0]]);
        return MultiplyToReal("DynamicQuantizeMatMul", left[0], left[1], left[2], inputs[1]!, inputs[2]!, inputs.ElementAtOrDefault(3), inputs.ElementAtOrDefault(4));
    }

    static readonly OnnxStep Plain = new("", "", [], [], new Dictionary<string, object>());

    /// <summary>Calculates with floats in between: each input comes as numbers, scale and zero, and the result is rounded to its own scale.</summary>
    /// <param name="inputs">The inputs of the step.</param>
    /// <param name="places">Where the numbers of each input are. Its scale and zero follow.</param>
    /// <param name="scale">Where the scale of the result is. Its zero follows.</param>
    /// <param name="function">The calculation.</param>
    public static OnnxValue[] InReal(OnnxValue?[] inputs, int[] places, int scale, Func<Tensor[], Tensor> function) {
        Tensor[] values = Array.ConvertAll(places, place => Dequantize(Plain)([inputs[place], inputs[place + 1], inputs.ElementAtOrDefault(place + 2)])[0].Tensor);
        OnnxValue[] result = Quantize(Plain)([new OnnxValue(function(values)), inputs[scale], inputs.ElementAtOrDefault(scale + 1)]);
        return result;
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

    /// <summary>With a scale for each block, the place of the scale of each number. Null without blocks.</summary>
    static int[]? BlockPlaces(OnnxStep step, int[] shape, int[] scales) {
        int block = step.Whole("block_size", 0);
        if (block is 0) {
            return null;
        }
        int axis = OnnxOperations.Dim(step.Whole("axis", 1), shape.Length);
        int[] wanted = [.. shape.Select((size, dim) => dim == axis ? (size + block - 1) / block : size)];
        if (!wanted.AsSpan().SequenceEqual(scales)) {
            throw new ArgumentException($"Blocks of {block} in [{string.Join(", ", shape)}] need scales shaped [{string.Join(", ", wanted)}], not [{string.Join(", ", scales)}].");
        }
        int inner = OnnxValue.Count(shape[(axis + 1)..]), size = shape[axis];
        int[] places = new int[OnnxValue.Count(shape)];
        for (int i = 0; i < places.Length; i++) {
            places[i] = (i / (size * inner) * wanted[axis] + i / inner % size / block) * inner + i % inner;
        }
        return places;
    }

    static void CheckType(OnnxStep step) {
        if (step.Whole("output_dtype", OnnxReader.UnsignedByte) is not (0 or 1 or OnnxReader.UnsignedByte or OnnxReader.SignedByte or OnnxReader.UnsignedShort or OnnxReader.SignedShort or OnnxReader.UnsignedHalf or OnnxReader.SignedHalf)) {
            throw new NotSupportedException("a number type for results that is not 4, 8 or 16 bits");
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
