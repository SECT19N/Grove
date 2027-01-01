using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Grove.Core;

/// <summary>8-bit weights in the order in which the processor reads them fastest: 16 outputs side by side, and four inputs of each output together.</summary>
sealed class Int8Matrix {
    /// <summary>Outputs in one block.</summary>
    const int BlockOutputs = 16;

    /// <summary>Inputs added up by one instruction.</summary>
    const int Quad = 4;

    /// <summary>Above this many inputs a sum could leave the range of 32-bit integers.</summary>
    const int MostInputs = int.MaxValue / (255 * 128);

    private readonly int[] shape;
    private readonly bool outputsLast;
    private readonly sbyte[] codes;
    private readonly int[] sums;
    private readonly int quads;

    /// <summary>Arranges the codes.</summary>
    /// <param name="source">Codes in the order of the weight.</param>
    /// <param name="shape">Shape of the weight.</param>
    /// <param name="outputsLast">True if the last dimension stands for the outputs.</param>
    public Int8Matrix(ReadOnlySpan<sbyte> source, int[] shape, bool outputsLast) {
        this.shape = shape;
        this.outputsLast = outputsLast;
        Outputs = outputsLast ? shape[^1] : shape[0];
        Inputs = Outputs is 0 ? 0 : source.Length / Outputs;
        quads = (Inputs + Quad - 1) / Quad;
        codes = new sbyte[(Outputs + BlockOutputs - 1) / BlockOutputs * quads * Quad * BlockOutputs];
        sums = new int[Outputs];
        for (int i = 0; i < source.Length; i++) {
            (int output, int input) = Locate(i);
            codes[Place(output, input)] = source[i];
            sums[output] += source[i];
        }
    }

    /// <summary>True if this processor has the needed instruction. Without it, unpacking to floats is faster.</summary>
    public static bool IsFast => AvxVnni.IsSupported;

    /// <summary>Number of outputs.</summary>
    public int Outputs { get; }

    /// <summary>Weights per output.</summary>
    public int Inputs { get; }

    /// <summary>True if <see cref="Multiply"/> works for this matrix.</summary>
    public bool CanMultiply => IsFast && Inputs <= MostInputs;

    /// <summary>Memory used, in bytes.</summary>
    public long ByteCount => codes.Length + 4L * sums.Length;

    /// <summary>One code by its position in the weight.</summary>
    public sbyte CodeAt(int index) {
        (int output, int input) = Locate(index);
        return codes[Place(output, input)];
    }

    /// <summary>Turns one entry of the first dimension into floats.</summary>
    public void UnpackRow(int row, float[] scales, Span<float> target) {
        int start = row * target.Length;
        for (int i = 0; i < target.Length; i++) {
            (int output, int input) = Locate(start + i);
            target[i] = codes[Place(output, input)] * scales[output];
        }
    }

    /// <summary>The same codes for a graphics chip.</summary>
    /// <param name="scales">One scale per output.</param>
    public PackedCodes ForDevice(float[] scales) {
        float[] padded = new float[(Outputs + BlockOutputs - 1) / BlockOutputs * BlockOutputs];
        scales.CopyTo(padded, 0);
        return new PackedCodes(8, Inputs, Outputs, (byte[]) (object) codes, padded, Math.Max(1, quads) * Quad, []);
    }

    /// <summary>Position in the fast order.</summary>
    private int Place(int output, int input) => (output / BlockOutputs * quads + input / Quad) * Quad * BlockOutputs + output % BlockOutputs * Quad + input % Quad;

    /// <summary>Output and input of a position in the weight. For filters, the channels of a pixel lie together.</summary>
    private (int Output, int Input) Locate(int index) {
        if (outputsLast) {
            return (index % Outputs, index / Outputs);
        }
        int input = index % Inputs;
        if (shape.Length < 3) {
            return (index / Inputs, input);
        }
        int channels = shape[1], kernel = Inputs / channels;
        return (index / Inputs, input % kernel * channels + input / kernel);
    }

    /// <summary>Multiplies rows of floats with the matrix. Each row is rounded to 8 bits over its own range.</summary>
    /// <param name="input">Values shaped [rows, inputs].</param>
    /// <param name="rows">Number of rows.</param>
    /// <param name="scales">Scale of each output.</param>
    /// <returns>Values shaped [rows, outputs].</returns>
    public float[] Multiply(float[] input, int rows, float[] scales) {
        float[] output = new float[checked(rows * Outputs)];
        if (output.Length is 0 || Inputs is 0) {
            return output;
        }
        int width = quads * Quad, fours = (rows + Quad - 1) / Quad, blocks = (Outputs + BlockOutputs - 1) / BlockOutputs;
        long work = (long) rows * Inputs * Outputs / 16;
        // Many rows: each thread takes some of them. Few rows, as when writing text: each thread takes some of the outputs.
        if (fours >= Environment.ProcessorCount) {
            Kernels.Split(fours, work, (start, end) => Run(start, end, 0, blocks));
        } else {
            Kernels.Split(blocks, work, (start, end) => Run(0, fours, start, end));
        }
        return output;

        void Run(int start, int end, int firstBlock, int lastBlock) {
            byte[] rounded = ArrayPool<byte>.Shared.Rent(Quad * width);
            Array.Clear(rounded);
            Span<Range> ranges = stackalloc Range[Quad];
            for (int first = start * Quad; first < Math.Min(end * Quad, rows); first += Quad) {
                int count = Math.Min(Quad, rows - first);
                for (int row = 0; row < count; row++) {
                    ReadOnlySpan<float> own = input.AsSpan((first + row) * Inputs, Inputs);
                    ranges[row] = Range.Of(own);
                    Round(own, rounded.AsSpan(row * width, Inputs), ranges[row]);
                }
                MultiplyRows(ref MemoryMarshal.GetArrayDataReference(rounded), width, count, ranges, scales, output.AsSpan(first * Outputs, count * Outputs), firstBlock, lastBlock);
            }
            ArrayPool<byte>.Shared.Return(rounded);
        }
    }

    /// <summary>Sum of the codes of each output.</summary>
    public ReadOnlySpan<int> Sums => sums;

    /// <summary>Multiplies rows of whole numbers with the codes. Nothing is rounded.</summary>
    /// <param name="input">Values shaped [rows, inputs].</param>
    /// <param name="rows">Number of rows.</param>
    /// <returns>Sums shaped [rows, outputs].</returns>
    public int[] MultiplyWhole(byte[] input, int rows) {
        int[] output = new int[checked(rows * Outputs)];
        int width = quads * Quad, blocks = (Outputs + BlockOutputs - 1) / BlockOutputs;
        Kernels.Split((rows + Quad - 1) / Quad, (long) rows * Inputs * Outputs / 16, (start, end) => {
            byte[] padded = ArrayPool<byte>.Shared.Rent(Quad * width);
            Array.Clear(padded);
            Span<int> totals = stackalloc int[Quad * BlockOutputs];
            for (int first = start * Quad; first < Math.Min(end * Quad, rows); first += Quad) {
                int count = Math.Min(Quad, rows - first);
                for (int row = 0; row < count; row++) {
                    input.AsSpan((first + row) * Inputs, Inputs).CopyTo(padded.AsSpan(row * width));
                }
                for (int block = 0; block < blocks; block++) {
                    AddBlock(ref MemoryMarshal.GetArrayDataReference(padded), width, count, block, totals);
                    int length = Math.Min(BlockOutputs, Outputs - block * BlockOutputs);
                    for (int row = 0; row < count; row++) {
                        totals.Slice(row * BlockOutputs, length).CopyTo(output.AsSpan((first + row) * Outputs + block * BlockOutputs));
                    }
                }
            }
            ArrayPool<byte>.Shared.Return(padded);
        });
        return output;
    }

    /// <summary>Slides the filters over images. Each image is rounded to 8 bits over its own range.</summary>
    /// <param name="images">Values shaped [batch, channels, height, width].</param>
    /// <param name="batch">Number of images.</param>
    /// <param name="window">Sizes of the convolution, with one group.</param>
    /// <param name="scales">Scale of each filter.</param>
    /// <returns>Values shaped [batch, filters, output height, output width].</returns>
    public float[] Convolve(float[] images, int batch, WindowShape window, float[] scales) {
        int positions = window.OutputHeight * window.OutputWidth, planeSize = window.Height * window.Width, channels = window.Channels;
        float[] output = new float[checked(batch * Outputs * positions)];
        if (output.Length is 0 || Inputs is 0) {
            return output;
        }
        // Zeros around the image, so that no window has to check for the edge.
        int paddedHeight = Math.Max(window.Height + window.Top, (window.OutputHeight - 1) * window.Stride.Height + window.Dilation.Height * (window.KernelHeight - 1) + 1);
        int paddedWidth = Math.Max(window.Width + window.Left, (window.OutputWidth - 1) * window.Stride.Width + window.Dilation.Width * (window.KernelWidth - 1) + 1);
        int width = quads * Quad;
        bool isDense = window.Dilation.Width is 1;
        // Many images: one thread per image. Few images: all threads work on each.
        bool together = batch >= Environment.ProcessorCount;
        if (together) {
            Parallel.For(0, batch, ConvolveImage);
        } else {
            for (int image = 0; image < batch; image++) {
                ConvolveImage(image);
            }
        }
        return output;

        void Share(int count, long work, Action<int, int> body) {
            if (together) {
                body(0, count);
            } else {
                Kernels.Split(count, work, body);
            }
        }

        void ConvolveImage(int image) {
            int imageStart = image * channels * planeSize, outputStart = image * Outputs * positions;
            Range range = Range.Of(images.AsSpan(imageStart, channels * planeSize));
            byte[] pixels = ArrayPool<byte>.Shared.Rent(paddedHeight * paddedWidth * channels);
            pixels.AsSpan(0, paddedHeight * paddedWidth * channels).Fill((byte) range.Zero);
            Share(window.Height, channels * planeSize / 4, (start, end) => {
                byte[] line = ArrayPool<byte>.Shared.Rent(window.Width);
                for (int y = start; y < end; y++) {
                    for (int channel = 0; channel < channels; channel++) {
                        Round(images.AsSpan(imageStart + channel * planeSize + y * window.Width, window.Width), line.AsSpan(0, window.Width), range);
                        int target = ((y + window.Top) * paddedWidth + window.Left) * channels + channel;
                        for (int x = 0; x < window.Width; x++, target += channels) {
                            pixels[target] = line[x];
                        }
                    }
                }
                ArrayPool<byte>.Shared.Return(line);
            });
            Share((positions + Quad - 1) / Quad, (long) positions * Inputs * Outputs / 16, (start, end) => {
                byte[] windows = ArrayPool<byte>.Shared.Rent(Quad * width);
                float[] results = ArrayPool<float>.Shared.Rent(Quad * Outputs);
                Array.Clear(windows);
                Span<Range> ranges = [range, range, range, range];
                for (int first = start * Quad; first < Math.Min(end * Quad, positions); first += Quad) {
                    int count = Math.Min(Quad, positions - first);
                    for (int i = 0; i < count; i++) {
                        int top = (first + i) / window.OutputWidth * window.Stride.Height, left = (first + i) % window.OutputWidth * window.Stride.Width, target = i * width;
                        for (int row = 0; row < window.KernelHeight; row++) {
                            int source = ((top + row * window.Dilation.Height) * paddedWidth + left) * channels;
                            if (isDense) {
                                pixels.AsSpan(source, window.KernelWidth * channels).CopyTo(windows.AsSpan(target));
                                target += window.KernelWidth * channels;
                                continue;
                            }
                            for (int column = 0; column < window.KernelWidth; column++, target += channels) {
                                pixels.AsSpan(source + column * window.Dilation.Width * channels, channels).CopyTo(windows.AsSpan(target));
                            }
                        }
                    }
                    MultiplyRows(ref MemoryMarshal.GetArrayDataReference(windows), width, count, ranges, scales, results.AsSpan(0, count * Outputs), 0, (Outputs + BlockOutputs - 1) / BlockOutputs);
                    for (int filter = 0; filter < Outputs; filter++) {
                        int target = outputStart + filter * positions + first;
                        for (int i = 0; i < count; i++) {
                            output[target + i] = results[i * Outputs + filter];
                        }
                    }
                }
                ArrayPool<byte>.Shared.Return(windows);
                ArrayPool<float>.Shared.Return(results);
            });
            ArrayPool<byte>.Shared.Return(pixels);
        }
    }

    /// <summary>How floats are rounded to 0..255. Zero is always exact.</summary>
    internal readonly record struct Range(float Scale, int Zero) {
        /// <summary>Finds the range of some numbers.</summary>
        public static Range Of(ReadOnlySpan<float> values) {
            (float smallest, float largest) = LimitsOf(values);
            // Infinite and undefined inputs make the scale undefined, and with it the result.
            float scale = (largest - smallest) / 255;
            return scale is 0 ? new Range(1, 0) : new Range(scale, float.IsFinite(scale) ? Math.Clamp((int) MathF.Round(-smallest / scale), 0, 255) : 0);
        }
    }

    /// <summary>The smallest and the largest of some numbers and zero.</summary>
    internal static (float Smallest, float Largest) LimitsOf(ReadOnlySpan<float> values) {
        Vector256<float> low = Vector256<float>.Zero, high = Vector256<float>.Zero;
        int i = 0;
        for (; i <= values.Length - 8; i += 8) {
            Vector256<float> own = Vector256.Create(values[i..]);
            low = Vector256.Min(low, own);
            high = Vector256.Max(high, own);
        }
        float smallest = 0, largest = 0;
        for (int lane = 0; lane < 8; lane++) {
            smallest = MathF.Min(smallest, low[lane]);
            largest = MathF.Max(largest, high[lane]);
        }
        for (; i < values.Length; i++) {
            smallest = MathF.Min(smallest, values[i]);
            largest = MathF.Max(largest, values[i]);
        }
        return (smallest, largest);
    }

    /// <summary>Rounds numbers to whole ones within a range.</summary>
    internal static void Round(ReadOnlySpan<float> values, Span<byte> target, Range range) {
        float factor = 1 / range.Scale;
        Vector256<float> factors = Vector256.Create(factor);
        Vector256<int> zero = Vector256.Create(range.Zero);
        int i = 0;
        for (; i <= values.Length - 32; i += 32) {
            Vector256<int> a = Codes(values[i..]), b = Codes(values[(i + 8)..]), c = Codes(values[(i + 16)..]), d = Codes(values[(i + 24)..]);
            Vector256.NarrowWithSaturation(Vector256.NarrowWithSaturation(a, b).AsUInt16(), Vector256.NarrowWithSaturation(c, d).AsUInt16()).CopyTo(target[i..]);
        }
        for (; i < values.Length; i++) {
            target[i] = (byte) Math.Clamp((int) MathF.Round(values[i] * factor) + range.Zero, 0, 255);
        }

        Vector256<int> Codes(ReadOnlySpan<float> source) => Vector256.Max(Avx.ConvertToVector256Int32(Vector256.Create(source) * factors) + zero, Vector256<int>.Zero);
    }

    /// <summary>Multiplies up to four rounded rows with some blocks of outputs.</summary>
    private void MultiplyRows(ref byte rows, int width, int count, ReadOnlySpan<Range> ranges, ReadOnlySpan<float> scales, Span<float> output, int firstBlock, int lastBlock) {
        Span<int> totals = stackalloc int[Quad * BlockOutputs];
        for (int block = firstBlock; block < lastBlock; block++) {
            int first = block * BlockOutputs;
            AddBlock(ref rows, width, count, block, totals);
            int length = Math.Min(BlockOutputs, Outputs - first);
            for (int row = 0; row < count; row++) {
                (float scale, int zero) = ranges[row];
                Span<float> target = output.Slice(row * Outputs + first, length);
                ReadOnlySpan<int> own = totals.Slice(row * BlockOutputs, length);
                int i = 0;
                for (; i <= length - 8; i += 8) {
                    // The rounded inputs are too large by "zero", so the sums are too large by zero times the sum of the weights.
                    Vector256<int> exact = Vector256.Create(own[i..]) - zero * Vector256.Create(sums.AsSpan(first + i));
                    (Vector256.ConvertToSingle(exact) * (scale * Vector256.Create(scales[(first + i)..]))).CopyTo(target[i..]);
                }
                for (; i < length; i++) {
                    target[i] = (own[i] - zero * sums[first + i]) * (scale * scales[first + i]);
                }
            }
        }
    }

    /// <summary>Adds up the products of up to four rows with one block of outputs.</summary>
    private void AddBlock(ref byte rows, int width, int count, int block, Span<int> totals) {
        ref sbyte weights = ref codes[block * quads * Quad * BlockOutputs];
        if (count is Quad) {
            AddFourRows(ref rows, width, ref weights, quads, totals);
            return;
        }
        for (int row = 0; row < count; row++) {
            AddRow(ref Unsafe.Add(ref rows, row * width), ref weights, quads, totals[(row * BlockOutputs)..]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<byte> Repeat(ref byte rows, int offset) => Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref rows, offset))).AsByte();

    static void AddFourRows(ref byte rows, int width, ref sbyte weights, int quads, Span<int> totals) {
        Vector256<int> a0 = default, a1 = default, b0 = default, b1 = default, c0 = default, c1 = default, d0 = default, d1 = default;
        for (int quad = 0; quad < quads; quad++) {
            Vector256<sbyte> w0 = Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64)), w1 = Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64 + 32));
            Vector256<byte> a = Repeat(ref rows, quad * Quad), b = Repeat(ref rows, width + quad * Quad), c = Repeat(ref rows, 2 * width + quad * Quad), d = Repeat(ref rows, 3 * width + quad * Quad);
            a0 = AvxVnni.MultiplyWideningAndAdd(a0, a, w0);
            a1 = AvxVnni.MultiplyWideningAndAdd(a1, a, w1);
            b0 = AvxVnni.MultiplyWideningAndAdd(b0, b, w0);
            b1 = AvxVnni.MultiplyWideningAndAdd(b1, b, w1);
            c0 = AvxVnni.MultiplyWideningAndAdd(c0, c, w0);
            c1 = AvxVnni.MultiplyWideningAndAdd(c1, c, w1);
            d0 = AvxVnni.MultiplyWideningAndAdd(d0, d, w0);
            d1 = AvxVnni.MultiplyWideningAndAdd(d1, d, w1);
        }
        a0.CopyTo(totals);
        a1.CopyTo(totals[8..]);
        b0.CopyTo(totals[16..]);
        b1.CopyTo(totals[24..]);
        c0.CopyTo(totals[32..]);
        c1.CopyTo(totals[40..]);
        d0.CopyTo(totals[48..]);
        d1.CopyTo(totals[56..]);
    }

    static void AddRow(ref byte row, ref sbyte weights, int quads, Span<int> totals) {
        // Three sums take turns, so that the processor need not wait for the last result.
        Vector256<int> low = default, high = default, low1 = default, high1 = default, low2 = default, high2 = default;
        int quad = 0;
        for (; quad + 2 < quads; quad += 3) {
            Vector256<byte> own = Repeat(ref row, quad * Quad), own1 = Repeat(ref row, (quad + 1) * Quad), own2 = Repeat(ref row, (quad + 2) * Quad);
            low = AvxVnni.MultiplyWideningAndAdd(low, own, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64)));
            high = AvxVnni.MultiplyWideningAndAdd(high, own, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64 + 32)));
            low1 = AvxVnni.MultiplyWideningAndAdd(low1, own1, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64 + 64)));
            high1 = AvxVnni.MultiplyWideningAndAdd(high1, own1, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64 + 96)));
            low2 = AvxVnni.MultiplyWideningAndAdd(low2, own2, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64 + 128)));
            high2 = AvxVnni.MultiplyWideningAndAdd(high2, own2, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64 + 160)));
        }
        low += low1 + low2;
        high += high1 + high2;
        for (; quad < quads; quad++) {
            Vector256<byte> own = Repeat(ref row, quad * Quad);
            low = AvxVnni.MultiplyWideningAndAdd(low, own, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64)));
            high = AvxVnni.MultiplyWideningAndAdd(high, own, Vector256.LoadUnsafe(ref weights, (nuint) (quad * 64 + 32)));
        }
        low.CopyTo(totals);
        high.CopyTo(totals[8..]);
    }
}
