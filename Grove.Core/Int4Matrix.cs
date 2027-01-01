using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Grove.Core;

/// <summary>4-bit weights in the order in which the processor reads them fastest: 16 outputs side by side, and four inputs of each output together. They are multiplied as whole numbers.</summary>
sealed class Int4Matrix {
    /// <summary>Outputs in one group.</summary>
    const int GroupOutputs = 16;

    /// <summary>Inputs added up by one instruction.</summary>
    const int Quad = 4;

    /// <summary>Bytes for four inputs of a group.</summary>
    const int StepBytes = GroupOutputs * Quad / 2;

    /// <summary>Above this many inputs a sum could leave the range of 32-bit integers.</summary>
    const int MostInputs = int.MaxValue / (255 * 127);

    private readonly bool outputsLast;
    private readonly byte[] codes;
    private readonly float[] scales;
    private readonly float[] corrections;
    private readonly sbyte[] table;
    private readonly float unit;
    private readonly int block, quads;

    /// <summary>Arranges the codes.</summary>
    /// <param name="source">Codes row by row, two in each byte, the first in the lower half. Each row starts with a new byte.</param>
    /// <param name="sourceScales">One scale per block of a row.</param>
    /// <param name="block">Values with a common scale. A multiple of 16.</param>
    /// <param name="values">The number each of the 16 codes stands for.</param>
    /// <param name="rows">Rows of the weight.</param>
    /// <param name="columns">Columns of the weight.</param>
    /// <param name="outputsLast">True if the columns stand for the outputs.</param>
    public Int4Matrix(ReadOnlySpan<byte> source, ReadOnlySpan<float> sourceScales, int block, float[] values, int rows, int columns, bool outputsLast) {
        this.outputsLast = outputsLast;
        this.block = block;
        (Outputs, Inputs) = outputsLast ? (columns, rows) : (rows, columns);
        quads = (Inputs + Quad - 1) / Quad;
        // Whole codes stay exact. Those of NF4 are rounded to 127 steps, which is far less than what was lost with 4 bits.
        unit = Array.TrueForAll(values, float.IsInteger) ? 1 : 1f / 127;
        table = new sbyte[32];
        for (int i = 0; i < table.Length; i++) {
            table[i] = (sbyte) MathF.Round(values[i % 16] / unit);
        }
        codes = new byte[(Outputs + GroupOutputs - 1) / GroupOutputs * quads * StepBytes];
        corrections = new float[Outputs];
        int blocks = (columns + block - 1) / block, rowBytes = (columns + 1) / 2;
        scales = new float[outputsLast ? sourceScales.Length : (rows + GroupOutputs - 1) / GroupOutputs * GroupOutputs * blocks];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                int code = source[row * rowBytes + column / 2] >> 4 * (column % 2) & 15, output = outputsLast ? column : row;
                (int place, int shift) = Place(output, outputsLast ? row : column);
                codes[place] |= (byte) (code << shift);
                corrections[output] += outputsLast ? table[code] : table[code] * sourceScales[row * blocks + column / block];
            }
            for (int i = 0; i < blocks; i++) {
                scales[ScalePlace(row, i)] = sourceScales[row * blocks + i];
            }
        }
        ScaleCount = sourceScales.Length;
    }

    /// <summary>Number of outputs.</summary>
    public int Outputs { get; }

    /// <summary>Weights per output.</summary>
    public int Inputs { get; }

    /// <summary>Number of scales, one per block.</summary>
    public int ScaleCount { get; }

    /// <summary>Memory used, in bytes.</summary>
    public long ByteCount => codes.Length + 4L * (scales.Length + corrections.Length);

    /// <summary>True if this processor has the needed instruction, and the matrix is not too large for it.</summary>
    /// <param name="inputs">Weights per output.</param>
    public static bool CanMultiply(int inputs) => Int8Matrix.IsFast && inputs <= MostInputs;

    /// <summary>The same codes for a graphics chip. Only if the rows stand for the outputs.</summary>
    /// <param name="values">The number each of the 16 codes stands for.</param>
    public PackedCodes ForDevice(float[] values) => new(4, Inputs, Outputs, codes, scales, block, values);

    /// <summary>One code by its position in the weight.</summary>
    public int CodeAt(int row, int column) {
        (int place, int shift) = outputsLast ? Place(column, row) : Place(row, column);
        return codes[place] >> shift & 15;
    }

    /// <summary>Scale of one block of a row.</summary>
    public float ScaleAt(int row, int index) => scales[ScalePlace(row, index)];

    /// <summary>The lower halves of 32 bytes hold the first 8 outputs of a group, and the upper halves the others.</summary>
    private (int Byte, int Shift) Place(int output, int input)
        => ((output / GroupOutputs * quads + input / Quad) * StepBytes + output % 8 * Quad + input % Quad, output % GroupOutputs < 8 ? 0 : 4);

    /// <summary>Scales that are needed together lie together: all inputs of a block of outputs, or 16 outputs with the same inputs.</summary>
    private int ScalePlace(int row, int index) => outputsLast ? index * Inputs + row
        : (row / GroupOutputs * ((Inputs + block - 1) / block) + index) * GroupOutputs + row % GroupOutputs;

    /// <summary>Multiplies rows of floats with the matrix. The inputs are rounded to 8 bits over their own range.</summary>
    /// <param name="input">Values shaped [rows, inputs].</param>
    /// <param name="rows">Number of rows.</param>
    /// <returns>Values shaped [rows, outputs].</returns>
    public float[] Multiply(float[] input, int rows) {
        float[] output = new float[checked(rows * Outputs)];
        if (output.Length is 0 || Inputs is 0) {
            return output;
        }
        int parts = outputsLast ? (Outputs + block - 1) / block : (Outputs + GroupOutputs - 1) / GroupOutputs, fours = (rows + Quad - 1) / Quad, width = quads * Quad;
        long work = (long) rows * Inputs * Outputs / 16;
        byte[] rounded = [];
        Int8Matrix.Range[] ranges = [];
        if (!outputsLast) {
            rounded = ArrayPool<byte>.Shared.Rent(rows * width);
            ranges = new Int8Matrix.Range[rows];
            Kernels.Split(rows, (long) rows * Inputs / 4, (start, end) => {
                for (int row = start; row < end; row++) {
                    ranges[row] = Round(input.AsSpan(row * Inputs, Inputs), rounded.AsSpan(row * width, width));
                }
            });
        }
        // Many rows: each thread takes some of them. Few rows: each thread takes some of the outputs.
        if (fours >= Environment.ProcessorCount) {
            Kernels.Split(fours, work, (start, end) => Run(start, end, 0, parts));
        } else {
            Kernels.Split(parts, work, (start, end) => Run(0, fours, start, end));
        }
        if (rounded.Length > 0) {
            ArrayPool<byte>.Shared.Return(rounded);
        }
        return output;

        void Run(int firstFour, int lastFour, int firstPart, int lastPart) {
            if (outputsLast) {
                AddScaledInputs(input, rows, firstFour, lastFour, firstPart, lastPart, output);
            } else {
                AddScaledSums(rounded, ranges, rows, firstFour, lastFour, firstPart, lastPart, output);
            }
        }
    }

    /// <summary>For blocks along the outputs: the inputs take on the scales, and then all of them can be added up as whole numbers.</summary>
    private void AddScaledInputs(float[] input, int rows, int firstFour, int lastFour, int firstBlock, int lastBlock, float[] output) {
        int width = quads * Quad;
        byte[] rounded = ArrayPool<byte>.Shared.Rent(Quad * width);
        float[] scaled = ArrayPool<float>.Shared.Rent(Inputs);
        Span<Int8Matrix.Range> ranges = stackalloc Int8Matrix.Range[Quad];
        Span<int> totals = stackalloc int[Quad * GroupOutputs];
        for (int part = firstBlock; part < lastBlock; part++) {
            ReadOnlySpan<float> own = scales.AsSpan(part * Inputs, Inputs);
            for (int four = firstFour; four < lastFour; four++) {
                int first = four * Quad, count = Math.Min(Quad, rows - first);
                for (int row = 0; row < count; row++) {
                    Scale(input.AsSpan((first + row) * Inputs, Inputs), own, scaled);
                    ranges[row] = Round(scaled.AsSpan(0, Inputs), rounded.AsSpan(row * width, width));
                }
                for (int start = part * block; start < Math.Min((part + 1) * block, Outputs); start += GroupOutputs) {
                    Add(ref MemoryMarshal.GetArrayDataReference(rounded), width, count, ref codes[start / GroupOutputs * quads * StepBytes], quads, table, totals);
                    int length = Math.Min(GroupOutputs, Outputs - start);
                    for (int row = 0; row < count; row++) {
                        (float scale, int zero) = ranges[row];
                        Span<float> target = output.AsSpan((first + row) * Outputs + start, length);
                        for (int i = 0; i < length; i++) {
                            // The rounded inputs are too large by "zero", so the sums are too large by zero times the sum of the weights.
                            target[i] = (totals[row * GroupOutputs + i] - (int) corrections[start + i] * zero) * (scale * unit);
                        }
                    }
                }
            }
        }
        ArrayPool<byte>.Shared.Return(rounded);
        ArrayPool<float>.Shared.Return(scaled);
    }

    /// <summary>For blocks along the inputs: each block is added up as whole numbers, and the sums take on the scales.</summary>
    private void AddScaledSums(byte[] rounded, Int8Matrix.Range[] ranges, int rows, int firstFour, int lastFour, int firstGroup, int lastGroup, float[] output) {
        int width = quads * Quad, blocks = (Inputs + block - 1) / block;
        Span<int> totals = stackalloc int[Quad * GroupOutputs];
        Span<float> sums = stackalloc float[Quad * GroupOutputs];
        for (int group = firstGroup; group < lastGroup; group++) {
            int start = group * GroupOutputs, length = Math.Min(GroupOutputs, Outputs - start);
            for (int four = firstFour; four < lastFour; four++) {
                int first = four * Quad, count = Math.Min(Quad, rows - first);
                sums.Clear();
                for (int part = 0; part < blocks; part++) {
                    int firstQuad = part * (block / Quad);
                    Add(ref rounded[first * width + firstQuad * Quad], width, count, ref codes[(group * quads + firstQuad) * StepBytes], Math.Min(block / Quad, quads - firstQuad), table, totals);
                    ref float own = ref scales[(group * blocks + part) * GroupOutputs];
                    Vector256<float> low = Vector256.LoadUnsafe(ref own), high = Vector256.LoadUnsafe(ref own, 8);
                    for (int row = 0; row < count; row++) {
                        ReadOnlySpan<int> exact = totals.Slice(row * GroupOutputs, GroupOutputs);
                        Span<float> sum = sums.Slice(row * GroupOutputs, GroupOutputs);
                        (Vector256.Create<float>(sum) + Vector256.ConvertToSingle(Vector256.Create(exact)) * low).CopyTo(sum);
                        (Vector256.Create<float>(sum[8..]) + Vector256.ConvertToSingle(Vector256.Create(exact[8..])) * high).CopyTo(sum[8..]);
                    }
                }
                for (int row = 0; row < count; row++) {
                    (float scale, int zero) = ranges[first + row];
                    Span<float> target = output.AsSpan((first + row) * Outputs + start, length);
                    for (int i = 0; i < length; i++) {
                        target[i] = (sums[row * GroupOutputs + i] - zero * corrections[start + i]) * (scale * unit);
                    }
                }
            }
        }
    }

    static void Scale(ReadOnlySpan<float> values, ReadOnlySpan<float> factors, Span<float> target) {
        int i = 0;
        for (; i <= values.Length - 8; i += 8) {
            (Vector256.Create(values[i..]) * Vector256.Create(factors[i..])).CopyTo(target[i..]);
        }
        for (; i < values.Length; i++) {
            target[i] = values[i] * factors[i];
        }
    }

    /// <summary>Rounds one row. Unused places at the end become 0.</summary>
    static Int8Matrix.Range Round(ReadOnlySpan<float> values, Span<byte> target) {
        Int8Matrix.Range range = Int8Matrix.Range.Of(values);
        Int8Matrix.Round(values, target[..values.Length], range);
        target[values.Length..].Clear();
        return range;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<byte> Repeat(ref byte rows, int offset) => Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref rows, offset))).AsByte();

    /// <summary>Turns the codes of four inputs into numbers: the first 8 outputs, then the other 8.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static (Vector256<sbyte> First, Vector256<sbyte> Second) Look(ref byte codes, int quad, Vector256<sbyte> values) {
        Vector256<byte> pair = Vector256.LoadUnsafe(ref codes, (nuint) (quad * StepBytes)), lower = Vector256.Create((byte) 15);
        return (Avx2.Shuffle(values, (pair & lower).AsSByte()), Avx2.Shuffle(values, (Vector256.ShiftRightLogical(pair.AsUInt16(), 4).AsByte() & lower).AsSByte()));
    }

    /// <summary>Adds up the products of one group with up to four rows.</summary>
    static void Add(ref byte rows, int width, int count, ref byte codes, int quads, sbyte[] table, Span<int> totals) {
        Vector256<sbyte> values = Vector256.Create(table);
        if (count is Quad) {
            Vector256<int> a0 = default, a1 = default, b0 = default, b1 = default, c0 = default, c1 = default, d0 = default, d1 = default;
            for (int quad = 0; quad < quads; quad++) {
                (Vector256<sbyte> w0, Vector256<sbyte> w1) = Look(ref codes, quad, values);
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
            return;
        }
        for (int row = 0; row < count; row++) {
            ref byte own = ref Unsafe.Add(ref rows, row * width);
            // Two sums take turns, so that the processor need not wait for the last result.
            Vector256<int> low = default, high = default, otherLow = default, otherHigh = default;
            int quad = 0;
            for (; quad + 1 < quads; quad += 2) {
                (Vector256<sbyte> w0, Vector256<sbyte> w1) = Look(ref codes, quad, values);
                (Vector256<sbyte> w2, Vector256<sbyte> w3) = Look(ref codes, quad + 1, values);
                Vector256<byte> a = Repeat(ref own, quad * Quad), b = Repeat(ref own, (quad + 1) * Quad);
                low = AvxVnni.MultiplyWideningAndAdd(low, a, w0);
                high = AvxVnni.MultiplyWideningAndAdd(high, a, w1);
                otherLow = AvxVnni.MultiplyWideningAndAdd(otherLow, b, w2);
                otherHigh = AvxVnni.MultiplyWideningAndAdd(otherHigh, b, w3);
            }
            if (quad < quads) {
                (Vector256<sbyte> w0, Vector256<sbyte> w1) = Look(ref codes, quad, values);
                Vector256<byte> a = Repeat(ref own, quad * Quad);
                low = AvxVnni.MultiplyWideningAndAdd(low, a, w0);
                high = AvxVnni.MultiplyWideningAndAdd(high, a, w1);
            }
            (low + otherLow).CopyTo(totals[(row * GroupOutputs)..]);
            (high + otherHigh).CopyTo(totals[(row * GroupOutputs + 8)..]);
        }
    }
}
