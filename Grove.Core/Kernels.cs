using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Grove.Core;

/// <summary>An operation on pairs of numbers, one at a time and in blocks.</summary>
interface IBinaryOperation {
    /// <summary>Applies the operation to two numbers.</summary>
    static abstract float Apply(float a, float b);

    /// <summary>Applies the operation to two blocks of numbers.</summary>
    static abstract Vector<float> Apply(Vector<float> a, Vector<float> b);
}

/// <summary>An operation on single numbers, one at a time and in blocks.</summary>
interface IUnaryOperation {
    /// <summary>Applies the operation to one number.</summary>
    static abstract float Apply(float a);

    /// <summary>Applies the operation to a block of numbers.</summary>
    static abstract Vector<float> Apply(Vector<float> a);
}

/// <summary>a + b.</summary>
readonly struct AddOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a + b;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b) => a + b;
}

/// <summary>a - b.</summary>
readonly struct SubtractOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a - b;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b) => a - b;
}

/// <summary>a * b.</summary>
readonly struct MultiplyOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a * b;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b) => a * b;
}

/// <summary>a / b.</summary>
readonly struct DivideOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a / b;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b) => a / b;
}

/// <summary>The left value. Used to copy a tensor out to a larger broadcast shape.</summary>
readonly struct LeftOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b) => a;
}

/// <summary>The larger value.</summary>
readonly struct MaximumOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a >= b ? a : b;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b)
        => Vector.ConditionalSelect(Vector.GreaterThanOrEqual(a, b), a, b);
}

/// <summary>The smaller value.</summary>
readonly struct MinimumOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a <= b ? a : b;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b)
        => Vector.ConditionalSelect(Vector.LessThanOrEqual(a, b), a, b);
}

/// <summary>1 where a is greater than b.</summary>
readonly struct GreaterOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a > b ? 1 : 0;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b)
        => Vector.ConditionalSelect(Vector.GreaterThan(a, b), Vector<float>.One, Vector<float>.Zero);
}

/// <summary>1 where a is greater than or equal to b.</summary>
readonly struct GreaterOrEqualOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a >= b ? 1 : 0;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b)
        => Vector.ConditionalSelect(Vector.GreaterThanOrEqual(a, b), Vector<float>.One, Vector<float>.Zero);
}

/// <summary>1 where a equals b.</summary>
readonly struct EqualOperation : IBinaryOperation {
    public static float Apply(float a, float b) => a == b ? 1 : 0;
    public static Vector<float> Apply(Vector<float> a, Vector<float> b)
        => Vector.ConditionalSelect(Vector.Equals(a, b), Vector<float>.One, Vector<float>.Zero);
}

/// <summary>e raised to a.</summary>
readonly struct ExpOperation : IUnaryOperation {
    public static float Apply(float a) => MathF.Exp(a);
    public static Vector<float> Apply(Vector<float> a) => Vector.Exp(a);
}

/// <summary>Natural logarithm.</summary>
readonly struct LogOperation : IUnaryOperation {
    public static float Apply(float a) => MathF.Log(a);
    public static Vector<float> Apply(Vector<float> a) => Vector.Log(a);
}

/// <summary>Square root.</summary>
readonly struct SqrtOperation : IUnaryOperation {
    public static float Apply(float a) => MathF.Sqrt(a);
    public static Vector<float> Apply(Vector<float> a) => Vector.SquareRoot(a);
}

/// <summary>Absolute value.</summary>
readonly struct AbsOperation : IUnaryOperation {
    public static float Apply(float a) => MathF.Abs(a);
    public static Vector<float> Apply(Vector<float> a) => Vector.Abs(a);
}

/// <summary>Logistic sigmoid.</summary>
readonly struct SigmoidOperation : IUnaryOperation {
    public static float Apply(float a) => 1f / (1f + MathF.Exp(-a));
    public static Vector<float> Apply(Vector<float> a) => Vector<float>.One / (Vector<float>.One + Vector.Exp(-a));
}

/// <summary>A number times its sigmoid.</summary>
readonly struct SiluOperation : IUnaryOperation {
    public static float Apply(float a) => a * SigmoidOperation.Apply(a);
    public static Vector<float> Apply(Vector<float> a) => a * SigmoidOperation.Apply(a);
}

/// <summary>The loops behind the tensor operations. They work on flat row-major arrays and know nothing about gradients.</summary>
static class Kernels {
    /// <summary>Work below this many elementary steps stays on one thread.</summary>
    const long ParallelThreshold = 1 << 16;

    /// <summary>Rows of the right matrix handled together, so they stay in the cache.</summary>
    const int MatMulBlock = 256;

    /// <summary>Splits a range over threads when there is enough work.</summary>
    /// <param name="count">Length of the range.</param>
    /// <param name="work">Rough number of elementary steps in total.</param>
    /// <param name="body">Handles the part from start up to but not including end.</param>
    public static void Split(int count, long work, Action<int, int> body) {
        int parts = (int) Math.Min(Math.Min(count, Environment.ProcessorCount), work / (ParallelThreshold / 2));
        if (work < ParallelThreshold || parts < 2) {
            if (count > 0) {
                body(0, count);
            }
            return;
        }
        Parallel.For(0, parts, part => body((int) ((long) count * part / parts), (int) ((long) count * (part + 1) / parts)));
    }

    /// <summary>Applies an operation to two arrays, repeating dimensions of size 1.</summary>
    /// <param name="a">Left values.</param>
    /// <param name="aShape">Shape of the left values.</param>
    /// <param name="b">Right values.</param>
    /// <param name="bShape">Shape of the right values.</param>
    /// <param name="shape">Shape of the result.</param>
    /// <returns>The result in row-major order.</returns>
    public static float[] Binary<TOperation>(float[] a, int[] aShape, float[] b, int[] bShape, int[] shape)
        where TOperation : struct, IBinaryOperation {
        float[] output = Arrays.Unfilled(Count(shape));
        if (output.Length is 0) {
            return output;
        }
        (int[] sizes, int[] aStrides, int[] bStrides) = MergeDimensions(shape, BroadcastStrides(aShape, shape), BroadcastStrides(bShape, shape));
        int last = sizes.Length - 1, inner = sizes[last], aStep = aStrides[last], bStep = bStrides[last];
        if (last is 0) {
            Split(inner, inner, (start, end) => BinaryRow<TOperation>(a, start * aStep, aStep, b, start * bStep, bStep, output, start, end - start));
            return output;
        }
        Split(output.Length / inner, output.Length, (start, end) => {
            int[] index = new int[last];
            int aOffset = 0, bOffset = 0;
            for (int dim = last - 1, rest = start; dim >= 0; dim--) {
                index[dim] = rest % sizes[dim];
                rest /= sizes[dim];
                aOffset += index[dim] * aStrides[dim];
                bOffset += index[dim] * bStrides[dim];
            }
            for (int row = start; row < end; row++) {
                BinaryRow<TOperation>(a, aOffset, aStep, b, bOffset, bStep, output, row * inner, inner);
                for (int dim = last - 1; dim >= 0; dim--) {
                    aOffset += aStrides[dim];
                    bOffset += bStrides[dim];
                    if (++index[dim] < sizes[dim]) {
                        break;
                    }
                    aOffset -= sizes[dim] * aStrides[dim];
                    bOffset -= sizes[dim] * bStrides[dim];
                    index[dim] = 0;
                }
            }
        });
        return output;
    }

    /// <summary>One run of a binary operation. A step of 0 repeats the same value.</summary>
    static void BinaryRow<TOperation>(float[] a, int aOffset, int aStep, float[] b, int bOffset, int bStep, float[] output, int offset, int count)
        where TOperation : struct, IBinaryOperation {
        int i = 0, width = Vector<float>.Count;
        if (count >= width && aStep <= 1 && bStep <= 1) {
            ref float aStart = ref a[aOffset];
            ref float bStart = ref b[bOffset];
            ref float outputStart = ref output[offset];
            Vector<float> aRepeated = new(aStart), bRepeated = new(bStart);
            for (; i <= count - width; i += width) {
                Vector<float> left = aStep is 0 ? aRepeated : Vector.LoadUnsafe(ref aStart, (nuint) i);
                Vector<float> right = bStep is 0 ? bRepeated : Vector.LoadUnsafe(ref bStart, (nuint) i);
                TOperation.Apply(left, right).StoreUnsafe(ref outputStart, (nuint) i);
            }
        }
        for (; i < count; i++) {
            output[offset + i] = TOperation.Apply(a[aOffset + i * aStep], b[bOffset + i * bStep]);
        }
    }

    /// <summary>Applies a vectorized operation to every element.</summary>
    /// <param name="input">Values to change.</param>
    /// <returns>The results.</returns>
    public static float[] Unary<TOperation>(float[] input) where TOperation : struct, IUnaryOperation {
        float[] output = Arrays.Unfilled(input.Length);
        Split(input.Length, input.Length * 4L, (start, end) => {
            int i = start, width = Vector<float>.Count;
            for (; i <= end - width; i += width) {
                TOperation.Apply(new Vector<float>(input, i)).CopyTo(output, i);
            }
            for (; i < end; i++) {
                output[i] = TOperation.Apply(input[i]);
            }
        });
        return output;
    }

    /// <summary>Limits every element to a range.</summary>
    /// <param name="input">Values to limit.</param>
    /// <param name="min">Smallest result.</param>
    /// <param name="max">Largest result.</param>
    /// <returns>The results.</returns>
    public static float[] Clamp(float[] input, float min, float max) {
        float[] output = Arrays.Unfilled(input.Length);
        Split(input.Length, input.Length, (start, end) => {
            int i = start, width = Vector<float>.Count;
            Vector<float> lowest = new(min), highest = new(max);
            for (; i <= end - width; i += width) {
                Vector<float> values = new(input, i);
                values = Vector.ConditionalSelect(Vector.LessThan(values, lowest), lowest, Vector.ConditionalSelect(Vector.GreaterThan(values, highest), highest, values));
                values.CopyTo(output, i);
            }
            for (; i < end; i++) {
                output[i] = input[i] < min ? min : input[i] > max ? max : input[i];
            }
        });
        return output;
    }

    /// <summary>Copies a gradient where the value lies inside a range, and puts zeros elsewhere.</summary>
    /// <param name="gradient">Values to copy.</param>
    /// <param name="values">Values to test.</param>
    /// <param name="min">Lower end of the range, not included.</param>
    /// <param name="max">Upper end of the range, not included.</param>
    /// <returns>The results.</returns>
    public static float[] KeepInside(float[] gradient, float[] values, float min, float max) {
        float[] output = Arrays.Unfilled(gradient.Length);
        Split(gradient.Length, gradient.Length, (start, end) => {
            int i = start, width = Vector<float>.Count;
            Vector<float> lowest = new(min), highest = new(max);
            for (; i <= end - width; i += width) {
                Vector<float> tested = new(values, i);
                Vector<int> inside = Vector.GreaterThan(tested, lowest) & Vector.LessThan(tested, highest);
                Vector.ConditionalSelect(inside, new Vector<float>(gradient, i), Vector<float>.Zero).CopyTo(output, i);
            }
            for (; i < end; i++) {
                output[i] = values[i] > min && values[i] < max ? gradient[i] : 0;
            }
        });
        return output;
    }

    /// <summary>Applies a function to every element.</summary>
    /// <param name="input">Values to change.</param>
    /// <param name="function">Function of one number.</param>
    /// <returns>The results.</returns>
    public static float[] Map(float[] input, Func<float, float> function) {
        float[] output = Arrays.Unfilled(input.Length);
        Split(input.Length, input.Length * 8L, (start, end) => {
            for (int i = start; i < end; i++) {
                output[i] = function(input[i]);
            }
        });
        return output;
    }

    /// <summary>Adds one array onto another.</summary>
    /// <param name="target">Array that is changed.</param>
    /// <param name="values">Values to add.</param>
    public static void AddInto(float[] target, float[] values)
        => Split(target.Length, target.Length, (start, end) => AddInto(target.AsSpan(start, end - start), values.AsSpan(start, end - start)));

    /// <summary>Adds one run of numbers onto another.</summary>
    /// <param name="target">Numbers that are changed.</param>
    /// <param name="values">Values to add.</param>
    public static void AddInto(Span<float> target, ReadOnlySpan<float> values) {
        int i = 0, width = Vector<float>.Count;
        for (; i <= target.Length - width; i += width) {
            (new Vector<float>(target[i..]) + new Vector<float>(values[i..])).CopyTo(target[i..]);
        }
        for (; i < target.Length; i++) {
            target[i] += values[i];
        }
    }

    /// <summary>Sum of a run of numbers. Blocks are added up in double precision.</summary>
    /// <param name="values">Numbers to add.</param>
    /// <returns>The total.</returns>
    public static double Sum(ReadOnlySpan<float> values) {
        double total = 0;
        int width = Vector<float>.Count;
        while (values.Length > 0) {
            ReadOnlySpan<float> block = values[..Math.Min(values.Length, 1024)];
            Vector<float> lanes = Vector<float>.Zero;
            int i = 0;
            for (; i <= block.Length - width; i += width) {
                lanes += new Vector<float>(block[i..]);
            }
            total += Vector.Sum(lanes);
            for (; i < block.Length; i++) {
                total += block[i];
            }
            values = values[block.Length..];
        }
        return total;
    }

    /// <summary>Sums the middle dimension of [outer, size, inner].</summary>
    /// <param name="input">Values to add.</param>
    /// <param name="outer">Number of elements before the dimension.</param>
    /// <param name="size">Length of the dimension.</param>
    /// <param name="inner">Number of elements after the dimension.</param>
    /// <returns>Sums shaped [outer, inner].</returns>
    public static float[] SumMiddle(float[] input, int outer, int size, int inner) {
        float[] output = Arrays.Zeros(outer * inner);
        if (inner is 1) {
            Split(outer, input.Length, (start, end) => {
                for (int row = start; row < end; row++) {
                    output[row] = (float) Sum(input.AsSpan(row * size, size));
                }
            });
        } else if (outer >= Environment.ProcessorCount) {
            Split(outer, input.Length, (start, end) => {
                for (int block = start; block < end; block++) {
                    for (int i = 0; i < size; i++) {
                        AddInto(output.AsSpan(block * inner, inner), input.AsSpan((block * size + i) * inner, inner));
                    }
                }
            });
        } else {
            Split(inner, input.Length, (start, end) => {
                for (int block = 0; block < outer; block++) {
                    for (int i = 0; i < size; i++) {
                        AddInto(output.AsSpan(block * inner + start, end - start), input.AsSpan((block * size + i) * inner + start, end - start));
                    }
                }
            });
        }
        return output;
    }

    /// <summary>Reorders dimensions.</summary>
    /// <param name="input">Values to reorder.</param>
    /// <param name="shape">Shape of the input.</param>
    /// <param name="order">Old dimension to place at each new position.</param>
    /// <returns>The reordered values.</returns>
    public static float[] Permute(float[] input, int[] shape, int[] order) {
        float[] output = Arrays.Unfilled(input.Length);
        if (input.Length is 0) {
            return output;
        }
        int[] oldStrides = Strides.Contiguous(shape);
        int[] newShape = Array.ConvertAll(order, dim => shape[dim]);
        int[] newStrides = Array.ConvertAll(order, dim => oldStrides[dim]);
        (int[] sizes, int[] strides, _) = MergeDimensions(newShape, newStrides, Strides.Contiguous(newShape));
        int last = sizes.Length - 1, inner = sizes[last], step = strides[last];
        Split(input.Length / inner, input.Length * 2L, (start, end) => {
            for (int row = start; row < end; row++) {
                int offset = 0;
                for (int dim = last - 1, rest = row; dim >= 0; dim--) {
                    offset += rest % sizes[dim] * strides[dim];
                    rest /= sizes[dim];
                }
                if (step is 1) {
                    input.AsSpan(offset, inner).CopyTo(output.AsSpan(row * inner, inner));
                } else {
                    for (int i = 0, position = row * inner; i < inner; i++, offset += step) {
                        output[position + i] = input[offset];
                    }
                }
            }
        });
        return output;
    }

    /// <summary>Multiplies batches of matrices.</summary>
    /// <param name="left">Left matrices, one after another.</param>
    /// <param name="leftOffsets">Where the left matrix of each product starts.</param>
    /// <param name="right">Right matrices, one after another.</param>
    /// <param name="rightOffsets">Where the right matrix of each product starts.</param>
    /// <param name="rows">Rows of the left matrices.</param>
    /// <param name="inner">Columns of the left matrices and rows of the right ones.</param>
    /// <param name="columns">Columns of the right matrices.</param>
    /// <returns>The products, one after another.</returns>
    public static float[] MatMul(float[] left, int[] leftOffsets, float[] right, int[] rightOffsets, int rows, int inner, int columns) {
        int batch = leftOffsets.Length;
        if (MatrixKernels.IsWorth(rows, columns)) {
            return MatrixKernels.Multiply(Views(leftOffsets, left, inner), Views(rightOffsets, right, columns), rows, inner, columns);
        }
        float[] output = Arrays.Zeros(checked(batch * rows * columns));
        if (output.Length is 0 || inner is 0) {
            return output;
        }
        long work = (long) batch * rows * inner * columns / 4;
        if (columns < Vector<float>.Count) {
            // Too narrow for whole vectors: line up the right columns as rows and take dot products.
            float[] turned = new float[right.Length];
            int matrixSize = inner * columns;
            for (int matrix = 0; matrix < right.Length / matrixSize; matrix++) {
                for (int row = 0; row < inner; row++) {
                    for (int column = 0; column < columns; column++) {
                        turned[matrix * matrixSize + column * inner + row] = right[matrix * matrixSize + row * columns + column];
                    }
                }
            }
            Split(batch * rows, work, (start, end) => {
                for (int flatRow = start; flatRow < end; flatRow++) {
                    ReadOnlySpan<float> leftRow = left.AsSpan(leftOffsets[flatRow / rows] + flatRow % rows * inner, inner);
                    for (int column = 0; column < columns; column++) {
                        output[flatRow * columns + column] = Dot(leftRow, turned.AsSpan(rightOffsets[flatRow / rows] + column * inner, inner));
                    }
                }
            });
            return output;
        }
        if (batch * rows < Environment.ProcessorCount) {
            // Few rows, as when a model writes text: each thread takes some of the columns.
            const int Together = 16;
            Split((columns + Together - 1) / Together, work, (start, end) => {
                int from = start * Together, count = Math.Min(end * Together, columns) - from;
                for (int flatRow = 0; flatRow < batch * rows; flatRow++) {
                    AddRows(left, leftOffsets[flatRow / rows] + flatRow % rows * inner, right, rightOffsets[flatRow / rows] + from, 0, inner, count, output, flatRow * columns + from, columns);
                }
            });
            return output;
        }
        Split(batch * rows, work, (start, end) => {
            int flatRow = start;
            while (flatRow < end) {
                int matrix = flatRow / rows;
                int stop = Math.Min(end, (matrix + 1) * rows);
                for (int block = 0; block < inner; block += MatMulBlock) {
                    int blockEnd = Math.Min(block + MatMulBlock, inner);
                    for (int row = flatRow; row < stop; row++) {
                        AddRows(left, leftOffsets[matrix] + row % rows * inner, right, rightOffsets[matrix], block, blockEnd, columns, output, row * columns, columns);
                    }
                }
                flatRow = stop;
            }
        });
        return output;
    }

    /// <summary>Matrices that lie one after another, row by row.</summary>
    static MatrixView[] Views(int[] offsets, float[] values, int rowLength) => Array.ConvertAll(offsets, offset => new MatrixView(values, offset, rowLength, 1));

    /// <summary>Multiplies a matrix with the transposed right matrix, without building it: every result is the product of two rows.</summary>
    /// <param name="left">Values shaped [rows, inner].</param>
    /// <param name="right">Values shaped [outputs, inner].</param>
    /// <param name="rows">Rows of the left matrix.</param>
    /// <param name="inner">Length of all rows.</param>
    /// <param name="outputs">Rows of the right matrix.</param>
    /// <returns>Values shaped [rows, outputs].</returns>
    public static float[] MatMulTransposed(float[] left, float[] right, int rows, int inner, int outputs) {
        if (MatrixKernels.IsWorth(rows, outputs)) {
            return MatrixKernels.Multiply([new MatrixView(left, 0, inner, 1)], [new MatrixView(right, 0, 1, inner)], rows, inner, outputs);
        }
        float[] output = Arrays.Zeros(checked(rows * outputs));
        if (output.Length is 0 || inner is 0) {
            return output;
        }
        const int Together = 8;
        int blocks = (outputs + Together - 1) / Together;
        long work = (long) rows * inner * outputs / 4;
        if (rows >= blocks) {
            Split(rows, work, (start, end) => Multiply(start, end, 0, blocks));
        } else {
            Split(blocks, work, (start, end) => Multiply(0, rows, start, end));
        }
        return output;

        void Multiply(int firstRow, int lastRow, int firstBlock, int lastBlock) {
            for (int block = firstBlock; block < lastBlock; block++) {
                int first = block * Together, count = Math.Min(Together, outputs - first);
                for (int row = firstRow; row < lastRow; row++) {
                    ReadOnlySpan<float> own = left.AsSpan(row * inner, inner);
                    if (count is Together) {
                        EightDots(own, right.AsSpan(first * inner, Together * inner), output.AsSpan(row * outputs + first, Together));
                        continue;
                    }
                    for (int i = 0; i < count; i++) {
                        output[row * outputs + first + i] = Dot(own, right.AsSpan((first + i) * inner, inner));
                    }
                }
            }
        }
    }

    /// <summary>Products of one row with eight rows that follow each other.</summary>
    internal static void EightDots(ReadOnlySpan<float> own, ReadOnlySpan<float> others, Span<float> output) {
        int length = own.Length, width = Vector<float>.Count, i = 0;
        ref float left = ref MemoryMarshal.GetReference(own);
        ref float r0 = ref MemoryMarshal.GetReference(others);
        ref float r1 = ref Unsafe.Add(ref r0, length);
        ref float r2 = ref Unsafe.Add(ref r1, length);
        ref float r3 = ref Unsafe.Add(ref r2, length);
        ref float r4 = ref Unsafe.Add(ref r3, length);
        ref float r5 = ref Unsafe.Add(ref r4, length);
        ref float r6 = ref Unsafe.Add(ref r5, length);
        ref float r7 = ref Unsafe.Add(ref r6, length);
        Vector<float> s0 = default, s1 = default, s2 = default, s3 = default, s4 = default, s5 = default, s6 = default, s7 = default;
        for (; i <= length - width; i += width) {
            Vector<float> value = Vector.LoadUnsafe(ref left, (nuint) i);
            s0 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r0, (nuint) i), s0);
            s1 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r1, (nuint) i), s1);
            s2 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r2, (nuint) i), s2);
            s3 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r3, (nuint) i), s3);
            s4 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r4, (nuint) i), s4);
            s5 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r5, (nuint) i), s5);
            s6 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r6, (nuint) i), s6);
            s7 = Vector.FusedMultiplyAdd(value, Vector.LoadUnsafe(ref r7, (nuint) i), s7);
        }
        output[0] = Vector.Sum(s0);
        output[1] = Vector.Sum(s1);
        output[2] = Vector.Sum(s2);
        output[3] = Vector.Sum(s3);
        output[4] = Vector.Sum(s4);
        output[5] = Vector.Sum(s5);
        output[6] = Vector.Sum(s6);
        output[7] = Vector.Sum(s7);
        for (; i < length; i++) {
            float value = own[i];
            for (int row = 0; row < 8; row++) {
                output[row] += value * others[row * length + i];
            }
        }
    }

    /// <summary>Adds weighted rows of the right matrix onto one output row, four at a time. Rows of the right matrix are "stride" apart.</summary>
    internal static void AddRows(float[] left, int leftOffset, float[] right, int rightOffset, int first, int last, int columns, float[] output, int outputOffset, int stride) {
        ref float target = ref output[outputOffset];
        int width = Vector<float>.Count, k = first;
        for (; k <= last - 4; k += 4) {
            float w0 = left[leftOffset + k], w1 = left[leftOffset + k + 1], w2 = left[leftOffset + k + 2], w3 = left[leftOffset + k + 3];
            Vector<float> v0 = new(w0), v1 = new(w1), v2 = new(w2), v3 = new(w3);
            ref float r0 = ref right[rightOffset + k * stride];
            ref float r1 = ref right[rightOffset + (k + 1) * stride];
            ref float r2 = ref right[rightOffset + (k + 2) * stride];
            ref float r3 = ref right[rightOffset + (k + 3) * stride];
            int j = 0;
            for (; j <= columns - width; j += width) {
                Vector<float> sum = Vector.LoadUnsafe(ref target, (nuint) j);
                sum = Vector.FusedMultiplyAdd(v0, Vector.LoadUnsafe(ref r0, (nuint) j), sum);
                sum = Vector.FusedMultiplyAdd(v1, Vector.LoadUnsafe(ref r1, (nuint) j), sum);
                sum = Vector.FusedMultiplyAdd(v2, Vector.LoadUnsafe(ref r2, (nuint) j), sum);
                sum = Vector.FusedMultiplyAdd(v3, Vector.LoadUnsafe(ref r3, (nuint) j), sum);
                sum.StoreUnsafe(ref target, (nuint) j);
            }
            for (; j < columns; j++) {
                Unsafe.Add(ref target, j) += w0 * Unsafe.Add(ref r0, j) + w1 * Unsafe.Add(ref r1, j)
                                           + w2 * Unsafe.Add(ref r2, j) + w3 * Unsafe.Add(ref r3, j);
            }
        }
        for (; k < last; k++) {
            float weight = left[leftOffset + k];
            Vector<float> repeated = new(weight);
            ref float source = ref right[rightOffset + k * stride];
            int j = 0;
            for (; j <= columns - width; j += width) {
                Vector<float> sum = Vector.LoadUnsafe(ref target, (nuint) j);
                Vector.FusedMultiplyAdd(repeated, Vector.LoadUnsafe(ref source, (nuint) j), sum).StoreUnsafe(ref target, (nuint) j);
            }
            for (; j < columns; j++) {
                Unsafe.Add(ref target, j) += weight * Unsafe.Add(ref source, j);
            }
        }
    }

    /// <summary>Sum of the products of two runs of numbers.</summary>
    internal static float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right) {
        ReadOnlySpan<Vector<float>> leftBlocks = MemoryMarshal.Cast<float, Vector<float>>(left);
        ReadOnlySpan<Vector<float>> rightBlocks = MemoryMarshal.Cast<float, Vector<float>>(right);
        Vector<float> lanes = Vector<float>.Zero;
        for (int i = 0; i < leftBlocks.Length; i++) {
            lanes += leftBlocks[i] * rightBlocks[i];
        }
        float total = Vector.Sum(lanes);
        for (int i = leftBlocks.Length * Vector<float>.Count; i < left.Length; i++) {
            total += left[i] * right[i];
        }
        return total;
    }

    /// <summary>Number of elements in a shape.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The product of the sizes.</returns>
    public static int Count(ReadOnlySpan<int> shape) {
        int count = 1;
        foreach (int size in shape) {
            count = checked(count * size);
        }
        return count;
    }

    /// <summary>Strides that read a tensor as if it had a larger shape. Repeated dimensions get stride 0.</summary>
    /// <param name="shape">Actual shape.</param>
    /// <param name="target">Shape to read it as.</param>
    /// <returns>One stride per target dimension.</returns>
    public static int[] BroadcastStrides(int[] shape, int[] target) {
        int[] own = Strides.Contiguous(shape), strides = new int[target.Length];
        int missing = target.Length - shape.Length;
        for (int dim = 0; dim < shape.Length; dim++) {
            strides[missing + dim] = shape[dim] is 1 ? 0 : own[dim];
        }
        return strides;
    }

    /// <summary>Joins neighbouring dimensions that can be walked as one, which makes the inner loop longer.</summary>
    public static (int[] Sizes, int[] First, int[] Second) MergeDimensions(int[] shape, int[] first, int[] second) {
        List<int> sizes = [], firstStrides = [], secondStrides = [];
        for (int dim = 0; dim < shape.Length; dim++) {
            if (shape[dim] is 1) {
                continue;
            }
            bool joins = sizes.Count > 0 && firstStrides[^1] == first[dim] * shape[dim] && secondStrides[^1] == second[dim] * shape[dim];
            if (joins) {
                sizes[^1] *= shape[dim];
                firstStrides[^1] = first[dim];
                secondStrides[^1] = second[dim];
            } else {
                sizes.Add(shape[dim]);
                firstStrides.Add(first[dim]);
                secondStrides.Add(second[dim]);
            }
        }
        return sizes.Count is 0 ? ([1], [0], [0]) : ([.. sizes], [.. firstStrides], [.. secondStrides]);
    }
}
