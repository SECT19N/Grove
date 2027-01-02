using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Grove.Core;

/// <summary>Where the numbers of a matrix are in an array. A turned matrix needs no copy, only other steps.</summary>
/// <param name="Values">The array.</param>
/// <param name="Start">Place of the first number.</param>
/// <param name="RowStep">Distance between two rows.</param>
/// <param name="ColumnStep">Distance between two columns.</param>
readonly record struct MatrixView(float[] Values, int Start, int RowStep, int ColumnStep);

/// <summary>Matrix products for all but the smallest sizes. Blocks of six rows and two vectors of columns stay in registers while they are added up, and the right matrix is copied into the order in which it is read.</summary>
static class MatrixKernels {
    /// <summary>Rows of the result that are calculated together.</summary>
    const int Strip = 6;

    /// <summary>Numbers added up before moving on, so that one panel stays in the fastest cache.</summary>
    const int Depth = 256;

    /// <summary>Numbers of the right matrix that a thread copies at a time, so that they stay in its own cache.</summary>
    const int ChunkSize = 1 << 17;

    /// <summary>Rows of the left matrix used before moving on, for the same reason. A multiple of the strip.</summary>
    const int RowBlock = 20 * Strip;

    /// <summary>Fewer rows do not pay for the copy.</summary>
    const int LeastRows = 8;

    /// <summary>Columns of the result that are calculated together.</summary>
    static int Panel => 2 * Vector<float>.Count;

    /// <summary>Copies some columns of the right matrix: rows from first on, each filled up to a whole panel.</summary>
    /// <param name="firstColumn">First column.</param>
    /// <param name="count">Number of columns, at most a panel.</param>
    /// <param name="target">Receives a panel for each row of the right matrix, one after another.</param>
    public delegate void PanelCopy(int firstColumn, int count, Span<float> target);

    /// <summary>True if this way is faster than simple loops.</summary>
    public static bool IsWorth(int rows, int columns) => rows >= LeastRows && columns >= Vector<float>.Count;

    /// <summary>Multiplies pairs of matrices.</summary>
    /// <param name="left">Left matrices.</param>
    /// <param name="right">Right matrices, as many as left ones.</param>
    /// <param name="rows">Rows of the left matrices.</param>
    /// <param name="inner">Columns of the left matrices and rows of the right ones.</param>
    /// <param name="columns">Columns of the right matrices.</param>
    /// <returns>The products, one after another.</returns>
    public static float[] Multiply(ReadOnlySpan<MatrixView> left, ReadOnlySpan<MatrixView> right, int rows, int inner, int columns) {
        float[] output = Arrays.Zeros(checked(left.Length * rows * columns));
        if (output.Length is 0 || inner is 0) {
            return output;
        }
        if (left.Length < Environment.ProcessorCount) {
            for (int i = 0; i < left.Length; i++) {
                MatrixView own = right[i];
                Multiply(left[i], (first, count, target) => Copy(own, inner, first, count, target), rows, inner, columns, output, i * rows * columns);
            }
            return output;
        }
        MatrixView[] lefts = left.ToArray(), rights = right.ToArray();
        Kernels.Split(lefts.Length, (long) lefts.Length * rows * inner * columns / 4, (start, end) => {
            int panels = (columns + Panel - 1) / Panel;
            float[] packed = ArrayPool<float>.Shared.Rent(panels * Panel * inner);
            for (int i = start; i < end; i++) {
                if (i == start || rights[i] != rights[i - 1]) {
                    for (int panel = 0; panel < panels; panel++) {
                        Copy(rights[i], inner, panel * Panel, Math.Min(Panel, columns - panel * Panel), packed.AsSpan(panel * Panel * inner, Panel * inner));
                    }
                }
                AddProduct(lefts[i], 0, rows, inner, columns, packed, 0, panels, output, i * rows * columns);
            }
            ArrayPool<float>.Shared.Return(packed);
        });
        return output;
    }

    /// <summary>Multiplies one pair of matrices on several threads.</summary>
    /// <param name="left">Left matrix.</param>
    /// <param name="copy">Reads the right matrix, which may be stored in another number type.</param>
    /// <param name="rows">Rows of the left matrix.</param>
    /// <param name="inner">Columns of the left matrix.</param>
    /// <param name="columns">Columns of the right matrix.</param>
    /// <param name="output">Receives the result, which is added to what is there.</param>
    /// <param name="start">Where the result starts.</param>
    public static void Multiply(MatrixView left, PanelCopy copy, int rows, int inner, int columns, float[] output, int start) {
        int panels = (columns + Panel - 1) / Panel, strips = (rows + Strip - 1) / Strip;
        long work = (long) rows * inner * columns / 4;
        if (panels >= 2 * Environment.ProcessorCount && columns > rows) {
            // Wide results: each thread copies and uses its own columns.
            int together = Math.Clamp(ChunkSize / (Panel * inner), 1, Math.Max(1, panels / (2 * Environment.ProcessorCount)));
            Share((panels + together - 1) / together, work, chunk => {
                int first = chunk * together, last = Math.Min(first + together, panels);
                float[] packed = ArrayPool<float>.Shared.Rent((last - first) * Panel * inner);
                for (int panel = first; panel < last; panel++) {
                    copy(panel * Panel, Math.Min(Panel, columns - panel * Panel), packed.AsSpan((panel - first) * Panel * inner, Panel * inner));
                }
                AddProduct(left, 0, rows, inner, columns, packed, first, last, output, start);
                ArrayPool<float>.Shared.Return(packed);
            });
            return;
        }
        float[] all = ArrayPool<float>.Shared.Rent(panels * Panel * inner);
        Share(panels, (long) inner * columns, panel => copy(panel * Panel, Math.Min(Panel, columns - panel * Panel), all.AsSpan(panel * Panel * inner, Panel * inner)));
        int parts = Math.Min(strips, 3 * Environment.ProcessorCount);
        Share(parts, work, part => AddProduct(left, (int) ((long) strips * part / parts) * Strip, Math.Min(rows, (int) ((long) strips * (part + 1) / parts) * Strip), inner, columns, all, 0, panels, output, start));
        ArrayPool<float>.Shared.Return(all);
    }

    /// <summary>Runs numbered tasks, on several threads if there is enough work. Threads that are done early take more of them.</summary>
    static void Share(int count, long work, Action<int> body) {
        if (count < 2 || work < 1 << 16) {
            for (int i = 0; i < count; i++) {
                body(i);
            }
            return;
        }
        Parallel.For(0, count, body);
    }

    /// <summary>Copies some columns of a matrix, row by row, and fills missing columns with zeros.</summary>
    public static void Copy(MatrixView matrix, int rows, int firstColumn, int count, Span<float> target) {
        int panel = Panel, start = matrix.Start + firstColumn * matrix.ColumnStep;
        if (count < panel) {
            target.Clear();
        }
        if (matrix.ColumnStep is 1) {
            for (int row = 0; row < rows; row++) {
                matrix.Values.AsSpan(start + row * matrix.RowStep, count).CopyTo(target[(row * panel)..]);
            }
            return;
        }
        for (int column = 0; column < count; column++) {
            ref float source = ref matrix.Values[start + column * matrix.ColumnStep];
            ref float own = ref target[column];
            for (int row = 0; row < rows; row++) {
                Unsafe.Add(ref own, row * panel) = Unsafe.Add(ref source, row * matrix.RowStep);
            }
        }
    }

    /// <summary>Adds the product for some rows and panels.</summary>
    static void AddProduct(MatrixView left, int firstRow, int lastRow, int inner, int columns, float[] packed, int firstPanel, int lastPanel, float[] output, int start) {
        for (int row = firstRow; row < lastRow; row += RowBlock) {
            AddRowBlock(left, row, Math.Min(row + RowBlock, lastRow), inner, columns, packed, firstPanel, lastPanel, output, start);
        }
    }

    static void AddRowBlock(MatrixView left, int firstRow, int lastRow, int inner, int columns, float[] packed, int firstPanel, int lastPanel, float[] output, int start) {
        // The rows of a turned matrix are far apart, so they are copied as well.
        float[]? strips = left.ColumnStep is 1 ? null : ArrayPool<float>.Shared.Rent(RowBlock * Depth);
        Span<float> rest = stackalloc float[Strip * Panel];
        for (int depth = 0; depth < inner; depth += Depth) {
            int count = Math.Min(Depth, inner - depth);
            if (strips is not null) {
                for (int row = firstRow; row < lastRow; row++) {
                    ref float source = ref left.Values[left.Start + row * left.RowStep + depth * left.ColumnStep];
                    ref float target = ref strips[(row - firstRow) / Strip * Strip * Depth + (row - firstRow) % Strip];
                    for (int i = 0; i < count; i++) {
                        Unsafe.Add(ref target, i * Strip) = Unsafe.Add(ref source, i * left.ColumnStep);
                    }
                }
            }
            for (int panel = firstPanel; panel < lastPanel; panel++) {
                ref float right = ref packed[((panel - firstPanel) * inner + depth) * Panel];
                int width = Math.Min(Panel, columns - panel * Panel);
                for (int row = firstRow; row < lastRow; row += Strip) {
                    int height = Math.Min(Strip, lastRow - row);
                    ref float own = ref strips is null ? ref left.Values[left.Start + row * left.RowStep + depth] : ref strips[(row - firstRow) * Depth];
                    (int rowStep, int step) = strips is null ? (left.RowStep, 1) : (1, Strip);
                    ref float target = ref output[start + row * columns + panel * Panel];
                    if (width == Panel) {
                        AddRows(ref own, rowStep, step, ref right, count, ref target, columns, height);
                        continue;
                    }
                    rest.Clear();
                    AddRows(ref own, rowStep, step, ref right, count, ref rest[0], Panel, height);
                    for (int i = 0; i < height; i++) {
                        for (int column = 0; column < width; column++) {
                            Unsafe.Add(ref target, i * columns + column) += rest[i * Panel + column];
                        }
                    }
                }
            }
        }
        if (strips is not null) {
            ArrayPool<float>.Shared.Return(strips);
        }
    }

    static void AddRows(ref float left, int rowStep, int step, ref float right, int count, ref float target, int targetStep, int height) {
        if (height is Strip) {
            AddSixRows(ref left, rowStep, step, ref right, count, ref target, targetStep);
            return;
        }
        int row = 0;
        for (; row + 1 < height; row += 2) {
            AddTwoRows(ref Unsafe.Add(ref left, row * rowStep), rowStep, step, ref right, count, ref Unsafe.Add(ref target, row * targetStep), targetStep);
        }
        if (row < height) {
            AddOneRow(ref Unsafe.Add(ref left, row * rowStep), step, ref right, count, ref Unsafe.Add(ref target, row * targetStep));
        }
    }

    static void AddSixRows(ref float left, nint rowStep, nint step, ref float right, int count, ref float target, nint targetStep) {
        nuint second = (nuint) Vector<float>.Count;
        ref float t1 = ref Unsafe.Add(ref target, targetStep);
        ref float t2 = ref Unsafe.Add(ref t1, targetStep);
        ref float t3 = ref Unsafe.Add(ref t2, targetStep);
        ref float t4 = ref Unsafe.Add(ref t3, targetStep);
        ref float t5 = ref Unsafe.Add(ref t4, targetStep);
        Vector<float> a0 = Vector.LoadUnsafe(ref target), b0 = Vector.LoadUnsafe(ref target, second), a1 = Vector.LoadUnsafe(ref t1), b1 = Vector.LoadUnsafe(ref t1, second);
        Vector<float> a2 = Vector.LoadUnsafe(ref t2), b2 = Vector.LoadUnsafe(ref t2, second), a3 = Vector.LoadUnsafe(ref t3), b3 = Vector.LoadUnsafe(ref t3, second);
        Vector<float> a4 = Vector.LoadUnsafe(ref t4), b4 = Vector.LoadUnsafe(ref t4, second), a5 = Vector.LoadUnsafe(ref t5), b5 = Vector.LoadUnsafe(ref t5, second);
        nint row2 = 2 * rowStep, row3 = 3 * rowStep, row4 = 4 * rowStep, row5 = 5 * rowStep;
        for (int i = 0; i < count; i++) {
            Vector<float> a = Vector.LoadUnsafe(ref right), b = Vector.LoadUnsafe(ref right, second), weight = new(left);
            a0 = Vector.FusedMultiplyAdd(weight, a, a0);
            b0 = Vector.FusedMultiplyAdd(weight, b, b0);
            weight = new Vector<float>(Unsafe.Add(ref left, rowStep));
            a1 = Vector.FusedMultiplyAdd(weight, a, a1);
            b1 = Vector.FusedMultiplyAdd(weight, b, b1);
            weight = new Vector<float>(Unsafe.Add(ref left, row2));
            a2 = Vector.FusedMultiplyAdd(weight, a, a2);
            b2 = Vector.FusedMultiplyAdd(weight, b, b2);
            weight = new Vector<float>(Unsafe.Add(ref left, row3));
            a3 = Vector.FusedMultiplyAdd(weight, a, a3);
            b3 = Vector.FusedMultiplyAdd(weight, b, b3);
            weight = new Vector<float>(Unsafe.Add(ref left, row4));
            a4 = Vector.FusedMultiplyAdd(weight, a, a4);
            b4 = Vector.FusedMultiplyAdd(weight, b, b4);
            weight = new Vector<float>(Unsafe.Add(ref left, row5));
            a5 = Vector.FusedMultiplyAdd(weight, a, a5);
            b5 = Vector.FusedMultiplyAdd(weight, b, b5);
            left = ref Unsafe.Add(ref left, step);
            right = ref Unsafe.Add(ref right, 2 * second);
        }
        a0.StoreUnsafe(ref target);
        b0.StoreUnsafe(ref target, second);
        a1.StoreUnsafe(ref t1);
        b1.StoreUnsafe(ref t1, second);
        a2.StoreUnsafe(ref t2);
        b2.StoreUnsafe(ref t2, second);
        a3.StoreUnsafe(ref t3);
        b3.StoreUnsafe(ref t3, second);
        a4.StoreUnsafe(ref t4);
        b4.StoreUnsafe(ref t4, second);
        a5.StoreUnsafe(ref t5);
        b5.StoreUnsafe(ref t5, second);
    }

    static void AddTwoRows(ref float left, nint rowStep, nint step, ref float right, int count, ref float target, nint targetStep) {
        nuint second = (nuint) Vector<float>.Count;
        ref float t1 = ref Unsafe.Add(ref target, targetStep);
        Vector<float> a0 = Vector.LoadUnsafe(ref target), b0 = Vector.LoadUnsafe(ref target, second), a1 = Vector.LoadUnsafe(ref t1), b1 = Vector.LoadUnsafe(ref t1, second);
        for (int i = 0; i < count; i++) {
            Vector<float> a = Vector.LoadUnsafe(ref right), b = Vector.LoadUnsafe(ref right, second), weight = new(left);
            a0 = Vector.FusedMultiplyAdd(weight, a, a0);
            b0 = Vector.FusedMultiplyAdd(weight, b, b0);
            weight = new Vector<float>(Unsafe.Add(ref left, rowStep));
            a1 = Vector.FusedMultiplyAdd(weight, a, a1);
            b1 = Vector.FusedMultiplyAdd(weight, b, b1);
            left = ref Unsafe.Add(ref left, step);
            right = ref Unsafe.Add(ref right, 2 * second);
        }
        a0.StoreUnsafe(ref target);
        b0.StoreUnsafe(ref target, second);
        a1.StoreUnsafe(ref t1);
        b1.StoreUnsafe(ref t1, second);
    }

    static void AddOneRow(ref float left, nint step, ref float right, int count, ref float target) {
        nuint second = (nuint) Vector<float>.Count;
        Vector<float> a = Vector.LoadUnsafe(ref target), b = Vector.LoadUnsafe(ref target, second);
        for (int i = 0; i < count; i++) {
            Vector<float> weight = new(left);
            a = Vector.FusedMultiplyAdd(weight, Vector.LoadUnsafe(ref right), a);
            b = Vector.FusedMultiplyAdd(weight, Vector.LoadUnsafe(ref right, second), b);
            left = ref Unsafe.Add(ref left, step);
            right = ref Unsafe.Add(ref right, 2 * second);
        }
        a.StoreUnsafe(ref target);
        b.StoreUnsafe(ref target, second);
    }
}
