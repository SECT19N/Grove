namespace Grove.Core;

/// <summary>Matrix routines. They work in double precision inside. Only Diagonal and Trace pass gradients on.</summary>
/// <remarks>Use it to solve equations and to take matrices apart, for example in statistics. To solve equations, prefer <c>Solve</c> to <c>Inverse</c>: it is faster and more exact.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Linalg" /></example>
public static class Linalg {
    /// <summary>Reduced QR decomposition.</summary>
    /// <param name="a">Matrix to decompose.</param>
    /// <returns>The orthogonal factor Q and the upper triangular factor R, whose diagonal is never negative.</returns>
    public static (Tensor Q, Tensor R) Qr(Tensor a) {
        double[,] r = Read(a);
        int rows = r.GetLength(0), columns = r.GetLength(1), size = Math.Min(rows, columns);
        double[,] q = Identity(rows);
        for (int step = 0; step < size; step++) {
            double[] mirror = new double[rows];
            double length = 0;
            for (int row = step; row < rows; row++) {
                mirror[row] = r[row, step];
                length += mirror[row] * mirror[row];
            }
            mirror[step] += mirror[step] < 0 ? -Math.Sqrt(length) : Math.Sqrt(length);
            double scale = 0;
            for (int row = step; row < rows; row++) {
                scale += mirror[row] * mirror[row];
            }
            if (scale is 0) {
                continue;
            }
            for (int column = step; column < columns; column++) {
                double dot = 0;
                for (int row = step; row < rows; row++) {
                    dot += mirror[row] * r[row, column];
                }
                for (int row = step; row < rows; row++) {
                    r[row, column] -= 2 * dot / scale * mirror[row];
                }
            }
            for (int row = 0; row < rows; row++) {
                double dot = 0;
                for (int column = step; column < rows; column++) {
                    dot += q[row, column] * mirror[column];
                }
                for (int column = step; column < rows; column++) {
                    q[row, column] -= 2 * dot / scale * mirror[column];
                }
            }
        }
        double[,] reducedQ = new double[rows, size], reducedR = new double[size, columns];
        for (int i = 0; i < size; i++) {
            int sign = r[i, i] < 0 ? -1 : 1;
            for (int row = 0; row < rows; row++) {
                reducedQ[row, i] = sign * q[row, i];
            }
            for (int column = i; column < columns; column++) {
                reducedR[i, column] = sign * r[i, column];
            }
        }
        return (Write(reducedQ), Write(reducedR));
    }

    /// <summary>The diagonal of a matrix.</summary>
    /// <param name="a">A matrix.</param>
    /// <returns>A vector holding the diagonal elements.</returns>
    public static Tensor Diagonal(Tensor a) {
        CheckMatrix(a);
        int columns = a.Size(1);
        float[] positions = new float[Math.Min(a.Size(0), columns)];
        for (int i = 0; i < positions.Length; i++) {
            positions[i] = i * (columns + 1);
        }
        return a.Reshape(-1).IndexSelect(0, Tensor.FromArray(positions, positions.Length));
    }

    /// <summary>Sum of the diagonal of a matrix.</summary>
    /// <param name="a">A square matrix.</param>
    /// <returns>A one-element tensor with the sum of the diagonal.</returns>
    public static Tensor Trace(Tensor a) => Diagonal(a).Sum();

    /// <summary>Square root of a symmetric positive semi-definite matrix.</summary>
    /// <param name="a">The matrix.</param>
    /// <returns>A matrix that gives the input when multiplied by itself.</returns>
    public static Tensor SqrtPsd(Tensor a) {
        (double[] values, double[,] vectors) = SymmetricEigen(Read(a));
        int size = values.Length;
        double[,] root = new double[size, size];
        for (int k = 0; k < size; k++) {
            double value = Math.Sqrt(Math.Max(values[k], 0));      // rounding can push a zero slightly below 0
            for (int row = 0; row < size; row++) {
                for (int column = 0; column < size; column++) {
                    root[row, column] += value * vectors[row, k] * vectors[column, k];
                }
            }
        }
        return Write(root);
    }

    /// <summary>Eigenvalues and eigenvectors of a symmetric matrix.</summary>
    /// <param name="a">A symmetric matrix.</param>
    /// <returns>The eigenvalues from small to large, and a matrix with one eigenvector per column.</returns>
    public static (Tensor Values, Tensor Vectors) Eigh(Tensor a) {
        (double[] values, double[,] vectors) = SymmetricEigen(Read(a));
        return (Tensor.FromArray(Array.ConvertAll(values, value => (float) value), values.Length), Write(vectors));
    }

    /// <summary>Reduced singular value decomposition: a = U * diag(S) * V transposed.</summary>
    /// <param name="a">Matrix to decompose.</param>
    /// <returns>The left vectors as columns, the singular values from large to small, and the right vectors as columns.</returns>
    public static (Tensor U, Tensor S, Tensor V) Svd(Tensor a) {
        CheckMatrix(a);
        if (a.Size(0) < a.Size(1)) {
            (Tensor left, Tensor singular, Tensor right) = Svd(a.T);
            return (right, singular, left);
        }
        // One-sided Jacobi: turn pairs of columns until all are at right angles.
        double[,] work = Read(a);
        int rows = work.GetLength(0), columns = work.GetLength(1);
        double[,] v = Identity(columns);
        bool changed = true;
        for (int sweep = 0; sweep < 60 && changed; sweep++) {
            changed = false;
            for (int p = 0; p < columns; p++) {
                for (int q = p + 1; q < columns; q++) {
                    double pp = 0, qq = 0, pq = 0;
                    for (int row = 0; row < rows; row++) {
                        pp += work[row, p] * work[row, p];
                        qq += work[row, q] * work[row, q];
                        pq += work[row, p] * work[row, q];
                    }
                    if (Math.Abs(pq) <= 1e-14 * Math.Sqrt(pp * qq) || pq is 0) {
                        continue;
                    }
                    changed = true;
                    (double cosine, double sine) = Rotation(pp, qq, pq);
                    RotateColumns(work, p, q, cosine, sine);
                    RotateColumns(v, p, q, cosine, sine);
                }
            }
        }
        double[] lengths = new double[columns];
        for (int column = 0; column < columns; column++) {
            double sum = 0;
            for (int row = 0; row < rows; row++) {
                sum += work[row, column] * work[row, column];
            }
            lengths[column] = Math.Sqrt(sum);
        }
        int[] order = [.. Enumerable.Range(0, columns).OrderByDescending(column => lengths[column])];
        double[,] sortedU = new double[rows, columns], sortedV = new double[columns, columns];
        for (int column = 0; column < columns; column++) {
            double length = lengths[order[column]];
            for (int row = 0; row < rows; row++) {
                sortedU[row, column] = length is 0 ? 0 : work[row, order[column]] / length;
            }
            for (int row = 0; row < columns; row++) {
                sortedV[row, column] = v[row, order[column]];
            }
        }
        return (Write(sortedU), Tensor.FromArray([.. order.Select(column => (float) lengths[column])], columns), Write(sortedV));
    }

    /// <summary>Lower triangular matrix that gives the input when multiplied by its own transpose.</summary>
    /// <param name="a">A symmetric positive definite matrix.</param>
    /// <returns>The lower triangular factor.</returns>
    public static Tensor Cholesky(Tensor a) {
        double[,] matrix = ReadSquare(a);
        int size = matrix.GetLength(0);
        double[,] lower = new double[size, size];
        for (int row = 0; row < size; row++) {
            for (int column = 0; column <= row; column++) {
                double rest = matrix[row, column];
                for (int k = 0; k < column; k++) {
                    rest -= lower[row, k] * lower[column, k];
                }
                if (row == column && rest <= 0) {
                    throw new ArgumentException("The matrix is not positive definite.", nameof(a));
                }
                lower[row, column] = row == column ? Math.Sqrt(rest) : rest / lower[column, column];
            }
        }
        return Write(lower);
    }

    /// <summary>Solves a * x = b.</summary>
    /// <param name="a">A square matrix.</param>
    /// <param name="b">Right side: a vector, or a matrix with one problem per column.</param>
    /// <returns>The solution, shaped like b.</returns>
    public static Tensor Solve(Tensor a, Tensor b) {
        if (b.Rank is 1) {
            return Solve(a, b.Unsqueeze(1)).Squeeze(1);
        }
        double[,] right = Read(b);
        if (right.GetLength(0) != a.Size(0)) {
            throw new ArgumentException("Both sides need the same number of rows.", nameof(b));
        }
        return Eliminate(ReadSquare(a), right) is 0
            ? throw new ArgumentException("The matrix has no inverse.", nameof(a))
            : Write(right);
    }

    /// <summary>The matrix that undoes a square matrix.</summary>
    /// <param name="a">A square matrix.</param>
    /// <returns>The inverse.</returns>
    public static Tensor Inverse(Tensor a) => Solve(a, Tensor.Eye(a.Size(0)));

    /// <summary>Determinant of a square matrix.</summary>
    /// <param name="a">A square matrix.</param>
    /// <returns>The determinant.</returns>
    public static float Det(Tensor a) => (float) Eliminate(ReadSquare(a), new double[a.Size(0), 0]);

    /// <summary>Gauss-Jordan elimination with row swaps. The right side becomes the solution.</summary>
    /// <returns>The determinant, or 0 if the matrix has no inverse.</returns>
    static double Eliminate(double[,] matrix, double[,] right) {
        int size = matrix.GetLength(0), columns = right.GetLength(1);
        double determinant = 1;
        for (int step = 0; step < size; step++) {
            int pivot = step;
            for (int row = step + 1; row < size; row++) {
                if (Math.Abs(matrix[row, step]) > Math.Abs(matrix[pivot, step])) {
                    pivot = row;
                }
            }
            double value = matrix[pivot, step];
            if (value is 0) {
                return 0;
            }
            if (pivot != step) {
                determinant = -determinant;
                for (int column = 0; column < size; column++) {
                    (matrix[step, column], matrix[pivot, column]) = (matrix[pivot, column], matrix[step, column]);
                }
                for (int column = 0; column < columns; column++) {
                    (right[step, column], right[pivot, column]) = (right[pivot, column], right[step, column]);
                }
            }
            determinant *= value;
            for (int column = 0; column < size; column++) {
                matrix[step, column] /= value;
            }
            for (int column = 0; column < columns; column++) {
                right[step, column] /= value;
            }
            for (int row = 0; row < size; row++) {
                double factor = matrix[row, step];
                if (row == step || factor is 0) {
                    continue;
                }
                for (int column = 0; column < size; column++) {
                    matrix[row, column] -= factor * matrix[step, column];
                }
                for (int column = 0; column < columns; column++) {
                    right[row, column] -= factor * right[step, column];
                }
            }
        }
        return determinant;
    }

    /// <summary>Jacobi eigenvalue method. Values come back from small to large.</summary>
    static (double[] Values, double[,] Vectors) SymmetricEigen(double[,] input) {
        int size = input.GetLength(0);
        if (input.GetLength(1) != size) {
            throw new ArgumentException("The matrix must be square.");
        }
        double[,] matrix = new double[size, size];
        double total = 0;
        for (int row = 0; row < size; row++) {
            for (int column = 0; column < size; column++) {
                matrix[row, column] = (input[row, column] + input[column, row]) / 2;
                total += matrix[row, column] * matrix[row, column];
            }
        }
        double[,] vectors = Identity(size);
        for (int sweep = 0; sweep < 60; sweep++) {
            double offDiagonal = 0;
            for (int row = 0; row < size; row++) {
                for (int column = row + 1; column < size; column++) {
                    offDiagonal += matrix[row, column] * matrix[row, column];
                }
            }
            if (offDiagonal <= 1e-26 * total) {
                break;
            }
            for (int p = 0; p < size; p++) {
                for (int q = p + 1; q < size; q++) {
                    if (matrix[p, q] is 0) {
                        continue;
                    }
                    (double cosine, double sine) = Rotation(matrix[p, p], matrix[q, q], matrix[p, q]);
                    RotateColumns(matrix, p, q, cosine, sine);
                    for (int column = 0; column < size; column++) {
                        double first = matrix[p, column], second = matrix[q, column];
                        matrix[p, column] = cosine * first - sine * second;
                        matrix[q, column] = sine * first + cosine * second;
                    }
                    RotateColumns(vectors, p, q, cosine, sine);
                }
            }
        }
        int[] order = [.. Enumerable.Range(0, size).OrderBy(i => matrix[i, i])];
        double[,] sorted = new double[size, size];
        for (int column = 0; column < size; column++) {
            for (int row = 0; row < size; row++) {
                sorted[row, column] = vectors[row, order[column]];
            }
        }
        return ([.. order.Select(i => matrix[i, i])], sorted);
    }

    /// <summary>The rotation that makes the off-diagonal entry of a symmetric 2 by 2 matrix zero.</summary>
    static (double Cosine, double Sine) Rotation(double pp, double qq, double pq) {
        double slope = (qq - pp) / (2 * pq);
        double tangent = (slope < 0 ? -1 : 1) / (Math.Abs(slope) + Math.Sqrt(slope * slope + 1));
        double cosine = 1 / Math.Sqrt(tangent * tangent + 1);
        return (cosine, tangent * cosine);
    }

    static void RotateColumns(double[,] matrix, int p, int q, double cosine, double sine) {
        for (int row = 0; row < matrix.GetLength(0); row++) {
            double first = matrix[row, p], second = matrix[row, q];
            matrix[row, p] = cosine * first - sine * second;
            matrix[row, q] = sine * first + cosine * second;
        }
    }

    static double[,] Identity(int size) {
        double[,] result = new double[size, size];
        for (int i = 0; i < size; i++) {
            result[i, i] = 1;
        }
        return result;
    }

    static void CheckMatrix(Tensor a) {
        if (a.Rank is not 2) {
            throw new ArgumentException($"Expected a matrix, got {a.Rank} dimensions.", nameof(a));
        }
    }

    static double[,] ReadSquare(Tensor a) {
        double[,] result = Read(a);
        return result.GetLength(0) == result.GetLength(1) ? result : throw new ArgumentException("The matrix must be square.", nameof(a));
    }

    static double[,] Read(Tensor a) {
        CheckMatrix(a);
        int rows = a.Size(0), columns = a.Size(1);
        double[,] result = new double[rows, columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                result[row, column] = a.Data[row * columns + column];
            }
        }
        return result;
    }

    static Tensor Write(double[,] values) {
        int rows = values.GetLength(0), columns = values.GetLength(1);
        float[] result = new float[rows * columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                result[row * columns + column] = (float) values[row, column];
            }
        }
        return new Tensor(result, [rows, columns]);
    }
}
