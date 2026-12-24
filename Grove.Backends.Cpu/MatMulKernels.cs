namespace Grove.Backends.Cpu;

/// <summary>Matrix multiplication on flat arrays.</summary>
public static class MatMulKernels {
    /// <summary>Reference loop, row-major. left is [rows, inner], right is [inner, columns], output is [rows, columns].</summary>
    /// <param name="left">Left matrix, flat row-major.</param>
    /// <param name="right">Right matrix, flat row-major.</param>
    /// <param name="output">Receives the product.</param>
    /// <param name="rows">Rows of the left matrix.</param>
    /// <param name="inner">Columns of the left matrix and rows of the right.</param>
    /// <param name="columns">Columns of the right matrix.</param>
    public static void MatMul(float[] left, float[] right, float[] output, int rows, int inner, int columns) {
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                float sum = 0;
                for (int i = 0; i < inner; i++) {
                    sum += left[row * inner + i] * right[i * columns + column];
                }
                output[row * columns + column] = sum;
            }
        }
    }
}
