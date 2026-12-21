namespace Grove.Backends.Cpu;

public static class MatMulKernels {
    /// <summary>Reference loop, row-major. left is [rows, inner], right is [inner, columns], output is [rows, columns].</summary>
    public static void MatMul(float[] left, float[] right, float[] output, int rows, int inner, int columns) {
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++) {
                float sum = 0;
                for (int i = 0; i < inner; i++) sum += left[row * inner + i] * right[i * columns + column];
                output[row * columns + column] = sum;
            }
    }
}
