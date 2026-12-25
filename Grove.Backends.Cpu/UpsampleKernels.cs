namespace Grove.Backends.Cpu;

/// <summary>Image enlargement on flat arrays.</summary>
public static class UpsampleKernels {
    /// <summary>Upsampling that copies the nearest pixel.</summary>
    /// <param name="input">One channel, flat row-major.</param>
    /// <param name="height">Input height.</param>
    /// <param name="width">Input width.</param>
    /// <param name="outputHeight">Output height.</param>
    /// <param name="outputWidth">Output width.</param>
    /// <returns>Flat enlarged image.</returns>
    public static float[] Nearest(float[] input, int height, int width, int outputHeight, int outputWidth) {
        float[] output = new float[outputHeight * outputWidth];
        for (int row = 0; row < outputHeight; row++) {
            for (int column = 0; column < outputWidth; column++) {
                output[row * outputWidth + column] = input[(row * height / outputHeight) * width + column * width / outputWidth];
            }
        }
        return output;
    }

    /// <summary>Half-pixel centers, clamped at the edges.</summary>
    /// <param name="input">One channel, flat row-major.</param>
    /// <param name="height">Input height.</param>
    /// <param name="width">Input width.</param>
    /// <param name="outputHeight">Output height.</param>
    /// <param name="outputWidth">Output width.</param>
    /// <returns>Flat enlarged image.</returns>
    public static float[] Bilinear(float[] input, int height, int width, int outputHeight, int outputWidth) {
        float[] output = new float[outputHeight * outputWidth];
        for (int row = 0; row < outputHeight; row++) {
            float sourceRow = Math.Max((row + 0.5f) * height / outputHeight - 0.5f, 0);
            int upperRow = (int) sourceRow, lowerRow = Math.Min(upperRow + 1, height - 1);
            float rowFraction = sourceRow - upperRow;
            for (int column = 0; column < outputWidth; column++) {
                float sourceColumn = Math.Max((column + 0.5f) * width / outputWidth - 0.5f, 0);
                int leftColumn = (int) sourceColumn, rightColumn = Math.Min(leftColumn + 1, width - 1);
                float columnFraction = sourceColumn - leftColumn;
                float top = (1 - columnFraction) * input[upperRow * width + leftColumn] + columnFraction * input[upperRow * width + rightColumn];
                float bottom = (1 - columnFraction) * input[lowerRow * width + leftColumn] + columnFraction * input[lowerRow * width + rightColumn];
                output[row * outputWidth + column] = (1 - rowFraction) * top + rowFraction * bottom;
            }
        }
        return output;
    }
}
