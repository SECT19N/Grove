namespace Grove.Backends.Cpu;

public static class PoolKernels {
    /// <summary>One channel, height x width, square kernel, no padding.</summary>
    public static float[] MaxPool2d(float[] input, int height, int width, int kernelSize, int stride) {
        int outputHeight = ConvKernels.ConvOut(height, kernelSize, stride), outputWidth = ConvKernels.ConvOut(width, kernelSize, stride);
        var output = new float[outputHeight * outputWidth];
        for (int outputRow = 0; outputRow < outputHeight; outputRow++)
            for (int outputColumn = 0; outputColumn < outputWidth; outputColumn++) {
                float max = float.NegativeInfinity;
                for (int kernelRow = 0; kernelRow < kernelSize; kernelRow++)
                    for (int kernelColumn = 0; kernelColumn < kernelSize; kernelColumn++)
                        max = Math.Max(max, input[(outputRow * stride + kernelRow) * width + outputColumn * stride + kernelColumn]);
                output[outputRow * outputWidth + outputColumn] = max;
            }
        return output;
    }

    /// <summary>One channel, adaptive average pooling to outputHeight x outputWidth.</summary>
    public static float[] AdaptiveAvgPool2d(float[] input, int height, int width, int outputHeight, int outputWidth) {
        var output = new float[outputHeight * outputWidth];
        for (int outputRow = 0; outputRow < outputHeight; outputRow++)
            for (int outputColumn = 0; outputColumn < outputWidth; outputColumn++) {
                int top = outputRow * height / outputHeight, bottom = ((outputRow + 1) * height + outputHeight - 1) / outputHeight;
                int left = outputColumn * width / outputWidth, right = ((outputColumn + 1) * width + outputWidth - 1) / outputWidth;
                float sum = 0;
                for (int row = top; row < bottom; row++)
                    for (int column = left; column < right; column++) sum += input[row * width + column];
                output[outputRow * outputWidth + outputColumn] = sum / ((bottom - top) * (right - left));
            }
        return output;
    }
}
