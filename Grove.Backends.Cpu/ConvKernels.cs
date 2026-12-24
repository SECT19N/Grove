namespace Grove.Backends.Cpu;

/// <summary>Convolution on flat arrays.</summary>
public static class ConvKernels {
    /// <summary>floor((size + 2 * padding - dilation * (kernelSize - 1) - 1) / stride) + 1, or 0 when the kernel does not fit.</summary>
    /// <param name="size">Input length along one axis.</param>
    /// <param name="kernelSize">Size of the kernel.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <returns>The output length along that axis.</returns>
    public static int ConvOut(int size, int kernelSize, int stride = 1, int padding = 0, int dilation = 1) {
        int room = size + 2 * padding - dilation * (kernelSize - 1) - 1;
        return room < 0 ? 0 : room / stride + 1;
    }

    /// <summary>input [batch, inChannels, height, width], weights [outChannels, inChannels / groups, kernelHeight, kernelWidth], bias [outChannels], all row-major. The input counts as zero outside its edges.</summary>
    /// <param name="input">Flat input values.</param>
    /// <param name="batch">Number of samples.</param>
    /// <param name="inChannels">Number of input channels.</param>
    /// <param name="height">Input height.</param>
    /// <param name="width">Input width.</param>
    /// <param name="weights">Flat kernel values.</param>
    /// <param name="outChannels">Number of output channels.</param>
    /// <param name="kernelHeight">Kernel height.</param>
    /// <param name="kernelWidth">Kernel width.</param>
    /// <param name="bias">One value per output channel.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="groups">Number of channel groups. Each output sees only its own group.</param>
    /// <returns>Flat output shaped [batch, outChannels, outputHeight, outputWidth].</returns>
    public static float[] Conv2d(float[] input, int batch, int inChannels, int height, int width,
                                 float[] weights, int outChannels, int kernelHeight, int kernelWidth, float[] bias,
                                 int stride = 1, int padding = 0, int dilation = 1, int groups = 1) {
        int outputHeight = ConvOut(height, kernelHeight, stride, padding, dilation);
        int outputWidth = ConvOut(width, kernelWidth, stride, padding, dilation);
        int inChannelsPerGroup = inChannels / groups, outChannelsPerGroup = outChannels / groups;
        float[] output = new float[batch * outChannels * outputHeight * outputWidth];
        for (int sample = 0; sample < batch; sample++) {
            for (int outChannel = 0; outChannel < outChannels; outChannel++) {
                int group = outChannel / outChannelsPerGroup;
                for (int outputRow = 0; outputRow < outputHeight; outputRow++) {
                    for (int outputColumn = 0; outputColumn < outputWidth; outputColumn++) {
                        float sum = bias[outChannel];
                        for (int channel = 0; channel < inChannelsPerGroup; channel++) {
                            for (int kernelRow = 0; kernelRow < kernelHeight; kernelRow++) {
                                for (int kernelColumn = 0; kernelColumn < kernelWidth; kernelColumn++) {
                                    int inputRow = outputRow * stride + kernelRow * dilation - padding;
                                    int inputColumn = outputColumn * stride + kernelColumn * dilation - padding;
                                    if (inputRow < 0 || inputRow >= height || inputColumn < 0 || inputColumn >= width) {
                                        continue;
                                    }
                                    int inChannel = group * inChannelsPerGroup + channel;
                                    int weightIndex = ((outChannel * inChannelsPerGroup + channel) * kernelHeight + kernelRow) * kernelWidth + kernelColumn;
                                    int inputIndex = ((sample * inChannels + inChannel) * height + inputRow) * width + inputColumn;
                                    sum += weights[weightIndex] * input[inputIndex];
                                }
                            }
                        }
                        output[((sample * outChannels + outChannel) * outputHeight + outputRow) * outputWidth + outputColumn] = sum;
                    }
                }
            }
        }
        return output;
    }

    /// <summary>input [batch, inChannels, length], weights [inChannels, outChannels, kernelSize]. Each input value is scattered into the output. Bias left out.</summary>
    /// <param name="input">Flat input values.</param>
    /// <param name="batch">Number of samples.</param>
    /// <param name="inChannels">Number of input channels.</param>
    /// <param name="length">Input length.</param>
    /// <param name="weights">Flat kernel values.</param>
    /// <param name="outChannels">Number of output channels.</param>
    /// <param name="kernelSize">Size of the kernel.</param>
    /// <param name="stride">How far the kernel moves each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="outputPadding">Extra length added to the output.</param>
    /// <returns>Flat output shaped [batch, outChannels, outputLength].</returns>
    public static float[] ConvTranspose1d(float[] input, int batch, int inChannels, int length, float[] weights, int outChannels, int kernelSize,
                                          int stride = 1, int padding = 0, int dilation = 1, int outputPadding = 0) {
        int outputLength = (length - 1) * stride - 2 * padding + dilation * (kernelSize - 1) + outputPadding + 1;
        float[] output = new float[batch * outChannels * outputLength];
        for (int sample = 0; sample < batch; sample++) {
            for (int inChannel = 0; inChannel < inChannels; inChannel++) {
                for (int position = 0; position < length; position++) {
                    for (int outChannel = 0; outChannel < outChannels; outChannel++) {
                        for (int kernelIndex = 0; kernelIndex < kernelSize; kernelIndex++) {
                            int target = position * stride + kernelIndex * dilation - padding;
                            if (target < 0 || target >= outputLength) {
                                continue;
                            }
                            float weight = weights[(inChannel * outChannels + outChannel) * kernelSize + kernelIndex];
                            float value = input[(sample * inChannels + inChannel) * length + position];
                            output[(sample * outChannels + outChannel) * outputLength + target] += weight * value;
                        }
                    }
                }
            }
        }
        return output;
    }

    /// <summary>Each output looks only at the current and earlier inputs, spaced by the dilation.</summary>
    /// <param name="input">One sequence.</param>
    /// <param name="weights">Kernel values, current step first.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <returns>One output per input position.</returns>
    public static float[] CausalDilatedConv(float[] input, float[] weights, int dilation) {
        float[] output = new float[input.Length];
        for (int time = 0; time < input.Length; time++) {
            for (int kernelIndex = 0; kernelIndex < weights.Length; kernelIndex++) {
                if (time - dilation * kernelIndex >= 0) {
                    output[time] += weights[kernelIndex] * input[time - dilation * kernelIndex];
                }
            }
        }
        return output;
    }
}
