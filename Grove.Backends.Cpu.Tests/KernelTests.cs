namespace Grove.Backends.Cpu.Tests;

/// <summary>Tests for matrix multiplication on flat arrays.</summary>
public class MatMulKernelTests {
    /// <summary>Multiplies two 2 by 2 matrices.</summary>
    [Fact]
    public void TwoByTwo() {
        float[] output = new float[4];
        MatMulKernels.MatMul([1, 2, 3, 4], [5, 6, 7, 8], output, 2, 2, 2);
        Check.Close([19, 22, 43, 50], output);
    }
}

/// <summary>Tests for convolution on flat arrays.</summary>
public class ConvKernelTests {
    /// <summary>Output length of a convolution along one axis.</summary>
    /// <param name="size">Input length.</param>
    /// <param name="kernelSize">Kernel length.</param>
    /// <param name="stride">Step of the kernel.</param>
    /// <param name="padding">Zeros on each side.</param>
    /// <param name="dilation">Gap between kernel elements.</param>
    /// <param name="expected">Wanted output length.</param>
    [Theory]
    [InlineData(5, 3, 1, 0, 1, 3)]
    [InlineData(5, 3, 2, 1, 1, 3)]
    [InlineData(7, 3, 1, 0, 2, 3)]
    [InlineData(2, 3, 2, 0, 1, 0)]   // kernel does not fit
    public void OutputSize(int size, int kernelSize, int stride, int padding, int dilation, int expected)
        => Assert.Equal(expected, ConvKernels.ConvOut(size, kernelSize, stride, padding, dilation));

    /// <summary>Each output is the window sum plus the bias.</summary>
    [Fact]
    public void Conv2dSumsTheWindowAndAddsBias() {
        float[] output = ConvKernels.Conv2d([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 1, 3, 3, [1, 1, 1, 1], 1, 2, 2, [1]);
        Check.Close([13, 17, 25, 29], output);
    }

    /// <summary>Positions outside the input count as zero.</summary>
    [Fact]
    public void Conv2dPadsWithZeros() {
        float[] output = ConvKernels.Conv2d([1], 1, 1, 1, 1, Enumerable.Repeat(1f, 9).ToArray(), 1, 3, 3, [0], padding: 1);
        Check.Close([1], output);
    }

    /// <summary>With one group per channel, channels do not mix.</summary>
    [Fact]
    public void DepthwiseKeepsChannelsApart() {
        float[] output = ConvKernels.Conv2d([2, 3], 1, 2, 1, 1, [10, 100], 2, 1, 1, [0, 0], groups: 2);
        Check.Close([20, 300], output);
    }

    /// <summary>Each input value is spread over the output.</summary>
    [Fact]
    public void ConvTransposeScattersInput()
        => Check.Close([1, 1, 2, 2], ConvKernels.ConvTranspose1d([1, 2], 1, 1, 2, [1, 1], 1, 2, stride: 2));

    /// <summary>An output depends only on the current and earlier inputs.</summary>
    [Fact]
    public void CausalDilatedConvLooksOnlyBack()
        => Check.Close([1, 2, 13, 24], ConvKernels.CausalDilatedConv([1, 2, 3, 4], [1, 10], 2));
}

/// <summary>Tests for pooling and upsampling on flat arrays.</summary>
public class PoolAndUpsampleTests {
    static readonly float[] Grid = [1, 2, 3, 4, 5, 6, 7, 8, 9];

    /// <summary>Takes the largest value of each window.</summary>
    [Fact] public void MaxPool() => Check.Close([5, 6, 8, 9], PoolKernels.MaxPool2d(Grid, 3, 3, 2, 1));

    /// <summary>A window larger than the input gives no output.</summary>
    [Fact] public void MaxPoolThatDoesNotFitIsEmpty() => Assert.Empty(PoolKernels.MaxPool2d([1, 2, 3, 4], 2, 2, 3, 2));

    /// <summary>Averages into a requested output size.</summary>
    [Fact] public void AdaptiveAvgPool() => Check.Close([3, 4, 6, 7], PoolKernels.AdaptiveAvgPool2d(Grid, 3, 3, 2, 2));

    /// <summary>Nearest upsampling copies each pixel.</summary>
    [Fact]
    public void NearestRepeatsPixels()
        => Check.Close([1, 1, 2, 2], UpsampleKernels.Nearest([1, 2], 1, 2, 1, 4));

    /// <summary>Bilinear upsampling samples at pixel centers.</summary>
    [Fact]
    public void BilinearUsesHalfPixelCenters()
        => Check.Close([0, 1, 3, 4], UpsampleKernels.Bilinear([0, 4], 1, 2, 1, 4));
}
