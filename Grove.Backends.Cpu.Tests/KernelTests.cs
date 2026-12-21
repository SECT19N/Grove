namespace Grove.Backends.Cpu.Tests;

public class MatMulKernelTests {
    [Fact]
    public void TwoByTwo() {
        var output = new float[4];
        MatMulKernels.MatMul([1, 2, 3, 4], [5, 6, 7, 8], output, 2, 2, 2);
        Check.Close([19, 22, 43, 50], output);
    }
}

public class ConvKernelTests {
    [Theory]
    [InlineData(5, 3, 1, 0, 1, 3)]
    [InlineData(5, 3, 2, 1, 1, 3)]
    [InlineData(7, 3, 1, 0, 2, 3)]
    [InlineData(2, 3, 2, 0, 1, 0)]   // kernel does not fit
    public void OutputSize(int size, int kernelSize, int stride, int padding, int dilation, int expected)
        => Assert.Equal(expected, ConvKernels.ConvOut(size, kernelSize, stride, padding, dilation));

    [Fact]
    public void Conv2dSumsTheWindowAndAddsBias() {
        var output = ConvKernels.Conv2d([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 1, 3, 3, [1, 1, 1, 1], 1, 2, 2, [1]);
        Check.Close([13, 17, 25, 29], output);
    }

    [Fact]
    public void Conv2dPadsWithZeros() {
        var output = ConvKernels.Conv2d([1], 1, 1, 1, 1, Enumerable.Repeat(1f, 9).ToArray(), 1, 3, 3, [0], padding: 1);
        Check.Close([1], output);
    }

    [Fact]
    public void DepthwiseKeepsChannelsApart() {
        var output = ConvKernels.Conv2d([2, 3], 1, 2, 1, 1, [10, 100], 2, 1, 1, [0, 0], groups: 2);
        Check.Close([20, 300], output);
    }

    [Fact]
    public void ConvTransposeScattersInput()
        => Check.Close([1, 1, 2, 2], ConvKernels.ConvTranspose1d([1, 2], 1, 1, 2, [1, 1], 1, 2, stride: 2));

    [Fact]
    public void CausalDilatedConvLooksOnlyBack()
        => Check.Close([1, 2, 13, 24], ConvKernels.CausalDilatedConv([1, 2, 3, 4], [1, 10], 2));
}

public class PoolAndUpsampleTests {
    static readonly float[] Grid = [1, 2, 3, 4, 5, 6, 7, 8, 9];

    [Fact] public void MaxPool() => Check.Close([5, 6, 8, 9], PoolKernels.MaxPool2d(Grid, 3, 3, 2, 1));
    [Fact] public void MaxPoolThatDoesNotFitIsEmpty() => Assert.Empty(PoolKernels.MaxPool2d([1, 2, 3, 4], 2, 2, 3, 2));
    [Fact] public void AdaptiveAvgPool() => Check.Close([3, 4, 6, 7], PoolKernels.AdaptiveAvgPool2d(Grid, 3, 3, 2, 2));

    [Fact]
    public void NearestRepeatsPixels()
        => Check.Close([1, 1, 2, 2], UpsampleKernels.Nearest([1, 2], 1, 2, 1, 4));

    [Fact]
    public void BilinearUsesHalfPixelCenters()
        => Check.Close([0, 1, 3, 4], UpsampleKernels.Bilinear([0, 4], 1, 2, 1, 4));
}
