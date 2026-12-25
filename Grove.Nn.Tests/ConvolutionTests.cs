namespace Grove.Nn.Tests;

/// <summary>Compares the fast convolutions with the simple ones, including gradients.</summary>
public class ConvolutionTests {
    static (float[] Output, int[] Shape, float[] InputGradient, float[] WeightGradient) Run(Func<Tensor, Tensor, Tensor> function, Tensor input, Tensor weights) {
        input = input.TrackGradient();
        weights = weights.TrackGradient();
        Tensor output = function(input, weights);
        if (output.ToArray().Length is 0) {
            return ([], output.Shape, [], []);
        }
        Tensor.Seed(9);
        (output * Tensor.Randn(output.Shape)).Sum().Backward();
        return (output.ToArray(), output.Shape, input.Grad!.ToArray(), weights.Grad!.ToArray());
    }

    /// <summary>Random sizes cover padding, strides, dilation, groups, wide and narrow images, and more or fewer images than threads.</summary>
    [Fact]
    public void FastEqualsSimple() {
        Random random = new(1);
        for (int trial = 0; trial < 300; trial++) {
            int groups = random.Next(1, 4), channels = groups * random.Next(1, 4), filters = groups * random.Next(1, 7), stride = random.Next(1, 4), dilation = random.Next(1, 3);
            int kernel = random.Next(1, 5), padding = random.Next(0, 4), batch = random.Next(1, 20), height = random.Next(1, 14), width = random.Next(1, 40);
            bool flat = random.Next(4) is 0;
            string name = $"groups {groups}, channels {channels}, filters {filters}, stride {stride}, dilation {dilation}, kernel {kernel}, padding {padding}, batch {batch}, {height} x {width}, flat {flat}";
            int[] Shape(int first, int second, params int[] size) => [first, second, .. flat ? size[1..] : size];
            Tensor input = Tensor.Randn(Shape(batch, channels, height, width));
            Compare(name, (x, w) => Convolution.Conv(x, w, null, stride, padding, dilation, groups), (x, w) => Convolution.ConvByWindows(x, w, null, stride, padding, dilation, groups),
                    input, Tensor.Randn(Shape(filters, channels / groups, kernel, kernel)));
            int smallest = flat ? width : Math.Min(height, width);
            if ((smallest - 1) * stride - 2 * padding + dilation * (kernel - 1) + 1 > 0) {
                Compare("transposed, " + name, (x, w) => Convolution.ConvTranspose(x, w, null, stride, padding, dilation, groups), (x, w) => Convolution.ConvTransposeByWindows(x, w, null, stride, padding, dilation, groups),
                        input, Tensor.Randn(Shape(channels, filters / groups, kernel, kernel)));
            }
        }
    }

    /// <summary>Filters that see one channel each have a way of their own, for few and many channels and for wide rows.</summary>
    [Fact]
    public void OneFilterPerChannelEqualsSimple() {
        Random random = new(2);
        for (int trial = 0; trial < 60; trial++) {
            int channels = random.Next(2, 40), perChannel = random.Next(1, 7), kernel = random.Next(1, 8), stride = random.Next(1, 3), padding = random.Next(0, kernel), batch = random.Next(1, 10);
            int height = random.Next(kernel, 20), width = random.Next(kernel, 90);
            Compare($"channels {channels}, times {perChannel}, kernel {kernel}, stride {stride}, padding {padding}, batch {batch}, {height} x {width}",
                    (x, w) => Convolution.Conv(x, w, null, stride, padding, 1, channels), (x, w) => Convolution.ConvByWindows(x, w, null, stride, padding, 1, channels),
                    Tensor.Randn(batch, channels, height, width), Tensor.Randn(channels * perChannel, 1, kernel, kernel));
        }
    }

    static void Compare(string name, Func<Tensor, Tensor, Tensor> fast, Func<Tensor, Tensor, Tensor> simple, Tensor input, Tensor weights) {
        (float[] output, int[] shape, float[] inputGradient, float[] weightGradient) = Run(fast, input, weights);
        (float[] wantedOutput, int[] wantedShape, float[] wantedInputGradient, float[] wantedWeightGradient) = Run(simple, input, weights);
        Assert.Equal(wantedShape, shape);
        foreach ((float[] wanted, float[] actual) in new[] { (wantedOutput, output), (wantedInputGradient, inputGradient), (wantedWeightGradient, weightGradient) }) {
            Assert.Equal(wanted.Length, actual.Length);
            for (int i = 0; i < wanted.Length; i++) {
                Assert.True(MathF.Abs(wanted[i] - actual[i]) <= 1e-3f * MathF.Max(1, MathF.Abs(wanted[i])), $"{name}: expected {wanted[i]}, got {actual[i]} at {i}");
            }
        }
    }

    /// <summary>Results never depend on thread timing.</summary>
    [Fact]
    public void GradientsRepeatExactly() {
        Tensor input = Tensor.Randn(32, 8, 24, 24), weights = Tensor.Randn(16, 8, 3, 3);
        float[] first = Run((x, w) => Convolution.Conv(x, w, null, padding: 1), input, weights).WeightGradient;
        for (int i = 0; i < 10; i++) {
            Assert.Equal(first, Run((x, w) => Convolution.Conv(x, w, null, padding: 1), input, weights).WeightGradient);
        }
    }

    /// <summary>Undefined numbers are not hidden by pooling, and wrong sizes are explained.</summary>
    [Fact]
    public void EdgeCases() {
        Assert.Equal([float.NaN, 4], Convolution.MaxPool(Check.Of([1, float.NaN, 3, 4], 1, 1, 4), 2, 2).ToArray());
        Assert.Equal([1, 1, 2], Convolution.MaxPool(Check.Of([-5, -6], 1, 1, 2), 2, 2, 1).Shape);
        Assert.Contains("channels", Assert.Throws<ArgumentException>(() => Convolution.Conv(Tensor.Ones(1, 3, 5, 5), Tensor.Ones(2, 4, 3, 3), null)).Message);
        Assert.Equal([1, 2, 0, 0], Convolution.Conv(Tensor.Ones(1, 3, 2, 2), Tensor.Ones(2, 3, 3, 3), null).Shape);
    }
}
