using System.Numerics;

namespace Grove.Core.Tests;

public class StrideTests {
    [Fact] public void ContiguousStridesAreRowMajor() => Assert.Equal([12, 4, 1], Strides.Contiguous([2, 3, 4]));
    [Fact] public void ScalarHasNoStrides() => Assert.Empty(Strides.Contiguous([]));
    [Fact] public void OffsetAddsBaseAndStrides() => Assert.Equal(28L, Strides.Offset(5, [1, 2, 3], [12, 4, 1]));
}

public class BroadcastingTests {
    [Fact] public void ShapesAlignFromTheRight() => Assert.Equal([4, 2, 3], Broadcasting.Shape([4, 1, 3], [2, 1]));
    [Fact] public void MismatchThrows() => Assert.Throws<ArgumentException>(() => Broadcasting.Shape([2, 3], [4]));

    [Fact]
    public void SumToShapeReducesBroadcastDims()
        => Check.Close([3, 1], [6, 6, 6], Broadcasting.SumToShape(Tensor.Ones(2, 3, 2), [3, 1]));
}

public class GradCheckTests {
    static double SumSquares(double[] input) => input.Sum(value => value * value);

    [Fact]
    public void CorrectGradientHasSmallError()
        => Assert.True(GradCheck.MaxRelError(SumSquares, [1, -2, 3], [2, -4, 6]) < 1e-6);

    [Fact]
    public void WrongGradientIsDetected()
        => Assert.True(GradCheck.MaxRelError(SumSquares, [1, -2, 3], [2, -4, 7]) > 0.1);

    [Fact]
    public void InputIsRestored() {
        double[] input = [1, -2];
        GradCheck.MaxRelError(SumSquares, input, [2, -4]);
        Assert.Equal([1, -2], input);
    }
}

public class MathOpsTests {
    static Tensor MakeInput() => Check.Of([1, 2, 3, 4], 1, 4);

    [Fact] public void VarUnbiased() => Check.Close([5f / 3], MathOps.Var(MakeInput(), 1));
    [Fact] public void VarBiased() => Check.Close([1.25f], MathOps.Var(MakeInput(), 1, unbiased: false));
    [Fact] public void StdIsRootOfVar() => Check.Close([1.118034f], MathOps.Std(MakeInput(), 1, unbiased: false));
    [Fact] public void Norm2() => Check.Close([5], MathOps.Norm(Check.Of([3, -4], 2), 2, 0));
    [Fact] public void NormInfinity() => Check.Close([4], MathOps.Norm(Check.Of([3, -4], 2), float.PositiveInfinity, 0));
    [Fact] public void Cumsum() => Check.Close([1, 3, 6, 10], MathOps.Cumsum([1, 2, 3, 4]));

    [Fact]
    public void LogSumExpDoesNotOverflow()
        => Check.Close([1000.69315f], MathOps.LogSumExp(Check.Of([1000, 1000], 2), 0), 1e-3);

    [Fact] public void Outer() => Check.Close([2, 2], [3, 4, 6, 8], MathOps.Outer(Check.Of([1, 2], 2), Check.Of([3, 4], 2)));

    [Fact]
    public void EinsumIsBatchedMatMul()
        => Check.Close([1, 1, 1], [11], MathOps.EinsumBijBjk(Check.Of([1, 2], 1, 1, 2), Check.Of([3, 4], 1, 2, 1)));

    [Fact]
    public void MatMulBackward() {
        var (leftGradient, rightGradient) = MathOps.MatMulBackward(Check.Of([1, 2], 1, 2), Check.Of([3, 4], 2, 1), Tensor.Ones(1, 1));
        Check.Close([1, 2], [3, 4], leftGradient);
        Check.Close([2, 1], [1, 2], rightGradient);
    }
}

public class SignalTests {
    static Complex[] ToComplex(params double[] values) => [.. values.Select(value => new Complex(value, 0))];

    [Fact]
    public void FftOfImpulseIsFlat()
        => Assert.All(Signal.Fft(ToComplex(1, 0, 0, 0)), bin => Check.Close(1, bin.Magnitude));

    [Fact]
    public void FftMatchesDirectDft() {
        var spectrum = Signal.Fft(ToComplex(1, 2, 3, 4));
        Check.Close(10, spectrum[0].Real);
        Check.Close(-2, spectrum[1].Real); Check.Close(2, spectrum[1].Imaginary);
        Check.Close(-2, spectrum[2].Real);
        Check.Close(-2, spectrum[3].Real); Check.Close(-2, spectrum[3].Imaginary);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void FftRejectsOtherLengths(int n) => Assert.Throws<ArgumentException>(() => Signal.Fft(new Complex[n]));

    [Fact]
    public void StftFramesAndWindows() {
        var spectrum = Signal.Stft([1, 1, 1, 1, 1, 1], fftSize: 4, hop: 2);
        Assert.Equal(2, spectrum.Length);
        Check.Close(2, spectrum[0][0].Real);   // a periodic Hann window of 4 sums to 2
    }

    [Fact] public void StftRejectsShortInput() => Assert.Throws<ArgumentException>(() => Signal.Stft([1, 1], 4, 2));

    [Fact]
    public void MelScaleRoundTrips() {
        Check.Close(0, Signal.HzToMel(0));
        Check.Close(781.170, Signal.HzToMel(700), 1e-2);
        Check.Close(1234, Signal.MelToHz(Signal.HzToMel(1234)), 1e-6);
    }

    [Fact]
    public void MelFiltersAreTriangles() {
        var filters = Signal.MelFilters(melCount: 4, fftSize: 64, sampleRate: 16000);
        Assert.Equal(4, filters.GetLength(0));
        Assert.Equal(33, filters.GetLength(1));
        Assert.All(filters.Cast<float>(), value => Assert.InRange(value, 0f, 1f));
        for (int filter = 0; filter < 4; filter++) Assert.Contains(Enumerable.Range(0, 33), bin => filters[filter, bin] > 0);
    }
}

public class RandomOpsTests {
    [Fact]
    public void NormalHasZeroMeanAndUnitVariance() {
        var random = new Random(1);
        var samples = Enumerable.Range(0, 100_000).Select(_ => (double) RandomOps.Normal(random)).ToArray();
        Check.Close(0, samples.Average(), 0.02);
        Check.Close(1, samples.Average(value => value * value), 0.02);
    }

    [Fact]
    public void MultinomialNeverPicksZeroProbability()
        => Assert.Equal(1, RandomOps.Multinomial([0, 1, 0], new ZeroRandom()));

    [Fact]
    public void MultinomialFollowsProbabilities() {
        var random = new Random(2);
        int ones = Enumerable.Range(0, 20_000).Count(_ => RandomOps.Multinomial([0.25f, 0.75f], random) == 1);
        Check.Close(0.75, ones / 20_000.0, 0.02);
    }

    sealed class ZeroRandom : Random { public override double NextDouble() => 0; }
}
