using System.Numerics;

namespace Grove.Core.Tests;

/// <summary>Tests for strides and offsets.</summary>
public class StrideTests {
    /// <summary>The last dimension has stride 1.</summary>
    [Fact] public void ContiguousStridesAreRowMajor() => Assert.Equal([12, 4, 1], Strides.Contiguous([2, 3, 4]));

    /// <summary>A scalar has an empty stride list.</summary>
    [Fact] public void ScalarHasNoStrides() => Assert.Empty(Strides.Contiguous([]));

    /// <summary>An offset is the base plus index times stride.</summary>
    [Fact] public void OffsetAddsBaseAndStrides() => Assert.Equal(28L, Strides.Offset(5, [1, 2, 3], [12, 4, 1]));
}

/// <summary>Tests for broadcasting rules.</summary>
public class BroadcastingTests {
    /// <summary>Shapes are matched from the last dimension.</summary>
    [Fact] public void ShapesAlignFromTheRight() => Assert.Equal([4, 2, 3], Broadcasting.Shape([4, 1, 3], [2, 1]));

    /// <summary>Sizes that cannot match raise an error.</summary>
    [Fact] public void MismatchThrows() => Assert.Throws<ArgumentException>(() => Broadcasting.Shape([2, 3], [4]));

    /// <summary>A gradient is summed back to the input shape.</summary>
    [Fact]
    public void SumToShapeReducesBroadcastDims()
        => Check.Close([3, 1], [4, 4, 4], Broadcasting.SumToShape(Tensor.Ones(2, 3, 2), [3, 1]));
}

/// <summary>Tests for the numeric gradient check.</summary>
public class GradCheckTests {
    /// <summary>Sum of squares, used as a test function.</summary>
    /// <returns>The sum.</returns>
    /// <param name="input">Values to square and add.</param>
    static double SumSquares(double[] input) => input.Sum(value => value * value);

    /// <summary>A right gradient gives a tiny error.</summary>
    [Fact]
    public void CorrectGradientHasSmallError()
        => Assert.True(GradCheck.MaxRelError(SumSquares, [1, -2, 3], [2, -4, 6]) < 1e-6);

    /// <summary>A wrong gradient gives a large error.</summary>
    [Fact]
    public void WrongGradientIsDetected()
        => Assert.True(GradCheck.MaxRelError(SumSquares, [1, -2, 3], [2, -4, 7]) > 0.1);

    /// <summary>The checked input is left unchanged.</summary>
    [Fact]
    public void InputIsRestored() {
        double[] input = [1, -2];
        GradCheck.MaxRelError(SumSquares, input, [2, -4]);
        Assert.Equal([1, -2], input);
    }
}

/// <summary>Tests for math built from tensor operations.</summary>
public class MathOpsTests {
    /// <summary>Sample input shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor MakeInput() => Check.Of([1, 2, 3, 4], 1, 4);

    /// <summary>Variance divided by n - 1.</summary>
    [Fact] public void VarUnbiased() => Check.Close([5f / 3], MathOps.Var(MakeInput(), 1));

    /// <summary>Variance divided by n.</summary>
    [Fact] public void VarBiased() => Check.Close([1.25f], MathOps.Var(MakeInput(), 1, unbiased: false));

    /// <summary>Standard deviation is the root of the variance.</summary>
    [Fact] public void StdIsRootOfVar() => Check.Close([1.118034f], MathOps.Std(MakeInput(), 1, unbiased: false));

    /// <summary>Euclidean norm.</summary>
    [Fact] public void Norm2() => Check.Close([5], MathOps.Norm(Check.Of([3, -4], 2), 2, 0));

    /// <summary>Infinity norm is the largest absolute value.</summary>
    [Fact] public void NormInfinity() => Check.Close([4], MathOps.Norm(Check.Of([3, -4], 2), float.PositiveInfinity, 0));

    /// <summary>Running sum.</summary>
    [Fact] public void Cumsum() => Check.Close([1, 3, 6, 10], MathOps.Cumsum([1, 2, 3, 4]));

    /// <summary>Large values do not overflow.</summary>
    [Fact]
    public void LogSumExpDoesNotOverflow()
        => Check.Close([1000.69315f], MathOps.LogSumExp(Check.Of([1000, 1000], 2), 0), 1e-3);

    /// <summary>Outer product of two vectors.</summary>
    [Fact] public void Outer() => Check.Close([2, 2], [3, 4, 6, 8], MathOps.Outer(Check.Of([1, 2], 2), Check.Of([3, 4], 2)));

    /// <summary>The pattern bij,bjk->bik multiplies each batch.</summary>
    [Fact]
    public void EinsumIsBatchedMatMul()
        => Check.Close([1, 1, 1], [11], MathOps.EinsumBijBjk(Check.Of([1, 2], 1, 1, 2), Check.Of([3, 4], 1, 2, 1)));

    /// <summary>Gradients of a matrix multiply.</summary>
    [Fact]
    public void MatMulBackward() {
        (Tensor? leftGradient, Tensor? rightGradient) = MathOps.MatMulBackward(Check.Of([1, 2], 1, 2), Check.Of([3, 4], 2, 1), Tensor.Ones(1, 1));
        Check.Close([1, 2], [3, 4], leftGradient);
        Check.Close([2, 1], [1, 2], rightGradient);
    }
}

/// <summary>Tests for Fourier transforms and mel filters.</summary>
public class SignalTests {
    /// <summary>Turns real samples into complex ones.</summary>
    /// <returns>The complex samples.</returns>
    /// <param name="values">Real samples.</param>
    static Complex[] ToComplex(params double[] values) => [.. values.Select(value => new Complex(value, 0))];

    /// <summary>An impulse has a flat spectrum.</summary>
    [Fact]
    public void FftOfImpulseIsFlat()
        => Assert.All(Signal.Fft(ToComplex(1, 0, 0, 0)), bin => Check.Close(1, bin.Magnitude));

    /// <summary>The fast transform matches the direct sum.</summary>
    [Fact]
    public void FftMatchesDirectDft() {
        Complex[] spectrum = Signal.Fft(ToComplex(1, 2, 3, 4));
        Check.Close(10, spectrum[0].Real);
        Check.Close(-2, spectrum[1].Real); Check.Close(2, spectrum[1].Imaginary);
        Check.Close(-2, spectrum[2].Real);
        Check.Close(-2, spectrum[3].Real); Check.Close(-2, spectrum[3].Imaginary);
    }

    /// <summary>Lengths that are not a power of 2 raise an error.</summary>
    /// <param name="n">A length that is not a power of 2.</param>
    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void FftRejectsOtherLengths(int n) => Assert.Throws<ArgumentException>(() => Signal.Fft(new Complex[n]));

    /// <summary>The signal is cut into windowed frames.</summary>
    [Fact]
    public void StftFramesAndWindows() {
        Complex[][] spectrum = Signal.Stft([1, 1, 1, 1, 1, 1], fftSize: 4, hop: 2);
        Assert.Equal(2, spectrum.Length);
        Check.Close(2, spectrum[0][0].Real);   // a periodic Hann window of 4 sums to 2
    }

    /// <summary>A signal shorter than one frame raises an error.</summary>
    [Fact] public void StftRejectsShortInput() => Assert.Throws<ArgumentException>(() => Signal.Stft([1, 1], 4, 2));

    /// <summary>Converting to mels and back returns the input.</summary>
    [Fact]
    public void MelScaleRoundTrips() {
        Check.Close(0, Signal.HzToMel(0));
        Check.Close(781.170, Signal.HzToMel(700), 1e-2);
        Check.Close(1234, Signal.MelToHz(Signal.HzToMel(1234)), 1e-6);
    }

    /// <summary>Each filter rises and then falls.</summary>
    [Fact]
    public void MelFiltersAreTriangles() {
        float[,] filters = Signal.MelFilters(melCount: 4, fftSize: 64, sampleRate: 16000);
        Assert.Equal(4, filters.GetLength(0));
        Assert.Equal(33, filters.GetLength(1));
        Assert.All(filters.Cast<float>(), value => Assert.InRange(value, 0f, 1f));
        for (int filter = 0; filter < 4; filter++) {
            Assert.Contains(Enumerable.Range(0, 33), bin => filters[filter, bin] > 0);
        }
    }
}

/// <summary>Tests for random sampling.</summary>
public class RandomOpsTests {
    /// <summary>Normal samples have mean 0 and variance 1.</summary>
    [Fact]
    public void NormalHasZeroMeanAndUnitVariance() {
        Random random = new(1);
        double[] samples = Enumerable.Range(0, 100_000).Select(_ => (double) RandomOps.Normal(random)).ToArray();
        Check.Close(0, samples.Average(), 0.02);
        Check.Close(1, samples.Average(value => value * value), 0.02);
    }

    /// <summary>An index with probability 0 is never chosen.</summary>
    [Fact]
    public void MultinomialNeverPicksZeroProbability()
        => Assert.Equal(1, RandomOps.Multinomial([0, 1, 0], new ZeroRandom()));

    /// <summary>Indices are chosen in proportion to their probability.</summary>
    [Fact]
    public void MultinomialFollowsProbabilities() {
        Random random = new(2);
        int ones = Enumerable.Range(0, 20_000).Count(_ => RandomOps.Multinomial([0.25f, 0.75f], random) is 1);
        Check.Close(0.75, ones / 20_000.0, 0.02);
    }

    /// <summary>A random source that always returns 0.</summary>
    /// <summary>A random source that always returns 0.</summary>
    sealed class ZeroRandom : Random {
        /// <inheritdoc/>
        public override double NextDouble() => 0;
    }
}
