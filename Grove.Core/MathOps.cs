namespace Grove.Core;

/// <summary>Math built from tensor operations.</summary>
/// <remarks>Use it for the spread of columns, the length of vectors, and sums of exponentials that would overflow otherwise.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="MathOps" /></example>
public static class MathOps {
    /// <summary>Variance along one dimension.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="unbiased">Divide by n - 1 instead of n.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The variance along the dimension.</returns>
    public static Tensor Var(Tensor input, int dim, bool unbiased = true, bool keepDim = false) {
        Tensor mean = input.Mean(dim, keepDim: true);
        Tensor sumOfSquares = (input - mean).Square().Sum(dim, keepDim);
        return sumOfSquares / (input.Size(dim) - (unbiased ? 1 : 0));
    }

    /// <summary>Standard deviation along one dimension.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="unbiased">Divide by n - 1 instead of n.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The standard deviation along the dimension.</returns>
    public static Tensor Std(Tensor input, int dim, bool unbiased = true, bool keepDim = false)
        => Var(input, dim, unbiased, keepDim).Sqrt();

    /// <summary>Vector norm along one dimension.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="order">Which norm: 1, 2 and so on, or positive infinity for the largest absolute value.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The norm along the dimension.</returns>
    public static Tensor Norm(Tensor input, float order, int dim, bool keepDim = false) =>
        float.IsPositiveInfinity(order) ? input.Abs().Max(dim, keepDim)
                                        : input.Abs().Pow(order).Sum(dim, keepDim).Pow(1f / order);

    /// <summary>Running sum of a list of numbers.</summary>
    /// <param name="values">Numbers to add up.</param>
    /// <returns>A new array where each element is the sum of all values up to it.</returns>
    public static float[] Cumsum(ReadOnlySpan<float> values) {
        float[] sums = new float[values.Length];
        float runningSum = 0;
        for (int i = 0; i < values.Length; i++) { runningSum += values[i]; sums[i] = runningSum; }
        return sums;
    }

    /// <summary>Subtracting the max keeps exp from overflowing.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>log(sum(exp(input))) along the dimension.</returns>
    public static Tensor LogSumExp(Tensor input, int dim, bool keepDim = false) {
        Tensor max = input.Max(dim, keepDim: true).Detach();
        Tensor result = (input - max).Exp().Sum(dim, keepDim: true).Log() + max;
        return keepDim ? result : result.Squeeze(dim);
    }

    /// <summary>Outer product of two vectors.</summary>
    /// <param name="left">First vector.</param>
    /// <param name="right">Second vector.</param>
    /// <returns>A matrix with one row per element of the first vector.</returns>
    public static Tensor Outer(Tensor left, Tensor right) => left.Unsqueeze(1) * right.Unsqueeze(0);

    /// <summary>The einsum pattern "bij,bjk->bik" is batched matmul.</summary>
    /// <param name="left">Tensor indexed [b, i, j].</param>
    /// <param name="right">Tensor indexed [b, j, k].</param>
    /// <returns>Tensor indexed [b, i, k].</returns>
    public static Tensor EinsumBijBjk(Tensor left, Tensor right) => left.MatMul(right);

    /// <summary>Gradients of a matrix multiply with respect to both inputs.</summary>
    /// <param name="left">Left input of the multiply.</param>
    /// <param name="right">Right input of the multiply.</param>
    /// <param name="outputGradient">Gradient of the loss with respect to the product.</param>
    /// <returns>The gradients of the left and right inputs.</returns>
    public static (Tensor LeftGradient, Tensor RightGradient) MatMulBackward(Tensor left, Tensor right, Tensor outputGradient)
        => (outputGradient.MatMul(right.T), left.T.MatMul(outputGradient));
}
