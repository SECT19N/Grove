namespace Grove.Core;

public static class MathOps {
    public static Tensor Var(Tensor input, int dim, bool unbiased = true, bool keepDim = false) {
        var mean = input.Mean(dim, keepDim: true);
        var sumOfSquares = (input - mean).Square().Sum(dim, keepDim);
        return sumOfSquares / (input.Size(dim) - (unbiased ? 1 : 0));
    }

    public static Tensor Std(Tensor input, int dim, bool unbiased = true, bool keepDim = false)
        => Var(input, dim, unbiased, keepDim).Sqrt();

    public static Tensor Norm(Tensor input, float order, int dim, bool keepDim = false) =>
        float.IsPositiveInfinity(order) ? input.Abs().Max(dim, keepDim)
                                        : input.Abs().Pow(order).Sum(dim, keepDim).Pow(1f / order);

    public static float[] Cumsum(ReadOnlySpan<float> values) {
        var sums = new float[values.Length];
        float runningSum = 0;
        for (int i = 0; i < values.Length; i++) { runningSum += values[i]; sums[i] = runningSum; }
        return sums;
    }

    /// <summary>Subtracting the max keeps exp from overflowing.</summary>
    public static Tensor LogSumExp(Tensor input, int dim, bool keepDim = false) {
        var max = input.Max(dim, keepDim: true).Detach();
        var result = (input - max).Exp().Sum(dim, keepDim: true).Log() + max;
        return keepDim ? result : result.Squeeze(dim);
    }

    public static Tensor Outer(Tensor left, Tensor right) => left.Unsqueeze(1) * right.Unsqueeze(0);

    /// <summary>The einsum pattern "bij,bjk->bik" is batched matmul.</summary>
    public static Tensor EinsumBijBjk(Tensor left, Tensor right) => left.MatMul(right);

    public static (Tensor LeftGradient, Tensor RightGradient) MatMulBackward(Tensor left, Tensor right, Tensor outputGradient)
        => (outputGradient.MatMul(right.T), left.T.MatMul(outputGradient));
}
