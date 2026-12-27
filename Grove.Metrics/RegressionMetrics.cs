using Grove.Core;
using Grove.Nn;

namespace Grove.Metrics;

/// <summary>MAE and MSE are the same as the losses.</summary>
/// <remarks>Use it for tensors that you already have. While training, use <see cref="MeanAbsoluteError"/> or <see cref="ExplainedVariance"/>. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="RegressionMetrics" /></example>
public static class RegressionMetrics {
    /// <summary>Root mean squared error.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">The true values.</param>
    /// <returns>Root mean squared error.</returns>
    public static float Rmse(Tensor prediction, Tensor target) => MathF.Sqrt(Losses.Mse(prediction, target).Item());

    /// <summary>Share of the variance that the predictions explain.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">The true values.</param>
    /// <returns>Coefficient of determination.</returns>
    public static float R2(Tensor prediction, Tensor target)
        => 1f - ((target - prediction).Square().Sum() / (target - target.Mean()).Square().Sum()).Item();

    /// <summary>Mean absolute error.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">The true values.</param>
    /// <returns>Mean absolute error.</returns>
    public static float Mae(Tensor prediction, Tensor target) => (prediction - target).Abs().Mean().Item();

    /// <summary>Mean error relative to the true value. Avoid it when true values can be close to 0.</summary>
    /// <param name="prediction">Model output.</param>
    /// <param name="target">The true values.</param>
    /// <returns>0.1 means 10 percent off on average.</returns>
    public static float Mape(Tensor prediction, Tensor target) => ((prediction - target) / target).Abs().Mean().Item();
}
