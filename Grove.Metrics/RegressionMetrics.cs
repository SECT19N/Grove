using Grove.Core;
using Grove.Nn;

namespace Grove.Metrics;

/// <summary>MAE and MSE are the same as the losses.</summary>
public static class RegressionMetrics {
    public static float Rmse(Tensor prediction, Tensor target) => MathF.Sqrt(Losses.Mse(prediction, target).Item());

    public static float R2(Tensor prediction, Tensor target)
        => 1f - ((target - prediction).Square().Sum() / (target - target.Mean()).Square().Sum()).Item();
}
