using Grove.Core;

namespace Grove.Nn;

public static class Norms {
    /// <summary>input [batch, channels, height, width]; scale, shift, runningMean, runningVariance are [1, channels, 1, 1].</summary>
    public static Tensor BatchNorm2d(Tensor input, Tensor scale, Tensor shift, ref Tensor runningMean, ref Tensor runningVariance,
                                     bool training, float momentum = 0.1f, float epsilon = 1e-5f) {
        Tensor mean, variance;
        if (training) {
            mean = input.Mean(0, true).Mean(2, true).Mean(3, true);
            variance = (input - mean).Square().Mean(0, true).Mean(2, true).Mean(3, true);
            int count = input.Size(0) * input.Size(2) * input.Size(3);
            runningMean = (1 - momentum) * runningMean + momentum * mean.Detach();
            runningVariance = (1 - momentum) * runningVariance + momentum * variance.Detach() * ((float) count / (count - 1));
        } else { mean = runningMean; variance = runningVariance; }
        return scale * (input - mean) / (variance + epsilon).Sqrt() + shift;
    }

    /// <summary>Normalizes each token over its last dimension.</summary>
    public static Tensor LayerNorm(Tensor input, Tensor scale, Tensor shift, float epsilon = 1e-5f) {
        var mean = input.Mean(-1, keepDim: true);
        var variance = (input - mean).Square().Mean(-1, keepDim: true);
        return scale * (input - mean) / (variance + epsilon).Sqrt() + shift;
    }

    public static Tensor RmsNorm(Tensor input, Tensor scale, float epsilon = 1e-6f)
        => scale * input / (input.Square().Mean(-1, keepDim: true) + epsilon).Sqrt();

    /// <summary>scale, shift are [1, channels, 1, 1].</summary>
    public static Tensor GroupNorm(Tensor input, int groups, Tensor scale, Tensor shift, float epsilon = 1e-5f) {
        int batch = input.Size(0), channels = input.Size(1), height = input.Size(2), width = input.Size(3);
        var grouped = input.Reshape(batch, groups, -1);
        var mean = grouped.Mean(-1, keepDim: true);
        var variance = (grouped - mean).Square().Mean(-1, keepDim: true);
        var normalized = ((grouped - mean) / (variance + epsilon).Sqrt()).Reshape(batch, channels, height, width);
        return scale * normalized + shift;
    }

    public static Tensor InstanceNorm(Tensor input, Tensor scale, Tensor shift, float epsilon = 1e-5f)
        => GroupNorm(input, input.Size(1), scale, shift, epsilon);
}
