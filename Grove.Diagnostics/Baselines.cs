using Grove.Core;

namespace Grove.Diagnostics;

/// <summary>Empty images for <c>Heatmaps.IntegratedGradients</c>. Pixels that are the same in the image and the baseline count nothing, so black is a bad choice if black parts matter.</summary>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Baselines" /></example>
public static class Baselines {
    /// <summary>The image without its details.</summary>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="radius">Strength of the blur in pixels, or null for a tenth of the shorter side.</param>
    /// <returns>An image of the same size with a batch of 1.</returns>
    public static Tensor Blurred(Tensor image, float? radius = null) {
        image = Heatmaps.OneImage(image);
        float width = radius ?? Math.Max(1, Math.Min(image.Size(2), image.Size(3)) / 10f);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width, nameof(radius));
        int[] shape = image.Shape;
        return Tensor.FromArray(Smooth(Smooth(image.ToArray(), shape[3], 1, width), shape[2], shape[3], width), shape);
    }

    /// <summary>Random colors. Take the mean of the maps of several, because each one leaves traces.</summary>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="random">Chooses the colors.</param>
    /// <returns>An image of the same size with a batch of 1 and values from 0 to 1.</returns>
    public static Tensor Noise(Tensor image, Random random) {
        int[] shape = Heatmaps.OneImage(image).Shape;
        return Tensor.FromArray([.. Enumerable.Range(0, shape[1] * shape[2] * shape[3]).Select(_ => random.NextSingle())], shape);
    }

    /// <summary>Gaussian blur along one direction. The edge is repeated.</summary>
    static float[] Smooth(float[] values, int length, int stride, float width) {
        int reach = (int) MathF.Ceiling(3 * width);
        float[] weights = [.. Enumerable.Range(-reach, 2 * reach + 1).Select(step => MathF.Exp(-step * step / (2 * width * width)))], result = new float[values.Length];
        float sum = weights.Sum();
        Parallel.For(0, values.Length / length, line => {
            int start = line / stride * stride * length + line % stride;
            for (int i = 0; i < length; i++) {
                float total = 0;
                for (int step = -reach; step <= reach; step++) {
                    total += weights[step + reach] * values[start + Math.Clamp(i + step, 0, length - 1) * stride];
                }
                result[start + i * stride] = total / sum;
            }
        });
        return result;
    }
}
