using Grove.Core;

namespace Grove.Diagnostics;

/// <summary>How much each pixel of an image mattered to a model. <see cref="Heatmaps"/> makes it.</summary>
/// <param name="Values">One number per pixel, [height, width]. Larger numbers mattered more. Numbers below zero spoke against the answer. Compare them only within one map.</param>
/// <param name="Score">The score that was explained, or null for <see cref="Heatmaps.AttentionRollout(Grove.Nn.Module, Tensor)"/>, which explains none.</param>
/// <param name="ClassId">The class that was explained, or null if it was no class.</param>
public sealed record Heatmap(Tensor Values, float? Score = null, int? ClassId = null) {
    /// <summary>From dark purple over red to light yellow. The brightness rises all the way, so it can be read without seeing colors.</summary>
    static readonly float[][] Colors = [[0.15f, 0.04f, 0.35f], [0.47f, 0.11f, 0.43f], [0.80f, 0.25f, 0.27f], [0.98f, 0.55f, 0.04f], [0.99f, 1.00f, 0.64f]];

    /// <summary>Draws the map over its image. Parts that did not matter, or spoke against the answer, show the plain image.</summary>
    /// <param name="image">The image, [channels, height, width] or with a batch of 1. It has 1 or 3 channels with values from 0 to 1.</param>
    /// <param name="strength">How much the colors cover the image, from 0 to 1.</param>
    /// <returns>A color image shaped [3, height, width], ready for ImageFile.WritePng.</returns>
    public Tensor Over(Tensor image, float strength = 0.7f) {
        ArgumentOutOfRangeException.ThrowIfNegative(strength);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(strength, 1);
        image = Heatmaps.OneImage(image);
        int channels = image.Size(1), height = image.Size(2), width = image.Size(3), pixels = height * width;
        if (channels is not (1 or 3)) {
            throw new ArgumentException($"The image needs 1 or 3 channels, not {channels}.", nameof(image));
        }
        float[] shares = Shares(Heatmaps.Resize(Values, height, width).ToArray()), colors = image.ToArray(), result = new float[3 * pixels];
        for (int pixel = 0; pixel < pixels; pixel++) {
            float place = shares[pixel] * (Colors.Length - 1), cover = strength * MathF.Sqrt(shares[pixel]);
            int before = Math.Min((int) place, Colors.Length - 2);
            for (int channel = 0; channel < 3; channel++) {
                float color = Colors[before][channel] + (place - before) * (Colors[before + 1][channel] - Colors[before][channel]);
                float own = Math.Clamp(colors[(channels is 1 ? 0 : channel) * pixels + pixel], 0, 1);
                result[channel * pixels + pixel] = own + cover * (color - own);
            }
        }
        return Tensor.FromArray(result, 3, height, width);
    }

    /// <summary>Stretches the numbers to 0..1. A few extreme pixels must not hide the rest, so the scale ends a little below the largest number.</summary>
    static float[] Shares(float[] values) {
        const double Top = 0.995;
        values = Array.ConvertAll(values, value => Math.Max(value, 0));
        float[] sorted = [.. values.Order()];
        float low = sorted[0], high = sorted[(int) (Top * (sorted.Length - 1))];
        high = high > low ? high : sorted[^1];
        // Nearly equal numbers differ only by rounding.
        return high - low <= 1e-5f * high ? new float[values.Length] : Array.ConvertAll(values, value => Math.Clamp((value - low) / (high - low), 0, 1));
    }
}
