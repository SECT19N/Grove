using Grove.Core;

namespace Grove.Data;

/// <summary>Image preprocessing and augmentation.</summary>
public static class ImageTransforms {
    /// <summary>Subtracts the mean and divides by the standard deviation.</summary>
    /// <param name="image">Image to normalize.</param>
    /// <param name="mean">Mean per channel.</param>
    /// <param name="standardDeviation">Standard deviation per channel.</param>
    /// <returns>The normalized image.</returns>
    public static Tensor Normalize(Tensor image, Tensor mean, Tensor standardDeviation) => (image - mean) / standardDeviation;

    /// <summary>Multiplies pixel values and keeps them between 0 and 1.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="factor">Above 1 brightens, below 1 darkens.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Brightness(Tensor image, float factor) => (image * factor).Clamp(0, 1);

    /// <summary>Stretches pixel values around their mean.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="factor">Above 1 adds contrast, below 1 removes it.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Contrast(Tensor image, float factor) {
        Tensor mean = image.Mean();
        return ((image - mean) * factor + mean).Clamp(0, 1);
    }

    /// <summary>Adds Gaussian noise.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="strength">Standard deviation of the noise.</param>
    /// <returns>The noisy image.</returns>
    public static Tensor AddNoise(Tensor image, float strength) => image + strength * Tensor.Randn(image.Shape);

    /// <summary>Brightness of each pixel as the eye sees it.</summary>
    /// <param name="image">Color image, [3, height, width].</param>
    /// <returns>Gray image, [1, height, width].</returns>
    public static Tensor Grayscale(Tensor image) => (NeedColor(image) * Tensor.FromArray([0.299f, 0.587f, 0.114f], 3, 1, 1)).Sum(0, keepDim: true);

    /// <summary>Makes colors stronger or weaker.</summary>
    /// <param name="image">Color image to change.</param>
    /// <param name="factor">0 gives gray and values above 1 add color.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Saturation(Tensor image, float factor) {
        Tensor gray = Grayscale(image);
        return (gray + (image - gray) * factor).Clamp(0, 1);
    }

    /// <summary>Turns the color wheel.</summary>
    /// <param name="image">Color image to change.</param>
    /// <param name="turn">Part of a full turn, from -0.5 to 0.5.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Hue(Tensor image, float turn) {
        float[] values = NeedColor(image).ToArray();
        int area = values.Length / 3;
        for (int i = 0; i < area; i++) {
            float red = values[i], green = values[area + i], blue = values[2 * area + i];
            float largest = MathF.Max(red, MathF.Max(green, blue)), range = largest - MathF.Min(red, MathF.Min(green, blue));
            if (range is 0) {
                continue;                                        // gray has no hue
            }
            float hue = largest == red ? (green - blue) / range : largest == green ? 2 + (blue - red) / range : 4 + (red - green) / range;
            hue += 6 * turn;
            for (int channel = 0; channel < 3; channel++) {
                float place = (hue + (channel is 0 ? 0 : channel is 1 ? 4 : 2)) % 6;       // distance around the wheel from this color
                place = MathF.Abs(place < 0 ? place + 6 : place);
                float share = Math.Clamp(MathF.Abs(place - 3) - 1, 0, 1);
                values[channel * area + i] = largest - range * (1 - share);
            }
        }
        return Tensor.FromArray(values, image.Shape);
    }

    /// <summary>Raises pixel values to a power.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="gamma">Below 1 lifts dark areas, above 1 darkens them.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Gamma(Tensor image, float gamma) => image.Clamp(0, 1).Pow(gamma);

    /// <summary>Gaussian blur.</summary>
    /// <param name="image">Image shaped [channels, height, width].</param>
    /// <param name="radius">Standard deviation in pixels.</param>
    /// <returns>The blurred image.</returns>
    public static Tensor Blur(Tensor image, float radius)
        => BlurWeights(image.Size(1), radius).MatMul(image).MatMul(BlurWeights(image.Size(2), radius).T);

    /// <summary>Sharpens, or softens with a negative amount.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="amount">0 changes nothing.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Sharpen(Tensor image, float amount) => (image + amount * (image - Blur(image, 1))).Clamp(0, 1);

    /// <summary>Inverts all pixels at or above a limit.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="limit">From 0 for all pixels to 1 for only the brightest.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Solarize(Tensor image, float limit) => Tensor.Where(image.Ge(limit), 1f - image, image);

    /// <summary>Keeps fewer brightness steps.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="bits">Bits per channel, from 1 to 8.</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Posterize(Tensor image, int bits) {
        float step = 1 << (8 - bits);
        return ((image.Clamp(0, 1) * 255f).Round() / step).Floor() * step / 255f;
    }

    /// <summary>Spreads the brightness values of each channel evenly.</summary>
    /// <param name="image">Image shaped [channels, height, width].</param>
    /// <returns>The adjusted image.</returns>
    public static Tensor Equalize(Tensor image) {
        int channels = image.Size(0);
        float[] values = image.ToArray();
        int area = values.Length / channels;
        for (int channel = 0; channel < channels; channel++) {
            Span<float> pixels = values.AsSpan(channel * area, area);
            int[] below = new int[257];
            foreach (float pixel in pixels) {
                below[Level(pixel) + 1]++;
            }
            for (int level = 1; level <= 256; level++) {
                below[level] += below[level - 1];
            }
            int darkest = below.First(count => count > 0);         // pixels at the lowest level map to 0
            if (darkest == area) {
                continue;                                         // a single brightness cannot be spread
            }
            for (int i = 0; i < area; i++) {
                pixels[i] = (float) (below[Level(pixels[i]) + 1] - darkest) / (area - darkest);
            }
        }
        return Tensor.FromArray(values, image.Shape);
    }

    /// <summary>Sets a rectangle to one value. Parts outside the image are ignored.</summary>
    /// <param name="image">Image shaped [channels, height, width].</param>
    /// <param name="top">First row.</param>
    /// <param name="left">First column.</param>
    /// <param name="height">Number of rows.</param>
    /// <param name="width">Number of columns.</param>
    /// <param name="value">New value.</param>
    /// <returns>The changed image.</returns>
    public static Tensor Erase(Tensor image, int top, int left, int height, int width, float value = 0)
        => image.MaskedFill(BatchMixing.Inside(image.Size(1), top, top + height).Unsqueeze(1) * BatchMixing.Inside(image.Size(2), left, left + width), value);

    /// <summary>Moves every pixel by its own amount. Places outside the image use the closest edge pixel.</summary>
    /// <param name="image">Image shaped [channels, height, width].</param>
    /// <param name="field">Where each new pixel comes from, relative to itself: moves along x and y, [2, height, width].</param>
    /// <param name="nearest">Copy the closest pixel instead of blending. Use it for masks.</param>
    /// <returns>The moved image.</returns>
    public static Tensor Displace(Tensor image, Tensor field, bool nearest) {
        int channels = image.Size(0), height = image.Size(1), width = image.Size(2), area = height * width;
        float[] source = image.ToArray(), moves = field.ToArray(), output = new float[source.Length];
        for (int i = 0; i < area; i++) {
            float x = Math.Clamp(i % width + moves[i], 0, width - 1), y = Math.Clamp(i / width + moves[area + i], 0, height - 1);
            if (nearest) {
                (x, y) = (MathF.Round(x), MathF.Round(y));
            }
            int left = (int) x, top = (int) y, right = Math.Min(left + 1, width - 1), bottom = Math.Min(top + 1, height - 1);
            float alongX = x - left, alongY = y - top;
            for (int offset = 0; offset < channels * area; offset += area) {
                float upper = source[offset + top * width + left] * (1 - alongX) + source[offset + top * width + right] * alongX;
                float lower = source[offset + bottom * width + left] * (1 - alongX) + source[offset + bottom * width + right] * alongX;
                output[offset + i] = upper * (1 - alongY) + lower * alongY;
            }
        }
        return Tensor.FromArray(output, image.Shape);
    }

    static int Level(float pixel) => (int) MathF.Round(Math.Clamp(pixel, 0, 1) * 255);

    static Tensor BlurWeights(int size, float radius) {
        Tensor distance = Tensor.Arange(size).Unsqueeze(1) - Tensor.Arange(size);
        Tensor weights = (distance.Square() / (-2f * radius * radius)).Exp();
        return weights / weights.Sum(1, keepDim: true);
    }

    static Tensor NeedColor(Tensor image) => image.Size(0) is 3 ? image : throw new ArgumentException("This needs an image with 3 channels.", nameof(image));
}
