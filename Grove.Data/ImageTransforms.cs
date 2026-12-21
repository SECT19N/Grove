using Grove.Core;

namespace Grove.Data;

public static class ImageTransforms {
    /// <summary>mean, standardDeviation are [channels, 1, 1].</summary>
    public static Tensor Normalize(Tensor image, Tensor mean, Tensor standardDeviation) => (image - mean) / standardDeviation;

    public static Tensor Brightness(Tensor image, float factor) => (image * factor).Clamp(0, 1);

    public static Tensor Contrast(Tensor image, float factor) {
        var mean = image.Mean();
        return ((image - mean) * factor + mean).Clamp(0, 1);
    }

    public static Tensor AddNoise(Tensor image, float strength) => image + strength * Tensor.Randn(image.Shape);
}
