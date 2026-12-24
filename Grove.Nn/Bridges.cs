using Grove.Core;

namespace Grove.Nn;

/// <summary>Reshaping between images, sequences and fused features.</summary>
public static class Bridges {
    /// <summary>[batch, channels, height, width] to [batch, patchCount, channels * patchSize * patchSize].</summary>
    /// <param name="images">Shape [batch, channels, height, width].</param>
    /// <param name="patchSize">Height and width of one square patch.</param>
    /// <returns>A sequence with one row per patch.</returns>
    public static Tensor Patchify(Tensor images, int patchSize) {
        int batch = images.Size(0), channels = images.Size(1), height = images.Size(2), width = images.Size(3);
        int rows = height / patchSize, columns = width / patchSize;
        return images.Reshape(batch, channels, rows, patchSize, columns, patchSize)
                     .Permute(0, 2, 4, 1, 3, 5)                  // [batch, rows, columns, channels, patchSize, patchSize]
                     .Reshape(batch, rows * columns, channels * patchSize * patchSize);
    }

    /// <summary>Puts patches back together into images.</summary>
    /// <param name="patches">Shape [batch, patchCount, patch values].</param>
    /// <param name="channels">Image channels.</param>
    /// <param name="height">Image height.</param>
    /// <param name="width">Image width.</param>
    /// <param name="patchSize">Height and width of one square patch.</param>
    /// <returns>The rebuilt image.</returns>
    public static Tensor Unpatchify(Tensor patches, int channels, int height, int width, int patchSize) {
        int batch = patches.Size(0);
        return patches.Reshape(batch, height / patchSize, width / patchSize, channels, patchSize, patchSize)
                      .Permute(0, 3, 1, 4, 2, 5)                 // [batch, channels, rows, patchSize, columns, patchSize]
                      .Reshape(batch, channels, height, width);
    }

    /// <summary>Turns images into a sequence of pixels.</summary>
    /// <param name="images">Shape [batch, channels, height, width].</param>
    /// <returns>The image as a sequence of positions.</returns>
    public static Tensor ToSequence(Tensor images) => images.Reshape(images.Size(0), images.Size(1), -1).Transpose(1, 2);

    /// <summary>Turns a sequence back into images.</summary>
    /// <param name="sequence">Shape [batch, height * width, channels].</param>
    /// <param name="height">Image height.</param>
    /// <param name="width">Image width.</param>
    /// <returns>The sequence as an image.</returns>
    public static Tensor ToImage(Tensor sequence, int height, int width)
        => sequence.Transpose(1, 2).Reshape(sequence.Size(0), sequence.Size(2), height, width);

    /// <summary>A masked mean, so padding does not count. input [batch, time, features], mask [batch, time] of 0 and 1.</summary>
    /// <param name="input">Shape [batch, time, features].</param>
    /// <param name="mask">1 for real steps, 0 for padding.</param>
    /// <returns>The average over the unmasked steps.</returns>
    public static Tensor MaskedMeanOverTime(Tensor input, Tensor mask) {
        Tensor expandedMask = mask.Unsqueeze(-1);
        return (input * expandedMask).Sum(1) / expandedMask.Sum(1).Clamp(1, float.PositiveInfinity);
    }

    /// <summary>Joins two tensors and projects them.</summary>
    /// <param name="first">First tensor.</param>
    /// <param name="second">Second tensor.</param>
    /// <param name="weights">Projection of the joined features.</param>
    /// <returns>The combined features.</returns>
    public static Tensor Fuse(Tensor first, Tensor second, Tensor weights) => Tensor.Cat(-1, first, second).MatMul(weights);
}
