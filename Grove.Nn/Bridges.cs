using Grove.Core;

namespace Grove.Nn;

public static class Bridges {
    /// <summary>[batch, channels, height, width] to [batch, patchCount, channels * patchSize * patchSize].</summary>
    public static Tensor Patchify(Tensor images, int patchSize) {
        int batch = images.Size(0), channels = images.Size(1), height = images.Size(2), width = images.Size(3);
        int rows = height / patchSize, columns = width / patchSize;
        return images.Reshape(batch, channels, rows, patchSize, columns, patchSize)
                     .Permute(0, 2, 4, 1, 3, 5)                  // [batch, rows, columns, channels, patchSize, patchSize]
                     .Reshape(batch, rows * columns, channels * patchSize * patchSize);
    }

    public static Tensor Unpatchify(Tensor patches, int channels, int height, int width, int patchSize) {
        int batch = patches.Size(0);
        return patches.Reshape(batch, height / patchSize, width / patchSize, channels, patchSize, patchSize)
                      .Permute(0, 3, 1, 4, 2, 5)                 // [batch, channels, rows, patchSize, columns, patchSize]
                      .Reshape(batch, channels, height, width);
    }

    public static Tensor ToSequence(Tensor images) => images.Reshape(images.Size(0), images.Size(1), -1).Transpose(1, 2);

    public static Tensor ToImage(Tensor sequence, int height, int width)
        => sequence.Transpose(1, 2).Reshape(sequence.Size(0), sequence.Size(2), height, width);

    /// <summary>A masked mean, so padding does not count. input [batch, time, features], mask [batch, time] of 0 and 1.</summary>
    public static Tensor MaskedMeanOverTime(Tensor input, Tensor mask) {
        var expandedMask = mask.Unsqueeze(-1);
        return (input * expandedMask).Sum(1) / expandedMask.Sum(1).Clamp(1, float.PositiveInfinity);
    }

    public static Tensor Fuse(Tensor first, Tensor second, Tensor weights) => Tensor.Cat(-1, first, second).MatMul(weights);
}
