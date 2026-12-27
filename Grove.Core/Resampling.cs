namespace Grove.Core;

/// <summary>Changes the length of one dimension. Call it once per axis to resize an image.</summary>
public static class Resampling {
    /// <summary>Straight-line interpolation. Values sit at the middle of their cell.</summary>
    /// <param name="input">Tensor to resize.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="size">Wanted length.</param>
    /// <returns>The resized tensor.</returns>
    public static Tensor Linear(Tensor input, int dim, int size) {
        int oldSize = input.Size(dim), axis = dim < 0 ? dim + input.Rank : dim;
        if (size == oldSize) {
            return input;
        }
        float[] before = new float[size], after = new float[size], fraction = new float[size];
        for (int i = 0; i < size; i++) {
            double source = Math.Clamp((i + 0.5) * oldSize / size - 0.5, 0, oldSize - 1);
            before[i] = (int) source;
            after[i] = Math.Min(before[i] + 1, oldSize - 1);
            fraction[i] = (float) (source - before[i]);
        }
        int[] alongAxis = new int[input.Rank];
        Array.Fill(alongAxis, 1);
        alongAxis[axis] = size;
        Tensor weight = Tensor.FromArray(fraction, alongAxis);
        return input.IndexSelect(axis, Tensor.FromArray(before, size)) * (1f - weight) + input.IndexSelect(axis, Tensor.FromArray(after, size)) * weight;
    }

    /// <summary>Takes the closest old value for each new position.</summary>
    /// <param name="input">Tensor to resize.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="size">Wanted length.</param>
    /// <returns>The resized tensor.</returns>
    public static Tensor Nearest(Tensor input, int dim, int size) {
        int oldSize = input.Size(dim);
        float[] index = [.. Enumerable.Range(0, size).Select(i => (float) ((long) i * oldSize / size))];
        return size == oldSize ? input : input.IndexSelect(dim, Tensor.FromArray(index, size));
    }
}
