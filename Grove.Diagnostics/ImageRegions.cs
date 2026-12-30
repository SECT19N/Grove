using Grove.Core;

namespace Grove.Diagnostics;

/// <summary>Divides an image into regions of similar color (superpixels, by the SLIC method). Regions follow the edges of objects better than squares.</summary>
/// <param name="Ids">Number of the region of each pixel, row by row.</param>
/// <param name="Count">Number of regions.</param>
public sealed record ImageRegions(int[] Ids, int Count) {
    /// <summary>Divides an image.</summary>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="count">About how many regions to make. The real number can be a little different.</param>
    /// <param name="compactness">How much places count against colors. Higher values give rounder regions.</param>
    /// <returns>The regions.</returns>
    public static ImageRegions Of(Tensor image, int count = 40, float compactness = 0.2f) {
        const int Rounds = 6;
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        image = Heatmaps.OneImage(image);
        int channels = image.Size(1), height = image.Size(2), width = image.Size(3), pixels = height * width;
        float[] values = image.ToArray();
        float side = MathF.Max(1, MathF.Sqrt((float) pixels / count));
        int rows = Math.Max(1, (int) MathF.Round(height / side)), columns = Math.Max(1, (int) MathF.Round(width / side));
        rows = Math.Min(rows, height);
        columns = Math.Min(columns, width);
        // Each center is a row, a column and a color. It starts in the middle of its square.
        float[][] centers = [.. Enumerable.Range(0, rows * columns).Select(id => {
            float y = (id / columns + 0.5f) * height / rows - 0.5f, x = (id % columns + 0.5f) * width / columns - 0.5f;
            int pixel = (int) MathF.Round(y) * width + (int) MathF.Round(x);
            return (float[]) [y, x, .. Enumerable.Range(0, channels).Select(channel => values[channel * pixels + pixel])];
        })];
        int[] ids = new int[pixels];
        float place = compactness * compactness / (side * side);
        for (int round = 0; round < Rounds; round++) {
            Parallel.For(0, pixels, pixel => {
                int y = pixel / width, x = pixel % width, row = y * rows / height, column = x * columns / width;
                float least = float.PositiveInfinity;
                for (int near = Math.Max(0, row - 1); near <= Math.Min(rows - 1, row + 1); near++) {
                    for (int beside = Math.Max(0, column - 1); beside <= Math.Min(columns - 1, column + 1); beside++) {
                        float[] center = centers[near * columns + beside];
                        float distance = place * ((y - center[0]) * (y - center[0]) + (x - center[1]) * (x - center[1]));
                        for (int channel = 0; channel < channels; channel++) {
                            float difference = values[channel * pixels + pixel] - center[channel + 2];
                            distance += difference * difference;
                        }
                        if (distance < least) {
                            (least, ids[pixel]) = (distance, near * columns + beside);
                        }
                    }
                }
            });
            float[][] sums = [.. centers.Select(center => new float[center.Length])];
            int[] sizes = new int[centers.Length];
            for (int pixel = 0; pixel < pixels; pixel++) {
                float[] sum = sums[ids[pixel]];
                sum[0] += pixel / width;
                sum[1] += pixel % width;
                for (int channel = 0; channel < channels; channel++) {
                    sum[channel + 2] += values[channel * pixels + pixel];
                }
                sizes[ids[pixel]]++;
            }
            for (int id = 0; id < centers.Length; id++) {
                if (sizes[id] > 0) {
                    centers[id] = Array.ConvertAll(sums[id], sum => sum / sizes[id]);
                }
            }
        }
        // Regions that lost all their pixels are left out.
        int[] kept = [.. ids.Distinct().Order()];
        return new ImageRegions(Array.ConvertAll(ids, id => Array.BinarySearch(kept, id)), kept.Length);
    }
}
