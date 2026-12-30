using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

/// <summary>What a covered part of an image shows.</summary>
public enum Cover {
    /// <summary>The mean color of the image. It hides everything, but its edges are new to the model.</summary>
    MeanColor,

    /// <summary>The image without its details. It adds no edges, but large shapes and colors stay visible.</summary>
    Blur
}

// Methods that cover parts of the image. They need no gradients and work with every model.
public static partial class Heatmaps {
    /// <summary>Covers the image with many random soft masks and compares the scores (RISE). The map is smoother than that of <c>Occlusion</c>, but it needs one run per mask.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="masks">Number of masks. With few, the map is noisy.</param>
    /// <param name="cells">Cells of a mask along each side. More show smaller things and need more masks.</param>
    /// <param name="cover">What the covered parts show.</param>
    /// <param name="random">Chooses the masks, or null for the same masks every time.</param>
    /// <returns>The map. Numbers below zero mean that the score is lower when the place is visible.</returns>
    public static Heatmap Rise(Module model, Tensor image, int? classId = null, int masks = 500, int cells = 7, Cover cover = Cover.MeanColor, Random? random = null)
        => ForClass(model, classId, score => Rise(model, image, score, masks, cells, cover, random));

    /// <summary>Covers the image with many random soft masks and compares any score (RISE).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="masks">Number of masks. With few, the map is noisy.</param>
    /// <param name="cells">Cells of a mask along each side.</param>
    /// <param name="cover">What the covered parts show.</param>
    /// <param name="random">Chooses the masks, or null for the same masks every time.</param>
    /// <returns>The map. Numbers below zero mean that the score is lower when the place is visible.</returns>
    public static Heatmap Rise(Module model, Tensor image, Func<Tensor, Tensor> score, int masks = 500, int cells = 7, Cover cover = Cover.MeanColor, Random? random = null) {
        ArgumentOutOfRangeException.ThrowIfLessThan(masks, 2);
        ArgumentOutOfRangeException.ThrowIfLessThan(cells, 1);
        image = OneImage(image);
        random ??= new Random(0);
        int height = image.Size(2), width = image.Size(3), cellHeight = (height + cells - 1) / cells, cellWidth = (width + cells - 1) / cells;
        return Evaluate(model, () => {
            using IDisposable pause = Autograd.NoGrad();
            float real = Measure(score, image);
            Tensor hidden = Hidden(image, cover), difference = image - hidden;
            Tensor sum = Tensor.Zeros(height, width), weighted = Tensor.Zeros(height, width);
            double total = 0;
            for (int mask = 0; mask < masks; mask++) {
                // One cell more than needed, so that the grid can be moved by a part of a cell.
                float[] grid = [.. Enumerable.Range(0, (cells + 1) * (cells + 1)).Select(_ => (float) random.Next(2))];
                int top = random.Next(cellHeight), left = random.Next(cellWidth);
                Tensor visible = Resize(Tensor.FromArray(grid, cells + 1, cells + 1), (cells + 1) * cellHeight, (cells + 1) * cellWidth).Slice(0, top, top + height).Slice(1, left, left + width);
                float value = Measure(score, hidden + difference * visible) - real;
                sum = sum + visible;
                weighted = weighted + visible * value;
                total += value;
            }
            // Without the mean score, every place would get the same large number on top.
            return new Heatmap((weighted - sum * (float) (total / masks)) / (masks / 4f), real);
        });
    }

    /// <summary>Covers random sets of regions and fits a simple sum to the scores (LIME). The regions follow the edges in the image.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="samples">Number of runs. Use several times the number of regions.</param>
    /// <param name="regions">The regions, or null for about 40 from <see cref="ImageRegions"/>.</param>
    /// <param name="cover">What the covered parts show.</param>
    /// <param name="random">Chooses the sets, or null for the same sets every time.</param>
    /// <returns>The map. Each region has the number of points it adds to the score.</returns>
    public static Heatmap Lime(Module model, Tensor image, int? classId = null, int samples = 200, ImageRegions? regions = null, Cover cover = Cover.MeanColor, Random? random = null)
        => ForClass(model, classId, score => Lime(model, image, score, samples, regions, cover, random));

    /// <summary>Covers random sets of regions and fits a simple sum to any score (LIME).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="samples">Number of runs. Use several times the number of regions.</param>
    /// <param name="regions">The regions, or null for about 40 from <see cref="ImageRegions"/>.</param>
    /// <param name="cover">What the covered parts show.</param>
    /// <param name="random">Chooses the sets, or null for the same sets every time.</param>
    /// <returns>The map. Each region has the number of points it adds to the score.</returns>
    public static Heatmap Lime(Module model, Tensor image, Func<Tensor, Tensor> score, int samples = 200, ImageRegions? regions = null, Cover cover = Cover.MeanColor, Random? random = null) {
        const double Closeness = 0.25, Ridge = 1e-3;
        ArgumentOutOfRangeException.ThrowIfLessThan(samples, 2);
        image = OneImage(image);
        regions = Fitting(regions, image, 40);
        random ??= new Random(0);
        return Evaluate(model, () => {
            float real = Measure(score, image);
            Func<bool[], float> run = Partly(score, image, regions, cover);
            int size = regions.Count + 1;                                                // the last number is the score with everything covered
            double[,] table = new double[size, size + 1];
            for (int sample = 0; sample <= samples; sample++) {
                bool[] visible = [.. Enumerable.Range(0, regions.Count).Select(_ => sample is 0 || random.Next(2) is 0)];
                double value = sample is 0 ? real : run(visible), covered = visible.Count(shown => !shown) / (double) regions.Count;
                double weight = Math.Exp(-covered * covered / (2 * Closeness * Closeness));      // images close to the real one count more
                int[] shown = [.. Enumerable.Range(0, regions.Count).Where(region => visible[region]), regions.Count];
                foreach (int row in shown) {
                    foreach (int column in shown) {
                        table[row, column] += weight;
                    }
                    table[row, size] += weight * value;
                }
            }
            for (int region = 0; region < regions.Count; region++) {
                table[region, region] += Ridge;                                          // keeps the numbers small if there are too few samples
            }
            return Paint(Solve(table), regions, image, real);
        });
    }

    /// <summary>Uncovers the regions in random orders and takes the mean of what each one adds to the score (SHAP, by sampling orders). Unlike with <c>Lime</c>, the parts always add up to the whole.</summary>
    /// <param name="model">Trained model that returns [1, classes], or [1, classes, height, width] for a class per pixel.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="classId">The class to explain, or null for the one with the highest score, or with the most pixels.</param>
    /// <param name="orders">Number of orders. Each one is used forwards and backwards and needs two runs per region.</param>
    /// <param name="regions">The regions, or null for about 25 from <see cref="ImageRegions"/>.</param>
    /// <param name="cover">What the covered parts show.</param>
    /// <param name="random">Chooses the orders, or null for the same orders every time.</param>
    /// <returns>The map. Each region has the number of points it adds. Over all regions, they add up to the score of the image minus that of the covered image.</returns>
    public static Heatmap Shap(Module model, Tensor image, int? classId = null, int orders = 5, ImageRegions? regions = null, Cover cover = Cover.MeanColor, Random? random = null)
        => ForClass(model, classId, score => Shap(model, image, score, orders, regions, cover, random));

    /// <summary>Uncovers the regions in random orders and takes the mean of what each one adds to any score (SHAP, by sampling orders).</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="image">One image, [channels, height, width] or with a batch of 1.</param>
    /// <param name="score">Runs the model on an image with a batch of 1 and returns the one number to explain.</param>
    /// <param name="orders">Number of orders. Each one is used forwards and backwards and needs two runs per region.</param>
    /// <param name="regions">The regions, or null for about 25 from <see cref="ImageRegions"/>.</param>
    /// <param name="cover">What the covered parts show.</param>
    /// <param name="random">Chooses the orders, or null for the same orders every time.</param>
    /// <returns>The map. Each region has the number of points it adds.</returns>
    public static Heatmap Shap(Module model, Tensor image, Func<Tensor, Tensor> score, int orders = 5, ImageRegions? regions = null, Cover cover = Cover.MeanColor, Random? random = null) {
        ArgumentOutOfRangeException.ThrowIfLessThan(orders, 1);
        image = OneImage(image);
        regions = Fitting(regions, image, 25);
        random ??= new Random(0);
        return Evaluate(model, () => {
            float real = Measure(score, image);
            Func<bool[], float> run = Partly(score, image, regions, cover);
            float empty = run(new bool[regions.Count]);
            double[] parts = new double[regions.Count];
            for (int order = 0; order < orders; order++) {
                int[] next = [.. Enumerable.Range(0, regions.Count)];
                random.Shuffle(next);
                for (int way = 0; way < 2; way++) {
                    bool[] visible = new bool[regions.Count];
                    float before = empty;
                    for (int i = 0; i < next.Length; i++) {
                        visible[next[i]] = true;
                        float after = i == next.Length - 1 ? real : run(visible);
                        parts[next[i]] += (after - before) / (2.0 * orders);
                        before = after;
                    }
                    Array.Reverse(next);                                                 // what came first now comes last, which evens out luck
                }
            }
            return Paint(parts, regions, image, real);
        });
    }

    /// <summary>The image as it looks where it is covered.</summary>
    static Tensor Hidden(Tensor image, Cover cover) => cover switch {
        Cover.MeanColor => image.Mean(-1, keepDim: true).Mean(-2, keepDim: true).Expand(image.Shape),
        Cover.Blur => Baselines.Blurred(image),
        _ => throw new ArgumentOutOfRangeException(nameof(cover))
    };

    static ImageRegions Fitting(ImageRegions? regions, Tensor image, int count) {
        regions ??= ImageRegions.Of(image, count);
        return regions.Ids.Length == image.Size(2) * image.Size(3) ? regions : throw new ArgumentException("The regions belong to an image of another size.", nameof(regions));
    }

    /// <summary>A function that measures the score with only some regions visible.</summary>
    static Func<bool[], float> Partly(Func<Tensor, Tensor> score, Tensor image, ImageRegions regions, Cover cover) {
        float[] pixels = image.ToArray(), hidden = Hidden(image, cover).ToArray();
        return visible => Measure(score, Tensor.FromArray([.. pixels.Select((value, i) => visible[regions.Ids[i % regions.Ids.Length]] ? value : hidden[i])], image.Shape));
    }

    static Heatmap Paint(double[] parts, ImageRegions regions, Tensor image, float score)
        => new(Tensor.FromArray(Array.ConvertAll(regions.Ids, id => (float) parts[id]), image.Size(2), image.Size(3)), score);

    /// <summary>Solves linear equations given as rows of factors, each followed by its result.</summary>
    static double[] Solve(double[,] table) {
        int size = table.GetLength(0);
        for (int step = 0; step < size; step++) {
            int best = Enumerable.Range(step, size - step).MaxBy(row => Math.Abs(table[row, step]));
            for (int column = 0; column <= size; column++) {
                (table[step, column], table[best, column]) = (table[best, column], table[step, column]);
            }
            for (int row = 0; row < size; row++) {
                double factor = row == step ? 0 : table[row, step] / table[step, step];
                for (int column = step; factor is not 0 && column <= size; column++) {
                    table[row, column] -= factor * table[step, column];
                }
            }
        }
        return [.. Enumerable.Range(0, size).Select(row => table[row, size] / table[row, row])];
    }
}
