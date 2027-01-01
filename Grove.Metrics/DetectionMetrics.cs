using Grove.Core;

namespace Grove.Metrics;

/// <summary>Reads the output of a detector. Each cell of its grids is one row: left, top, right and bottom of its box, then the middle of the cell and its size, then one raw score per class.</summary>
public static class DetectionOutput {
    /// <summary>Name of the rows of a detector among several outputs, and of the real boxes among several targets.</summary>
    public const string Objects = "objects";

    /// <summary>Name of the output that says how each cell mixes the basic masks.</summary>
    public const string Mixes = "mixes";

    /// <summary>Name of the output with the basic masks.</summary>
    public const string Shapes = "shapes";

    /// <summary>Name of the target with an object number per pixel.</summary>
    public const string Masks = "masks";

    /// <summary>Numbers before the class scores.</summary>
    public const int ClassStart = 7;

    /// <summary>Finds the objects in the output of a detector. Of several boxes around the same object, only the best stays.</summary>
    /// <param name="output">Output shaped [images, cells, 7 + classes].</param>
    /// <param name="leastScore">Boxes with a lower chance are left out.</param>
    /// <param name="mostOverlap">Two boxes of the same class with more overlap than this count as the same object.</param>
    /// <param name="most">Largest number of objects per image.</param>
    /// <returns>The objects, best first within each image.</returns>
    public static List<Detection> Read(Tensor output, float leastScore = 0.3f, float mostOverlap = 0.5f, int most = 100) => [.. ReadCells(output, leastScore, mostOverlap, most).Select(entry => entry.Found)];

    /// <summary>Finds the objects in the output of a detector that also gives shapes. Each object mixes a few basic masks in its own way, and the mix is cut to its box.</summary>
    /// <param name="output">Output shaped [images, cells, 7 + classes].</param>
    /// <param name="mixes">How much each cell takes of each basic mask, [images, cells, masks].</param>
    /// <param name="shapes">Basic masks, which may be smaller than the images, [images, masks, rows, columns].</param>
    /// <param name="height">Height of the images.</param>
    /// <param name="width">Width of the images.</param>
    /// <param name="leastScore">Objects with a lower chance are left out.</param>
    /// <param name="mostOverlap">Two boxes of the same class with more overlap than this count as the same object.</param>
    /// <param name="most">Largest number of objects per image.</param>
    /// <returns>The objects with their masks, best first within each image.</returns>
    public static List<Detection> ReadMasks(Tensor output, Tensor mixes, Tensor shapes, int height, int width, float leastScore = 0.3f, float mostOverlap = 0.5f, int most = 100) {
        int cells = mixes.Size(1), count = shapes.Size(1), rows = shapes.Size(2), columns = shapes.Size(3), area = rows * columns;
        float[] amounts = mixes.ToArray(), basic = shapes.ToArray();
        return [.. ReadCells(output, leastScore, mostOverlap, most).Select(entry => {
            (Detection found, int cell) = entry;
            float[] mixed = new float[area];
            for (int mask = 0; mask < count; mask++) {
                float amount = amounts[(found.Image * cells + cell) * count + mask];
                ReadOnlySpan<float> own = basic.AsSpan((found.Image * count + mask) * area, area);
                for (int i = 0; i < area; i++) {
                    mixed[i] += amount * own[i];
                }
            }
            return found with { Mask = Tensor.FromArray(Cut(mixed, rows, columns, found.Box, height, width), height, width) };
        })];
    }

    /// <summary>Enlarges a mask smoothly, and keeps the pixels above 0 inside a box.</summary>
    static float[] Cut(float[] mixed, int rows, int columns, float[] box, int height, int width) {
        float[] result = new float[height * width];
        int left = Math.Clamp((int) MathF.Round(box[0]), 0, width), top = Math.Clamp((int) MathF.Round(box[1]), 0, height);
        int right = Math.Clamp((int) MathF.Round(box[2]), 0, width), bottom = Math.Clamp((int) MathF.Round(box[3]), 0, height);
        for (int y = top; y < bottom; y++) {
            (int above, int below, float down) = Between(y, height, rows);
            for (int x = left; x < right; x++) {
                (int before, int after, float across) = Between(x, width, columns);
                float upper = mixed[above * columns + before] * (1 - across) + mixed[above * columns + after] * across;
                float lower = mixed[below * columns + before] * (1 - across) + mixed[below * columns + after] * across;
                result[y * width + x] = upper * (1 - down) + lower * down > 0 ? 1 : 0;
            }
        }
        return result;

        // The two neighbors of a pixel in the small mask, and how near the second one is.
        static (int First, int Second, float Share) Between(int place, int large, int small) {
            float exact = Math.Clamp((place + 0.5f) * small / large - 0.5f, 0, small - 1);
            int first = (int) exact;
            return (first, Math.Min(first + 1, small - 1), exact - first);
        }
    }

    private static List<(Detection Found, int Cell)> ReadCells(Tensor output, float leastScore, float mostOverlap, int most) {
        int images = output.Size(0), cells = output.Size(1), width = output.Size(2);
        float[] values = output.ToArray();
        List<(Detection, int)> result = [];
        for (int image = 0; image < images; image++) {
            List<(Detection, int)> found = [];
            for (int cell = 0; cell < cells; cell++) {
                ReadOnlySpan<float> row = values.AsSpan((image * cells + cell) * width, width);
                for (int index = ClassStart; index < width; index++) {
                    float score = 1 / (1 + MathF.Exp(-row[index]));
                    if (score >= leastScore) {
                        found.Add((new Detection(image, index - ClassStart, score, row[..4].ToArray()), cell));
                    }
                }
            }
            result.AddRange(WithoutDoubles(found, mostOverlap).Take(most));
        }
        return result;
    }

    /// <summary>Keeps the best of several boxes around the same object (non-maximum suppression).</summary>
    /// <param name="found">Boxes of one image.</param>
    /// <param name="mostOverlap">Two boxes of the same class with more overlap than this count as the same object.</param>
    /// <returns>The remaining boxes, best first.</returns>
    public static List<Detection> WithoutDoubles(IEnumerable<Detection> found, float mostOverlap = 0.5f) => [.. WithoutDoubles(found.Select(detection => (detection, 0)), mostOverlap).Select(entry => entry.Found)];

    private static List<(Detection Found, int Cell)> WithoutDoubles(IEnumerable<(Detection Found, int Cell)> found, float mostOverlap) {
        List<(Detection Found, int Cell)> kept = [];
        foreach ((Detection Found, int Cell) next in found.OrderByDescending(entry => entry.Found.Score)) {
            if (!kept.Exists(better => better.Found.Class == next.Found.Class && VisionMetrics.BoxIou(better.Found.Box, next.Found.Box) > mostOverlap)) {
                kept.Add(next);
            }
        }
        return kept;
    }

    /// <summary>Reads the real objects of a batch.</summary>
    /// <param name="target">Rows of class, left, top, right and bottom, shaped [images, objects, 5]. Rows with a class below 0 are left out.</param>
    /// <returns>The objects. Their number is their row, counted from 1.</returns>
    public static List<Detection> Truths(Tensor target) {
        float[] values = target.ToArray();
        int objects = target.Size(1), width = target.Size(2);
        return [.. Enumerable.Range(0, target.Size(0) * objects).Where(row => values[row * width] >= 0)
                             .Select(row => new Detection(row / objects, (int) values[row * width], 1, values[(row * width + 1)..(row * width + 5)]) { Number = row % objects + 1 })];
    }
}

/// <summary>Mean average precision of a detector, the usual score for finding objects. It counts both missed objects and wrong boxes.</summary>
/// <remarks>Use <c>AtHalf</c> if finding objects is enough, and <c>Strict</c> if the boxes must fit exactly. For shapes instead of boxes, see <see cref="MaskPrecision"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class DetectionPrecision : Metric {
    /// <summary>Weak boxes count little, but they can still find something.</summary>
    internal const float LeastScore = 0.05f;

    private readonly float[] overlaps;
    private readonly List<Detection> found = [];
    private readonly List<Detection> truths = [];
    private int images;

    private DetectionPrecision(string name, float[] overlaps) {
        Name = name;
        this.overlaps = overlaps;
    }

    /// <summary>A box is right if it overlaps the real one by at least half.</summary>
    /// <returns>The metric.</returns>
    public static DetectionPrecision AtHalf() => new("map50", [0.5f]);

    /// <summary>The mean over ten limits from 50% to 95% overlap. It rewards exact boxes.</summary>
    /// <returns>The metric.</returns>
    public static DetectionPrecision Strict() => new("map", StrictLimits);

    /// <summary>Ten limits from 50% to 95%.</summary>
    internal static float[] StrictLimits => [.. Enumerable.Range(0, 10).Select(i => 0.5f + 0.05f * i)];

    /// <inheritdoc/>
    public override string Name { get; }

    /// <inheritdoc/>
    public override void Reset() {
        found.Clear();
        truths.Clear();
        images = 0;
    }

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) {
        found.AddRange(DetectionOutput.Read(prediction, LeastScore).Select(detection => detection with { Image = images + detection.Image }));
        truths.AddRange(DetectionOutput.Truths(target).Select(truth => truth with { Image = images + truth.Image }));
        images += prediction.Size(0);
    }

    /// <inheritdoc/>
    public override double Compute() => truths.Count is 0 ? double.NaN : overlaps.Average(overlap => VisionMetrics.MeanAveragePrecision(found, truths, overlap));
}

/// <summary>Mean average precision of the shapes that a detector with masks finds. Like <see cref="DetectionPrecision"/>, but two objects are compared by the pixels they share.</summary>
/// <remarks>The model needs the outputs "objects", "mixes" and "shapes", and the data the targets "objects" and "masks". Real objects without a single pixel do not count. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class MaskPrecision : NamedMetric {
    private readonly float[] limits;
    private readonly List<Detection> found = [];
    private readonly List<Detection> truths = [];
    private readonly Dictionary<Detection, float[]> overlaps = new(ReferenceEqualityComparer.Instance);         // with each object number of the image
    private int images;

    private MaskPrecision(string name, float[] limits) {
        Name = name;
        this.limits = limits;
    }

    /// <summary>A shape is right if it overlaps the real one by at least half.</summary>
    /// <returns>The metric.</returns>
    public static MaskPrecision AtHalf() => new("mask map50", [0.5f]);

    /// <summary>The mean over ten limits from 50% to 95% overlap. It rewards exact shapes.</summary>
    /// <returns>The metric.</returns>
    public static MaskPrecision Strict() => new("mask map", DetectionPrecision.StrictLimits);

    /// <inheritdoc/>
    public override string Name { get; }

    /// <inheritdoc/>
    public override void Reset() {
        found.Clear();
        truths.Clear();
        overlaps.Clear();
        images = 0;
    }

    /// <inheritdoc/>
    public override void Update(IReadOnlyDictionary<string, Tensor> predictions, IReadOnlyDictionary<string, Tensor> targets) {
        Tensor objects = targets[DetectionOutput.Objects], masks = targets[DetectionOutput.Masks];
        int height = masks.Size(1), width = masks.Size(2), area = height * width, most = objects.Size(1);
        int[] numbers = Array.ConvertAll(masks.ToArray(), number => (int) number);
        int[][] sizes = [.. Enumerable.Range(0, masks.Size(0)).Select(image => Count(image, null, out _))];
        truths.AddRange(DetectionOutput.Truths(objects).Where(truth => sizes[truth.Image][truth.Number] > 0).Select(truth => truth with { Image = images + truth.Image }));
        foreach (Detection detection in DetectionOutput.ReadMasks(predictions[DetectionOutput.Objects], predictions[DetectionOutput.Mixes], predictions[DetectionOutput.Shapes], height, width, DetectionPrecision.LeastScore)) {
            int[] shared = Count(detection.Image, detection.Mask!.ToArray(), out int own);
            // Only the overlaps are kept. The masks of a whole dataset would need gigabytes.
            Detection small = detection with { Image = images + detection.Image, Mask = null };
            found.Add(small);
            overlaps[small] = [.. shared.Select((both, number) => both is 0 ? 0 : (float) both / (own + sizes[detection.Image][number] - both))];
        }
        images += masks.Size(0);

        // How many pixels each object number has in an image, or in the part of it that a mask marks.
        int[] Count(int image, float[]? mask, out int marked) {
            int[] counts = new int[most + 1];
            marked = 0;
            for (int i = 0; i < area; i++) {
                if (mask is null || mask[i] > 0) {
                    marked++;
                    int number = numbers[image * area + i];
                    if (number > 0 && number <= most) {
                        counts[number]++;
                    }
                }
            }
            return counts;
        }
    }

    /// <inheritdoc/>
    public override double Compute() => truths.Count is 0 ? double.NaN : limits.Average(limit => VisionMetrics.MeanAveragePrecision(found, truths, (own, truth) => overlaps[own][truth.Number], limit));
}
