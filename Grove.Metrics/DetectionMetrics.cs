using Grove.Core;

namespace Grove.Metrics;

/// <summary>Reads the output of a detector. Each cell of its grids is one row: left, top, right and bottom of its box, then the middle of the cell and its size, then one raw score per class.</summary>
public static class DetectionOutput {
    /// <summary>Numbers before the class scores.</summary>
    public const int ClassStart = 7;

    /// <summary>Finds the objects in the output of a detector. Of several boxes around the same object, only the best stays.</summary>
    /// <param name="output">Output shaped [images, cells, 7 + classes].</param>
    /// <param name="leastScore">Boxes with a lower chance are left out.</param>
    /// <param name="mostOverlap">Two boxes of the same class with more overlap than this count as the same object.</param>
    /// <param name="most">Largest number of objects per image.</param>
    /// <returns>The objects, best first within each image.</returns>
    public static List<Detection> Read(Tensor output, float leastScore = 0.3f, float mostOverlap = 0.5f, int most = 100) {
        int images = output.Size(0), cells = output.Size(1), width = output.Size(2);
        float[] values = output.ToArray();
        List<Detection> result = [];
        for (int image = 0; image < images; image++) {
            List<Detection> found = [];
            for (int cell = 0; cell < cells; cell++) {
                ReadOnlySpan<float> row = values.AsSpan((image * cells + cell) * width, width);
                for (int index = ClassStart; index < width; index++) {
                    float score = 1 / (1 + MathF.Exp(-row[index]));
                    if (score >= leastScore) {
                        found.Add(new Detection(image, index - ClassStart, score, row[..4].ToArray()));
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
    public static List<Detection> WithoutDoubles(IEnumerable<Detection> found, float mostOverlap = 0.5f) {
        List<Detection> kept = [];
        foreach (Detection next in found.OrderByDescending(detection => detection.Score)) {
            if (!kept.Exists(better => better.Class == next.Class && VisionMetrics.BoxIou(better.Box, next.Box) > mostOverlap)) {
                kept.Add(next);
            }
        }
        return kept;
    }

    /// <summary>Reads the real objects of a batch.</summary>
    /// <param name="target">Rows of class, left, top, right and bottom, shaped [images, objects, 5]. Rows with a class below 0 are left out.</param>
    /// <returns>The objects.</returns>
    public static List<Detection> Truths(Tensor target) {
        float[] values = target.ToArray();
        int objects = target.Size(1), width = target.Size(2);
        return [.. Enumerable.Range(0, target.Size(0) * objects).Where(row => values[row * width] >= 0)
                             .Select(row => new Detection(row / objects, (int) values[row * width], 1, values[(row * width + 1)..(row * width + 5)]))];
    }
}

/// <summary>Mean average precision of a detector, the usual score for finding objects. It counts both missed objects and wrong boxes.</summary>
/// <remarks>Use <c>AtHalf</c> if finding objects is enough, and <c>Strict</c> if the boxes must fit exactly. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed class DetectionPrecision : Metric {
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
    public static DetectionPrecision Strict() => new("map", [.. Enumerable.Range(0, 10).Select(i => 0.5f + 0.05f * i)]);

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
        const float LeastScore = 0.05f;                                 // weak boxes count little, but they can still find something
        found.AddRange(DetectionOutput.Read(prediction, LeastScore).Select(detection => detection with { Image = images + detection.Image }));
        truths.AddRange(DetectionOutput.Truths(target).Select(truth => truth with { Image = images + truth.Image }));
        images += prediction.Size(0);
    }

    /// <inheritdoc/>
    public override double Compute() => truths.Count is 0 ? double.NaN : overlaps.Average(overlap => VisionMetrics.MeanAveragePrecision(found, truths, overlap));
}
