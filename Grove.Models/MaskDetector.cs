using Grove.Core;
using Grove.Metrics;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Finds objects and the exact shape of each one, also if they touch. It adds a few dozen basic masks for the whole image to a <see cref="Detector"/>, and each object says how to mix them into its own.</summary>
/// <remarks>
/// <para>Use it to count and measure things. If boxes are enough, a <see cref="Detector"/> alone is quicker to train. If it only matters which pixels belong to a class, use a <see cref="UNet"/>.</para>
/// <para>Train it with <see cref="MaskDetectionLoss"/> on <c>DetectionDataset.WithMasks</c>, and read its output with <see cref="Find"/>. The idea is that of YOLACT (Bolya et al., 2019). More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="MaskDetector" /></example>
public sealed class MaskDetector : MultiModule {
    /// <summary>Name of the input.</summary>
    public const string Image = "image";

    private readonly Detector detector;
    private readonly int shapeCount;
    private readonly int channels;
    private readonly Conv2D mixes;
    private readonly Sequential scene;
    private readonly Sequential shapes;

    /// <summary>Creates the network.</summary>
    /// <param name="detector">Finds the boxes. It may be trained already.</param>
    /// <param name="shapeCount">Number of basic masks.</param>
    /// <param name="channels">Channels of the part that draws them. It must be a multiple of 8.</param>
    public MaskDetector(Detector detector, int shapeCount = 32, int channels = 64) {
        const int NormGroups = 8;
        this.shapeCount = shapeCount;
        this.channels = channels;
        this.detector = AddChild(detector, "detector");
        mixes = AddChild(new Conv2D(shapeCount, 3, padding: 1), "mixes");
        scene = AddChild(new Sequential(Block(), Block()), "scene");
        shapes = AddChild(new Sequential(Block(), new Conv2D(this.shapeCount, 1)), "shapes");

        Sequential Block() => new(new Conv2D(this.channels, 3, padding: 1, useBias: false), new GroupNorm(NormGroups), new Relu());
    }

    /// <summary>The part that finds the boxes.</summary>
    public Detector Detector => detector;

    /// <summary>Runs the network.</summary>
    /// <param name="inputs">Images called "image", shaped [batch, channels, height, width].</param>
    /// <returns>"objects" as <see cref="Detector"/> gives them, "mixes" [batch, cells, masks], and "shapes" [batch, masks, rows, columns], about a quarter as high and wide as the images.</returns>
    protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
        if (!inputs.TryGetValue(Image, out Tensor? images)) {
            throw new ArgumentException($"The model needs an input called '{Image}'. There is: {string.Join(", ", inputs.Keys)}.", nameof(inputs));
        }
        (Tensor rows, Tensor[] cells, Tensor finest) = detector.ForwardWithFeatures(images);
        Tensor[] amounts = Array.ConvertAll(cells, grid => mixes.Forward(grid).Permute(0, 2, 3, 1).Reshape(grid.Size(0), grid.Size(2) * grid.Size(3), shapeCount).Tanh());
        Tensor drawn = scene.Forward(finest);
        // Twice as fine as the finest grid, so that the edges are not too coarse.
        drawn = shapes.Forward(Resampling.Nearest(Resampling.Nearest(drawn, 2, 2 * drawn.Size(2)), 3, 2 * drawn.Size(3)));
        return new Dictionary<string, Tensor> { [DetectionOutput.Objects] = rows, [DetectionOutput.Mixes] = Tensor.Cat(1, amounts), [DetectionOutput.Shapes] = drawn };
    }

    /// <summary>Finds the objects in images.</summary>
    /// <param name="images">Images shaped [batch, channels, height, width].</param>
    /// <param name="leastScore">Objects with a lower chance are left out.</param>
    /// <returns>The objects. The boxes are in pixels, and each mask is as large as the image.</returns>
    public List<Detection> Find(Tensor images, float leastScore = 0.3f) {
        bool wasTraining = IsTraining;
        SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            IReadOnlyDictionary<string, Tensor> outputs = Forward(new Dictionary<string, Tensor> { [Image] = images });
            return DetectionOutput.ReadMasks(outputs[DetectionOutput.Objects], outputs[DetectionOutput.Mixes], outputs[DetectionOutput.Shapes], images.Size(2), images.Size(3), leastScore);
        } finally {
            SetTraining(wasTraining);
        }
    }
}

/// <summary>Teaches a <see cref="MaskDetector"/>. The boxes learn as in <see cref="DetectionLoss"/>, and each cell that learns a box also learns the mask inside it.</summary>
public sealed class MaskDetectionLoss : NamedLoss {
    private readonly DetectionLoss boxes;
    private readonly float maskWeight;

    /// <summary>Creates the loss. The targets are "objects", as <see cref="DetectionLoss"/> needs them, and "masks" [batch, height, width]. There, each pixel holds the row of its object, counted from 1, or 0.</summary>
    /// <param name="maskWeight">How much the masks count, compared with the classes.</param>
    /// <param name="boxWeight">How much the place of the boxes counts, compared with the classes.</param>
    public MaskDetectionLoss(float maskWeight = 6, float boxWeight = 2) => (this.maskWeight, boxes) = (maskWeight, new DetectionLoss(boxWeight));

    /// <inheritdoc/>
    public override Tensor Compute(IReadOnlyDictionary<string, Tensor> predictions, IReadOnlyDictionary<string, Tensor> targets) {
        Tensor mixes = Find(predictions, DetectionOutput.Mixes, "model output"), shapes = Find(predictions, DetectionOutput.Shapes, "model output"), masks = Find(targets, DetectionOutput.Masks, "target");
        (Tensor loss, List<DetectionLoss.Choice> chosen) = boxes.Learn(Find(predictions, DetectionOutput.Objects, "model output"), Find(targets, DetectionOutput.Objects, "target"));
        int cells = mixes.Size(1), count = mixes.Size(2), rows = shapes.Size(2), columns = shapes.Size(3), area = rows * columns, height = masks.Size(1), width = masks.Size(2);
        float[] numbers = Shrink(masks, rows, columns);
        List<Tensor> errors = [];
        int learned = 0;
        foreach (IGrouping<int, DetectionLoss.Choice> group in chosen.GroupBy(choice => choice.Truth.Image)) {
            // An object that is hidden, or too small for the coarser masks, has nothing to learn from.
            DetectionLoss.Choice[] own = [.. group.Where(choice => numbers.AsSpan(group.Key * area, area).Contains(choice.Truth.Number))];
            if (own.Length is 0) {
                continue;
            }
            float[] wanted = new float[own.Length * area], weights = new float[own.Length * area];
            foreach ((int index, DetectionLoss.Choice choice) in own.Index()) {
                Mark(choice.Truth, numbers.AsSpan(group.Key * area, area), wanted.AsSpan(index * area, area), weights.AsSpan(index * area, area));
            }
            Tensor mix = mixes.Reshape(-1, count).IndexSelect(0, Tensor.FromArray([.. own.Select(choice => (float) choice.Cell)], own.Length));
            Tensor scores = mix.MatMul(shapes.Slice(0, group.Key, group.Key + 1).Reshape(count, area)), truth = Tensor.FromArray(wanted, own.Length, area);
            errors.Add(((scores.Softplus() - scores * truth) * Tensor.FromArray(weights, own.Length, area)).Sum());
            learned += own.Length;
        }
        return errors.Count is 0 ? loss : loss + maskWeight / learned * errors.Aggregate((sum, error) => sum + error);

        // Only pixels inside the box count, because the mask is cut to it later. Each object counts the same, whatever its size.
        void Mark(Detection truth, ReadOnlySpan<float> numbers, Span<float> wanted, Span<float> weights) {
            int left = Math.Clamp((int) (truth.Box[0] * columns / width), 0, columns - 1), right = Math.Clamp((int) MathF.Ceiling(truth.Box[2] * columns / width), left + 1, columns);
            int top = Math.Clamp((int) (truth.Box[1] * rows / height), 0, rows - 1), bottom = Math.Clamp((int) MathF.Ceiling(truth.Box[3] * rows / height), top + 1, rows);
            for (int y = top; y < bottom; y++) {
                for (int i = y * columns + left; i < y * columns + right; i++) {
                    (wanted[i], weights[i]) = (numbers[i] == truth.Number ? 1 : 0, 1f / ((right - left) * (bottom - top)));
                }
            }
        }
    }

    /// <summary>The number in the middle of each larger pixel.</summary>
    static float[] Shrink(Tensor masks, int rows, int columns) {
        int batch = masks.Size(0), height = masks.Size(1), width = masks.Size(2);
        float[] source = masks.ToArray(), result = new float[batch * rows * columns];
        for (int i = 0; i < result.Length; i++) {
            int image = i / (rows * columns), y = i / columns % rows, x = i % columns;
            result[i] = source[(image * height + (2 * y + 1) * height / (2 * rows)) * width + (2 * x + 1) * width / (2 * columns)];
        }
        return result;
    }
}
