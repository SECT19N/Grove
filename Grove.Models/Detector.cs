using Grove.Core;
using Grove.Metrics;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Finds objects in images and draws a box around each. It lays three grids over the image, from fine for small objects to coarse for large ones, and every cell may name one object.</summary>
/// <remarks>
/// <para>Use it to find objects and count them. If one answer for the whole photo is enough, a classifier is easier. For the exact shape of each object, put it into a <see cref="MaskDetector"/>.</para>
/// <para>Train it with <see cref="DetectionLoss"/> and read its output with <see cref="Find"/>. There are no preset box shapes to choose. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Detector" /></example>
public sealed class Detector : Module {
    const int GridCount = 3;

    /// <summary>At the start nearly every cell says no, as is right for most of an image. Without it, the first steps would be wasted on learning that.</summary>
    const float StartScore = -4.6f;

    private readonly Sequential backbone;
    private readonly int classCount;
    private readonly int channels;
    private readonly Module[] narrow = new Module[GridCount];
    private readonly Module[] join = new Module[GridCount];
    private readonly Sequential body;
    private readonly Conv2D scores;
    private readonly Conv2D sides;

    /// <summary>Creates the network.</summary>
    /// <param name="backbone">Convolutional network, usually pretrained, such as Pretrained.ResNet18(head: false). Its last layers for classes are not used.</param>
    /// <param name="classCount">Number of kinds of objects, without a background.</param>
    /// <param name="channels">Channels of the part that finds the boxes. It must be a multiple of 8.</param>
    public Detector(Sequential backbone, int classCount, int channels = 64) {
        const int NormGroups = 8;
        this.classCount = classCount;
        this.channels = channels;
        this.backbone = AddChild(backbone, "backbone");
        for (int grid = 0; grid < GridCount; grid++) {
            narrow[grid] = AddChild(new Conv2D(this.channels, 1), $"narrow{grid}");
            join[grid] = AddChild(Block(), $"join{grid}");
        }
        body = AddChild(new Sequential(Block(), Block()), "body");
        scores = AddChild(new Conv2D(this.classCount, 3, padding: 1), "scores");
        sides = AddChild(new Conv2D(4, 3, padding: 1), "sides");

        // The three grids share the same layers. Batch norm would mix up their statistics, group norm does not.
        Sequential Block() => new(new Conv2D(channels, 3, padding: 1, useBias: false), new GroupNorm(NormGroups), new Relu());
    }

    /// <summary>Runs the network.</summary>
    /// <param name="input">Images shaped [batch, channels, height, width]. Any size from 64 pixels works.</param>
    /// <returns>One row per cell, as <see cref="DetectionOutput"/> describes it, [batch, cells, 7 + classes].</returns>
    protected override Tensor Run(Tensor input) => Look(input).Rows;

    /// <summary>Runs the network and also hands out what the answers were made from. For networks that find out more about each object, such as <see cref="MaskDetector"/>.</summary>
    /// <param name="input">Images shaped [batch, channels, height, width].</param>
    /// <returns>The same rows as Forward, then the features of each grid from fine to coarse, [batch, channels, rows, columns], whose cells have the same order as the rows, and last the finest grid before the layers that look for objects.</returns>
    public (Tensor Rows, Tensor[] Cells, Tensor Scene) ForwardWithFeatures(Tensor input) {
        (Tensor Rows, Tensor[] Cells, Tensor Scene) result = default;
        Observe(input, () => (result = Look(input)).Rows);
        return result;
    }

    private (Tensor Rows, Tensor[] Cells, Tensor Scene) Look(Tensor input) {
        List<Tensor> levels = BackboneUNet.Levels(backbone, input);
        if (levels.Count <= GridCount) {
            throw new ArgumentException($"The backbone makes the image smaller {levels.Count - 1} times. A detector needs at least {GridCount}.", nameof(input));
        }
        levels = levels[^GridCount..];
        Tensor[] rows = new Tensor[GridCount], cells = new Tensor[GridCount];
        Tensor? coarser = null;
        for (int grid = GridCount - 1; grid >= 0; grid--) {
            // What the coarse grid knows about the whole scene is passed on to the finer ones.
            Tensor own = narrow[grid].Forward(levels[grid]);
            coarser = join[grid].Forward(coarser is null ? own : own + Resampling.Nearest(Resampling.Nearest(coarser, 2, own.Size(2)), 3, own.Size(3)));
            cells[grid] = body.Forward(coarser);
            rows[grid] = Rows(cells[grid], input.Size(2), input.Size(3));
        }
        return (Tensor.Cat(1, rows), cells, coarser!);
    }

    private Tensor Rows(Tensor hidden, int imageHeight, int imageWidth) {
        const float MostStretch = 5;                                    // e to this power times the size of a cell is the longest side
        int batch = hidden.Size(0), height = hidden.Size(2), width = hidden.Size(3), cells = height * width;
        float stepY = (float) imageHeight / height, stepX = (float) imageWidth / width, size = MathF.Sqrt(stepY * stepX);
        Tensor middleX = Tensor.FromArray([.. Enumerable.Range(0, cells).Select(cell => (cell % width + 0.5f) * stepX)], 1, cells, 1);
        Tensor middleY = Tensor.FromArray([.. Enumerable.Range(0, cells).Select(cell => (cell / width + 0.5f) * stepY)], 1, cells, 1);
        Tensor[] distances = (sides.Forward(hidden).Permute(0, 2, 3, 1).Reshape(batch, cells, 4).Clamp(-MostStretch, MostStretch).Exp() * size).Split(2, 1, 1, 1, 1);
        Tensor place = Tensor.Cat(2, middleX, middleY, Tensor.Full(size, 1, cells, 1)).Expand(batch, cells, 3);
        Tensor classes = scores.Forward(hidden).Permute(0, 2, 3, 1).Reshape(batch, cells, classCount) + StartScore;
        return Tensor.Cat(2, middleX - distances[0], middleY - distances[1], middleX + distances[2], middleY + distances[3], place, classes);
    }

    /// <summary>Follows one found object, to see with a heatmap what it was found by.</summary>
    /// <param name="image">The photo in which it was found, [channels, height, width] or with a batch of 1.</param>
    /// <param name="found">One result of <see cref="Find"/> for this photo.</param>
    /// <returns>A function from images of the same size to the raw score of the cell that found the object.</returns>
    public Func<Tensor, Tensor> ScoreOf(Tensor image, Detection found) {
        if (found.Class < 0 || found.Class >= classCount) {
            throw new ArgumentException($"The model has no class {found.Class}.", nameof(found));
        }
        image = image.Rank is 3 ? image.Unsqueeze(0) : image;
        if (image.Rank is not 4 || image.Size(0) is not 1) {
            throw new ArgumentException("Give one photo, the one with the object.", nameof(image));
        }
        int column = DetectionOutput.ClassStart + found.Class, cell = 0;
        bool wasTraining = IsTraining;
        SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            float[][] rows = [.. Forward(image).ToArray().Chunk(DetectionOutput.ClassStart + classCount)];
            cell = Enumerable.Range(0, rows.Length).MinBy(row => Enumerable.Range(0, 4).Sum(side => Math.Abs(rows[row][side] - found.Box[side])));
        } finally {
            SetTraining(wasTraining);
        }
        return images => Forward(images).Slice(1, cell, cell + 1).Slice(2, column, column + 1).Reshape(1);
    }

    /// <summary>Finds the objects in images.</summary>
    /// <param name="images">Images shaped [batch, channels, height, width].</param>
    /// <param name="leastScore">Boxes with a lower chance are left out.</param>
    /// <returns>The objects. The boxes are in pixels.</returns>
    public List<Detection> Find(Tensor images, float leastScore = 0.3f) {
        bool wasTraining = IsTraining;
        SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            return DetectionOutput.Read(Forward(images), leastScore);
        } finally {
            SetTraining(wasTraining);
        }
    }
}

/// <summary>Teaches a <see cref="Detector"/>. For every object it picks the cells that already fit best and lets them learn the box. All others learn that they see nothing.</summary>
public sealed class DetectionLoss : Loss {
    private readonly float boxWeight;

    /// <summary>Creates the loss. Targets are rows of class, left, top, right and bottom, shaped [batch, objects, 5].</summary>
    /// <param name="boxWeight">How much the place of the boxes counts, compared with the classes.</param>
    public DetectionLoss(float boxWeight = 2) => this.boxWeight = boxWeight;

    /// <summary>A cell that shall learn an object, and how much its box overlaps that object now.</summary>
    internal readonly record struct Choice(int Cell, Detection Truth, float Overlap, float Cost);

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) => Learn(prediction, target).Loss;

    /// <summary>The loss, and which cell learns which object. The cells of all images are counted in one row.</summary>
    internal (Tensor Loss, List<Choice> Chosen) Learn(Tensor prediction, Tensor target) {
        int batch = prediction.Size(0), cells = prediction.Size(1), width = prediction.Size(2), classCount = width - DetectionOutput.ClassStart;
        float[] values = prediction.ToArray();
        ILookup<int, Detection> truths = DetectionOutput.Truths(target).ToLookup(truth => truth.Image);
        List<Choice> chosen = [];
        for (int image = 0; image < batch; image++) {
            foreach (Choice choice in Assign(values.AsSpan(image * cells * width, cells * width), width, truths[image])) {
                chosen.Add(choice with { Cell = image * cells + choice.Cell });
            }
        }
        // The wanted score is the overlap that the box has now, so in the end the best boxes also get the highest scores.
        float[] wanted = new float[batch * cells * classCount];
        foreach (Choice choice in chosen) {
            wanted[choice.Cell * classCount + choice.Truth.Class] = choice.Overlap;
        }
        Tensor rows = prediction.Reshape(batch * cells, width);
        Tensor loss = Losses.QualityFocal(rows.Slice(1, DetectionOutput.ClassStart, width), Tensor.FromArray(wanted, batch * cells, classCount)).Sum() / Math.Max(1, chosen.Count);
        if (chosen.Count is 0) {
            return (loss, chosen);
        }
        Tensor boxes = rows.Slice(1, 0, 4).IndexSelect(0, Tensor.FromArray([.. chosen.Select(choice => (float) choice.Cell)], chosen.Count));
        Tensor real = Tensor.FromArray([.. chosen.SelectMany(choice => choice.Truth.Box)], chosen.Count, 4);
        return (loss + boxWeight * MetricLosses.Box(boxes, real, BoxOverlap.Generalized), chosen);
    }

    /// <summary>Picks cells for each object. Only cells near its middle can be chosen, and of these the cheapest: those whose box and class are the least wrong. Objects that are found well get more cells.</summary>
    static IEnumerable<Choice> Assign(ReadOnlySpan<float> rows, int width, IEnumerable<Detection> truths) {
        const float Reach = 2.5f;
        const int MostCells = 10;
        Dictionary<int, Choice> best = [];
        foreach (Detection truth in truths) {
            float middleX = (truth.Box[0] + truth.Box[2]) / 2, middleY = (truth.Box[1] + truth.Box[3]) / 2, least = float.PositiveInfinity;
            int nearest = 0;
            List<Choice> candidates = [];
            for (int cell = 0; cell < rows.Length / width; cell++) {
                ReadOnlySpan<float> row = rows.Slice(cell * width, width);
                float x = row[4], y = row[5], size = row[6], distance = MathF.Max(MathF.Abs(x - middleX), MathF.Abs(y - middleY));
                if (distance < least) {
                    (nearest, least) = (cell, distance);
                }
                if (distance <= Reach * size && x > truth.Box[0] && x < truth.Box[2] && y > truth.Box[1] && y < truth.Box[3]) {
                    candidates.Add(Measure(cell, row, truth));
                }
            }
            if (candidates.Count is 0) {
                candidates.Add(Measure(nearest, rows.Slice(nearest * width, width), truth));               // the object is smaller than any cell
            }
            int count = Math.Max(1, (int) candidates.Select(candidate => candidate.Overlap).OrderDescending().Take(MostCells).Sum());
            foreach (Choice choice in candidates.OrderBy(candidate => candidate.Cost).Take(count)) {
                if (!best.TryGetValue(choice.Cell, out Choice other) || choice.Cost < other.Cost) {
                    best[choice.Cell] = choice;                                                             // a cell can learn only one object
                }
            }
        }
        return best.Values;
    }

    static Choice Measure(int cell, ReadOnlySpan<float> row, Detection truth) {
        const float BoxCost = 3;
        float overlap = VisionMetrics.BoxIou(row[..4].ToArray(), truth.Box), score = row[DetectionOutput.ClassStart + truth.Class];
        return new Choice(cell, truth, overlap, MathF.Log(1 + MathF.Exp(-score)) - BoxCost * MathF.Log(overlap + 1e-6f));
    }
}
