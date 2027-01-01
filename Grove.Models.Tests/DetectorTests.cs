using Grove.Data;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Models.Tests;

/// <summary>Tests for finding objects.</summary>
public class DetectorTests {
    static Sequential Backbone() => new(new Sequential(new Conv2D(8, 3, 2, 1), new BatchNorm(), new Relu()), new ResidualBlock(16, 2), new ResidualBlock(24, 2), new ResidualBlock(32, 2), new GlobalAvgPool());

    /// <summary>Rows have the right shape for any image size, and every box surrounds the middle of its cell.</summary>
    [Fact]
    public void ShapesAndPlaces() {
        Detector model = new(Backbone(), 3, 16);
        Tensor output = model.Forward(Tensor.Rand(2, 3, 64, 50));
        Assert.Equal([2, 16 * 13 + 8 * 7 + 4 * 4, 10], output.Shape);
        Assert.All(output.ToArray().Chunk(10), row => Assert.True(row[0] < row[4] && row[4] < row[2] && row[1] < row[5] && row[5] < row[3] && row[4] is > 0 and < 50 && row[5] is > 0 and < 64));
        Assert.Throws<ArgumentException>(() => new Detector(new Sequential(new Conv2D(8, 3, 2, 1)), 1).Forward(Tensor.Rand(1, 3, 64, 64)));
    }

    /// <summary>Images without any object still teach the model to say no, and all gradients are numbers.</summary>
    [Fact]
    public void LossHandlesEmptyAndTinyObjects() {
        Detector model = new(Backbone(), 2, 16);
        Tensor output = model.Forward(Tensor.Rand(2, 3, 64, 64));
        foreach (Tensor target in new[] { Tensor.Full(-1, 2, 1, 5), Check.Of([1, 10.2f, 10.2f, 10.6f, 10.6f, 0, 5, 5, 60, 50], 2, 1, 5) }) {
            model.ZeroGrad();
            Tensor loss = new DetectionLoss().Compute(model.Forward(Tensor.Rand(2, 3, 64, 64)), target);
            Assert.True(float.IsFinite(loss.Item()) && loss.Item() > 0);
            loss.Backward();
            Assert.All(model.Parameters().Where(parameter => parameter.Grad is not null), parameter => Assert.All(parameter.Grad!.ToArray(), value => Assert.True(float.IsFinite(value))));
        }
    }

    /// <summary>Bright squares and dark bars on gray images, some with several objects.</summary>
    static TensorDataset Shapes(int count) {
        Random random = new(4);
        float[] images = new float[count * 3 * 64 * 64], targets = [.. Enumerable.Repeat(-1f, count * 2 * 5)];
        for (int image = 0; image < count; image++) {
            Array.Fill(images, 0.5f, image * 3 * 64 * 64, 3 * 64 * 64);
            for (int number = 0; number < random.Next(1, 3); number++) {
                int kind = random.Next(2), width = kind is 0 ? random.Next(14, 26) : random.Next(8, 12), height = kind is 0 ? width : random.Next(22, 30), left = number * 32 + random.Next(0, 32 - width), top = random.Next(0, 64 - height);
                for (int i = 0; i < 3 * width * height; i++) {
                    images[((image * 3 + i / (width * height)) * 64 + top + i / width % height) * 64 + left + i % width] = kind is 0 ? 0.9f : 0.1f;
                }
                new float[] { kind, left, top, left + width, top + height }.CopyTo(targets, (image * 2 + number) * 5);
            }
        }
        return new TensorDataset(Tensor.FromArray(images, count, 3, 64, 64), Tensor.FromArray(targets, count, 2, 5));
    }

    /// <summary>A small detector learns two kinds of shapes from nothing and finds them in new images.</summary>
    [Fact]
    public void Learns() {
        Tensor.Seed(1);
        Subset<Sample>[] parts = DatasetSplit.Random(Shapes(240), new Random(1), 0.8, 0.2);
        Detector model = new(Backbone(), 2, 16);
        EpochResult result = new Trainer(model, new DetectionLoss(), new AdamW(0.004f), new TrainingOptions { Epochs = 14, ClipNorm = 10, Schedule = Schedulers.WarmupCosine(0.004, 12), Metrics = [DetectionPrecision.AtHalf(), DetectionPrecision.Strict()] })
            .Fit(new DataLoader(parts[0], 16, shuffle: true), new DataLoader(parts[1], 16))[^1];
        Assert.True(result.Metrics["map50"] > 0.85, $"{result.Metrics["map50"]:F3}, strict {result.Metrics["map"]:F3}");
        Assert.InRange(result.Metrics["map"], 0.3, result.Metrics["map50"]);
        Sample sample = parts[1][0];
        Assert.NotEmpty(model.Find(sample.Input.Unsqueeze(0)));
    }

    static Dictionary<string, Tensor> Photo(Tensor images) => new() { [MaskDetector.Image] = images };

    /// <summary>The detector inside gives exactly what it gives alone, and the masks have a quarter of the size.</summary>
    [Fact]
    public void MasksLeaveTheDetectorAlone() {
        Tensor.Seed(1);
        Detector detector = new(Backbone(), 3, 16);
        Tensor images = Tensor.Rand(2, 3, 64, 48);
        detector.Build(images);
        detector.SetTraining(false);
        float[] alone = detector.Forward(images).ToArray();
        MaskDetector model = new(detector, 5, 8);
        model.SetTraining(false);
        IReadOnlyDictionary<string, Tensor> outputs = model.Forward(Photo(images));
        Assert.Equal(alone, outputs["objects"].ToArray());
        Assert.Equal([2, outputs["objects"].Size(1), 5], outputs["mixes"].Shape);
        Assert.Equal([2, 5, 32, 24], outputs["shapes"].Shape);
        Assert.Throws<ArgumentException>(() => model.Forward(new Dictionary<string, Tensor> { ["photo"] = images }));
    }

    /// <summary>Photos without objects, tiny ones and hidden ones give a loss with usable gradients.</summary>
    [Fact]
    public void MaskLossHandlesEmptyAndHiddenObjects() {
        MaskDetector model = new(new Detector(Backbone(), 2, 16), 4, 8);
        Tensor hidden = Check.Of([1, 10.2f, 10.2f, 10.6f, 10.6f, 0, 5, 5, 60, 50], 2, 1, 5), half = Tensor.Cat(0, Tensor.Zeros(1, 64, 64), Tensor.Ones(1, 64, 64));
        foreach ((Tensor objects, Tensor masks) in new[] { (Tensor.Full(-1, 2, 1, 5), Tensor.Zeros(2, 64, 64)), (hidden, Tensor.Zeros(2, 64, 64)), (hidden, half) }) {
            model.ZeroGrad();
            Tensor loss = new MaskDetectionLoss().Compute(model.Forward(Photo(Tensor.Rand(2, 3, 64, 64))), new Dictionary<string, Tensor> { ["objects"] = objects, ["masks"] = masks });
            Assert.True(float.IsFinite(loss.Item()) && loss.Item() > 0);
            loss.Backward();
            Assert.All(model.Parameters().Where(parameter => parameter.Grad is not null), parameter => Assert.All(parameter.Grad!.ToArray(), value => Assert.True(float.IsFinite(value))));
        }
    }

    /// <summary>Two discs that touch in each image. Their boxes overlap in most images, and half of the pairs have nearly the same brightness.</summary>
    static ListDataset<Sample> Discs(int count) {
        Random random = new(5);
        return new ListDataset<Sample>([.. Enumerable.Range(0, count).Select(_ => {
            float[] image = [.. Enumerable.Range(0, 64 * 64).Select(_ => 0.4f + 0.05f * random.NextSingle())], numbers = new float[64 * 64], rows = new float[10];
            double angle = 2 * Math.PI * random.NextDouble(), first = random.Next(8, 13), second = random.Next(8, 13), x = 32, y = 32;
            for (int number = 0; number < 2; number++) {
                double radius = number is 0 ? first : second, side = number is 0 ? -first : second;
                (double middleX, double middleY) = (x + side * Math.Cos(angle), y + side * Math.Sin(angle));
                float light = number is 0 ? 0.9f : 0.7f + 0.2f * random.Next(2);
                (float left, float top, float right, float bottom) = (64, 64, 0, 0);
                for (int i = 0; i < image.Length; i++) {
                    int column = i % 64, row = i / 64;
                    if (Math.Pow(column + 0.5 - middleX, 2) + Math.Pow(row + 0.5 - middleY, 2) <= radius * radius && numbers[i] is 0) {
                        (image[i], numbers[i]) = (light, number + 1);
                        (left, top, right, bottom) = (Math.Min(left, column), Math.Min(top, row), Math.Max(right, column + 1), Math.Max(bottom, row + 1));
                    }
                }
                new float[] { 0, left, top, right, bottom }.CopyTo(rows, number * 5);
            }
            return (Sample) new MultiSample(new Dictionary<string, Tensor> { ["image"] = Tensor.FromArray([.. image, .. image, .. image], 3, 64, 64) },
                new Dictionary<string, Tensor> { ["objects"] = Tensor.FromArray(rows, 2, 5), ["masks"] = Tensor.FromArray(numbers, 64, 64) });
        })]);
    }

    /// <summary>A small network learns the shapes of touching discs, and keeps them apart.</summary>
    [Fact]
    public void LearnsSeparateShapes() {
        Tensor.Seed(1);
        Subset<Sample>[] parts = DatasetSplit.Random(Discs(160), new Random(1), 0.8, 0.2);
        MaskDetector model = new(new Detector(Backbone(), 1, 16), 8, 16);
        EpochResult result = new Trainer(model, new MaskDetectionLoss(), new AdamW(0.004f), new TrainingOptions {
            Epochs = 10, ClipNorm = 10, Schedule = Schedulers.WarmupCosine(0.004, 12), Metrics = [new OutputMetric("objects", DetectionPrecision.AtHalf()), MaskPrecision.AtHalf(), MaskPrecision.Strict()]
        }).Fit(new DataLoader(parts[0], 8, shuffle: true, collate: Collate.Boxes), new DataLoader(parts[1], 16, collate: Collate.Boxes))[^1];
        Assert.True(result.Metrics["mask map50"] > 0.85, string.Join(", ", result.Metrics));
        Assert.True(result.Metrics["mask map"] > 0.5, string.Join(", ", result.Metrics));
        int pairs = 0;
        foreach (Sample sample in Enumerable.Range(0, parts[1].Count).Select(i => parts[1][i])) {
            List<Detection> found = model.Find(sample.Input.Unsqueeze(0), 0.4f);
            if (found.Count is 2) {
                pairs++;
                float[] first = found[0].Mask!.ToArray(), second = found[1].Mask!.ToArray();
                int both = Enumerable.Range(0, first.Length).Count(i => first[i] > 0 && second[i] > 0);
                Assert.True(both < 0.15 * Math.Min(first.Sum(), second.Sum()), $"{both} pixels belong to both objects");
            }
        }
        Assert.True(pairs > parts[1].Count / 2, $"both objects were found in {pairs} of {parts[1].Count} images");
    }
}
