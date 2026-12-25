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
}
