using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Models;
using Grove.Optim;

namespace Grove.Samples;

/// <summary>Learns to draw handwritten digits with a diffusion model.</summary>
static class DrawSample {
    const int BatchSize = 64, PerRow = 8, Drawn = 32, Size = 28;

    /// <summary>Trains, and draws digits into an image file.</summary>
    /// <param name="arguments">Image file, number of updates, and data folder. All optional.</param>
    public static void Run(string[] arguments) {
        string path = arguments.Length > 0 ? arguments[0] : "digits.png";
        int updates = arguments.Length > 1 ? int.Parse(arguments[1], CultureInfo.InvariantCulture) : 2000;
        LabelledImages digits = BuiltInDatasets.Mnist(arguments.Length > 2 ? arguments[2] : Download.DefaultFolder("mnist"), training: true, download: true);
        Tensor.Seed(1);
        Random random = new(1);
        TimeConditioned network = new(new UNet(1, filters: 16, depth: 3, groupNorm: true));
        Diffusion process = new(network.Forward, steps: 200, cosine: true, velocity: true);
        AdamW optimizer = new(0.002f);
        network.Build(Tensor.Zeros(1, 1, Size, Size));
        Parameter[] weights = [.. network.Parameters()];
        Tensor[] averages = Array.ConvertAll(weights, weight => weight.Value.Detach());
        Stopwatch watch = Stopwatch.StartNew();
        double sum = 0;
        for (int update = 1; update <= updates; update++) {
            optimizer.LearningRate = (float) Schedulers.WarmupCosine(0.002, 50)(update - 1, updates);
            Tensor batch = Tensor.Stack(0, [.. Enumerable.Range(0, BatchSize).Select(_ => digits[random.Next(digits.Count)].Input)]) * 2f - 1f;           // from -1 to 1
            network.ZeroGrad();
            Tensor loss = process.Loss(batch, random);
            loss.Backward();
            optimizer.Step(weights);
            // The mean of the last weights draws much cleaner than the weights after any single update.
            float kept = Math.Min(0.995f, (1f + update) / (10 + update));
            for (int i = 0; i < weights.Length; i++) {
                averages[i] = kept * averages[i] + (1 - kept) * weights[i].Value.Detach();
            }
            sum += loss.Item();
            if (update % 100 is 0 || update == updates) {
                int count = update % 100 is 0 ? 100 : update % 100;
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"update {update,5}: loss {sum / count:F4}, {watch.Elapsed.TotalSeconds:F0} s"));
                sum = 0;
            }
        }
        foreach ((Parameter weight, Tensor average) in weights.Zip(averages)) {
            weight.Value = average;
        }
        network.SetTraining(false);
        Tensor drawn = (process.Sample([Drawn, 1, Size, Size], sampleSteps: 50) + 1f) / 2f;
        // Rows of digits below each other.
        Tensor sheet = drawn.Reshape(Drawn / PerRow, PerRow, Size, Size).Permute(0, 2, 1, 3).Reshape(1, Drawn / PerRow * Size, PerRow * Size);
        ImageFile.WritePng(path, sheet.Clamp(0, 1));
        Console.WriteLine($"{Drawn} new digits: {Path.GetFullPath(path)}");
    }
}
