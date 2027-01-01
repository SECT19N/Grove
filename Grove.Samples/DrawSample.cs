using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Learns to draw the handwritten digits that are asked for, with a diffusion model.</summary>
static class DrawSample {
    const int BatchSize = 64, PerDigit = 8, Classes = 10, Size = 28, SampleSteps = 50;
    const float Strength = 2;

    /// <summary>Trains, draws a row of each digit into an image file, and lets another network read the drawings.</summary>
    /// <param name="arguments">Image file, number of updates, and data folder. All optional.</param>
    public static void Run(string[] arguments) {
        string path = arguments.Length > 0 ? arguments[0] : "digits.png";
        int updates = arguments.Length > 1 ? int.Parse(arguments[1], CultureInfo.InvariantCulture) : 2000;
        string folder = arguments.Length > 2 ? arguments[2] : Download.DefaultFolder("mnist");
        LabelledImages digits = BuiltInDatasets.Mnist(folder, training: true, download: true);
        Tensor.Seed(1);
        Random random = new(1);
        ClassConditioned network = new(new TimeConditioned(new UNet(1, filters: 16, depth: 3, groupNorm: true)), Classes);
        Diffusion process = new(network.Forward, steps: 200, cosine: true, velocity: true);
        Train(network, process, digits, updates, random);

        Tensor wanted = Rows(PerDigit);
        WriteSheet(path, process.Sample([wanted.Size(0), 1, Size, Size], SampleSteps, wish: wanted, strength: Strength));
        Console.WriteLine($"A row of each digit: {Path.GetFullPath(path)}");

        // Real digits, whose lower half is drawn again. The upper half stays.
        Tensor real = Tensor.Stack(0, [.. Enumerable.Range(0, Classes).SelectMany(digit => Enumerable.Range(0, digits.Count).Where(i => digits.Labels[i] == digit).Take(PerDigit)).Select(i => digits[i].Input)]) * 2f - 1f;
        Tensor lower = Tensor.Cat(2, Tensor.Zeros(1, 1, Size / 2, Size), Tensor.Ones(1, 1, Size / 2, Size));
        string changed = Path.ChangeExtension(path, null) + "-lower-half" + Path.GetExtension(path);
        WriteSheet(changed, process.Redraw(real, change: 1, mask: lower, SampleSteps, wish: wanted, strength: Strength));
        Console.WriteLine($"Real digits with a new lower half: {Path.GetFullPath(changed)}");
        Measure(process, digits, BuiltInDatasets.Mnist(folder, training: false, download: true));
    }

    static void Train(Module network, Diffusion process, LabelledImages digits, int updates, Random random) {
        AdamW optimizer = new(0.002f);
        network.Build(Tensor.Zeros(1, 1, Size, Size));
        Parameter[] weights = [.. network.Parameters()];
        Tensor[] averages = Array.ConvertAll(weights, weight => weight.Value.Detach());
        Stopwatch watch = Stopwatch.StartNew();
        double sum = 0;
        for (int update = 1; update <= updates; update++) {
            optimizer.LearningRate = (float) Schedulers.WarmupCosine(0.002, 50)(update - 1, updates);
            Sample[] batch = [.. Enumerable.Range(0, BatchSize).Select(_ => digits[random.Next(digits.Count)])];
            network.ZeroGrad();
            Tensor loss = process.Loss(Tensor.Stack(0, Array.ConvertAll(batch, sample => sample.Input)) * 2f - 1f, random, Tensor.Stack(0, Array.ConvertAll(batch, sample => sample.Target)));      // from -1 to 1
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
    }

    /// <summary>A network that learned to read real digits says how many drawings show what was asked for.</summary>
    static void Measure(Diffusion process, LabelledImages training, LabelledImages test) {
        const int Each = 30;
        Module reader = Networks.LeNet(Classes);
        Trainer trainer = new(reader, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Epochs = 2, Schedule = Schedulers.WarmupCosine(0.003, 200), Metrics = [new Accuracy()] });
        trainer.Fit(new DataLoader(training, 64, shuffle: true, workers: 4));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\nLeNet reads {trainer.Test(new DataLoader(test, 256, workers: 4)).Metrics["accuracy"]:P1} of the real test digits, and of {Each * Classes} drawings:"));
        Report("real digits", Tensor.Stack(0, [.. Enumerable.Range(0, Classes).SelectMany(digit => Enumerable.Range(0, test.Count).Where(i => test.Labels[i] == digit).Take(Each)).Select(i => test[i].Input)]));
        foreach (float strength in (float[]) [0, 1, 2, 3, 5]) {
            Tensor.Seed(2);                                                        // the same noise for each strength
            Stopwatch watch = Stopwatch.StartNew();
            Tensor drawn = process.Sample([Each * Classes, 1, Size, Size], SampleSteps, wish: Rows(Each), strength: strength);
            Report(string.Create(CultureInfo.InvariantCulture, $"strength {strength}, {watch.Elapsed.TotalSeconds:F0} s"), ((drawn + 1f) / 2f).Clamp(0, 1));
        }

        void Report(string name, Tensor images) {
            using IDisposable pause = Autograd.NoGrad();
            float[] scores = reader.Forward(images).ToArray();
            int right = Enumerable.Range(0, Each * Classes).Count(i => scores.AsSpan(i * Classes, Classes).IndexOf(scores.AsSpan(i * Classes, Classes).ToArray().Max()) == i / Each);
            // How far the drawings of one digit are from their mean. Less means that they look alike.
            Tensor groups = images.Reshape(Classes, Each, Size * Size);
            double variety = Math.Sqrt((groups - groups.Mean(1, keepDim: true)).Square().Mean().Item());
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name,-20} {(double) right / (Each * Classes),6:P0} right, variety {variety:F3}"));
        }
    }

    /// <summary>Each digit several times in a row.</summary>
    static Tensor Rows(int each) => Tensor.FromArray([.. Enumerable.Range(0, each * Classes).Select(i => (float) (i / each))], each * Classes);

    /// <summary>One row per digit. The images go from -1 to 1.</summary>
    static void WriteSheet(string path, Tensor images)
        => ImageFile.WritePng(path, ((images + 1f) / 2f).Clamp(0, 1).Reshape(Classes, PerDigit, Size, Size).Permute(0, 2, 1, 3).Reshape(1, Classes * Size, PerDigit * Size));
}
