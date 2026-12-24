using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Samples;

/// <summary>LoRA and DoRA: teaches a finished model a new task with a small file of additions.</summary>
static class AdapterSample {
    /// <summary>Trains a small vision transformer on digits, then adapts it to digits that lie on their side.</summary>
    /// <param name="arguments">Data folder, optional.</param>
    public static void Run(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0] : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Grove", "mnist");
        LabelledImages training = BuiltInDatasets.Mnist(folder, training: true, download: true), test = BuiltInDatasets.Mnist(folder, training: false, download: true);
        MapDataset<Sample, Sample> turnedTraining = new(DatasetSplit.Random(training, new Random(1), 0.2, 0.8)[0], Turn), turnedTest = new(test, Turn);

        Tensor.Seed(1);
        VisionTransformer model = new(10, 7, new TransformerOptions { Features = 64, Heads = 4, Layers = 3, MaxLength = 16 });
        model.Build(Tensor.Zeros(1, 1, 28, 28));
        Console.WriteLine("Training on upright digits:");
        Fit(model, training, test, epochs: 3, rate: 0.002);
        string original = Path.Combine(folder, "digits.safetensors");
        Checkpoint.Save(original, model);
        Console.WriteLine($"Digits on their side without more training: {Accuracy(model, turnedTest):P1}");

        foreach (bool learnLength in new[] { false, true }) {
            string name = learnLength ? "DoRA" : "LoRA", path = Path.Combine(folder, $"turned-{name}.safetensors");
            Tensor.Seed(2);
            Checkpoint.Load(original, model);
            Adapters.Add(model, weight => weight.Contains("attention.") || weight.Contains("feedForward."), rank: 4, learnLength: learnLength);
            long trained = model.Parameters().Where(parameter => parameter.IsTrainable).Sum(parameter => parameter.Shape.Aggregate(1L, (product, size) => product * size)), all = model.Parameters().Sum(parameter => parameter.Shape.Aggregate(1L, (product, size) => product * size));
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\n{name} on 12,000 digits on their side, training {trained:N0} of {all:N0} weights:"));
            Fit(model, turnedTraining, turnedTest, epochs: 3, rate: 0.005);
            Adapters.Save(path, model);
            Console.WriteLine($"File: {new FileInfo(path).Length / 1024} KB instead of {new FileInfo(original).Length / 1024} KB");
            Adapters.Remove(model);
            Console.WriteLine($"Upright digits after removing it: {Accuracy(model, test):P1}");
            Adapters.Load(path, model);
            Adapters.Merge(model);
            Console.WriteLine($"Digits on their side after loading and merging it: {Accuracy(model, turnedTest):P1}");
            model.Freeze(false);
        }
    }

    static void Fit(Module model, IDataset<Sample> training, IDataset<Sample> test, int epochs, double rate)
        => new Trainer(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions {
            Epochs = epochs, Schedule = Schedulers.WarmupCosine(rate, 100), ClipNorm = 1, Metrics = [new Accuracy()], Callbacks = [new ProgressBar()]
        }).Fit(new DataLoader(training, 64, shuffle: true, workers: 4), new DataLoader(test, 256, workers: 4));

    static double Accuracy(Module model, IDataset<Sample> data)
        => new Trainer(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Epochs = 1, Metrics = [new Accuracy()] }).Test(new DataLoader(data, 256, workers: 4)).Metrics["accuracy"];

    static Sample Turn(Sample sample) => sample with { Input = sample.Input.Transpose(1, 2).Flip(2) };
}
