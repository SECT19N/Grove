using System.Globalization;
using Grove.Backends.OpenCl;
using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Trains the same network on the CPU and on the graphics chip.</summary>
static class GraphicsSample {
    /// <summary>Trains a small ResNet twice on a part of CIFAR-10 and compares time and accuracy.</summary>
    /// <param name="arguments">Data folder and number of epochs, both optional.</param>
    public static void Run(string[] arguments) {
        if (!OpenCl.IsAvailable) {
            throw new ArgumentException("This computer has no graphics chip with an OpenCL driver.");
        }
        string folder = arguments.Length > 0 ? arguments[0] : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Grove", "cifar");
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1]) : 5;
        LabelledImages all = BuiltInDatasets.Cifar10(folder, training: true, download: true), test = BuiltInDatasets.Cifar10(folder, training: false, download: true);
        IDataset<Sample> training = DatasetSplit.Random(all, new Random(1), 0.2, 0.8)[0];

        List<string> results = [];
        foreach (OpenCl? device in new[] { null, OpenCl.Default }) {
            string name = device?.Name ?? "CPU";
            Console.WriteLine($"\n{name}, {training.Count} photos:");
            using IDisposable use = Device.Use(device);
            Tensor.Seed(1);
            Module model = Networks.ResNet(10, [1, 1, 1], filters: 32);
            DataLoader loader = new(training, 64, shuffle: true, transform: new RandomCrop(32, 32, Border: 4).OnInput(), workers: 4);
            List<EpochResult> epochResults = new Trainer(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions {
                Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.003, 100), Metrics = [new Accuracy()], Callbacks = [new ProgressBar()]
            }).Fit(loader, new DataLoader(test, 256, workers: 4));
            results.Add(string.Create(CultureInfo.InvariantCulture, $"{name,-30} {epochResults[^1].Metrics["accuracy"]:P1} after {epochResults.Sum(result => result.Duration.TotalSeconds):F0} s"));
        }
        Console.WriteLine();
        results.ForEach(Console.WriteLine);
    }
}
