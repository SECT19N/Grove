using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Diagnostics;
using Grove.IO;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Convolutional networks on images.</summary>
static class ImageSamples {
    /// <summary>Handwritten digits.</summary>
    /// <param name="arguments">Data folder and number of epochs, both optional.</param>
    public static void Mnist(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0]
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Grove", "mnist");
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1]) : 3;
        Console.WriteLine($"Data: {folder}");
        LabelledImages training = BuiltInDatasets.Mnist(folder, training: true, download: true), test = BuiltInDatasets.Mnist(folder, training: false, download: true);

        Tensor.Seed(1);
        Module model = Networks.LeNet(10);
        Console.WriteLine(model.Summary(Tensor.Zeros(1, 1, 28, 28)));
        DataLoader loader = new(training, 64, shuffle: true, transform: new RandomCrop(28, 28, Border: 2).OnInput(), workers: 4);
        CrossEntropyLoss loss = new();
        RateTrial trial = LearningRateFinder.Run(model, loss, () => new AdamW(), loader);
        double rate = trial.Suggestion ?? 0.001;
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{(trial.Suggestion is null ? "No clear suggestion, so the usual learning rate" : "Suggested learning rate")}: {rate:G2}"));
        HtmlReport report = new(Path.Combine(folder, "report.html"), "MNIST with LeNet") {
            Classes = test.Classes, Examples = test, SampleInput = Tensor.Zeros(1, 1, 28, 28), Settings = new Dictionary<string, string> { ["batch size"] = "64" }
        };
        report.With("Learning rate sweep", trial.ToChart).With("Learning rates", trial.ToRunsChart);
        Console.WriteLine($"Report: {Path.Combine(folder, "report.html")}");
        Trainer trainer = new(model, loss, new AdamW(), new TrainingOptions {
            Epochs = epochs, Schedule = Schedulers.WarmupCosine(rate, 200), Metrics = [new Accuracy(), ConfusionMetric.MacroF1(10)], Callbacks = [new ProgressBar(), report]
        });
        trainer.Fit(loader, new DataLoader(test, 256, workers: 4));

        Sample batch = new DataLoader(test, 256, shuffle: true).First();
        LossLandscape landscape = LossLandscape.Compute(model, loss, batch.Input, batch.Target, new Random(1), points: 21);
        report.Add(trainer, landscape.ToSurface());
        report.Add(trainer, landscape.ToContour());
    }

    /// <summary>Any folder with one subfolder of images per class.</summary>
    /// <param name="arguments">Folder, and optionally the image size, the number of epochs, and which folder names the class: top, last or path.</param>
    public static void OwnImages(string[] arguments) {
        if (arguments.Length is 0) {
            throw new ArgumentException("Name a folder that has one subfolder of JPEG, PNG or BMP files per class.");
        }
        int size = arguments.Length > 1 ? int.Parse(arguments[1]) : 64, epochs = arguments.Length > 2 ? int.Parse(arguments[2]) : 20;
        ImageFolder images = new(arguments[0], classOf: ClassOf(arguments.Length > 3 ? arguments[3] : "top"), shortSide: size * 3 / 2);
        Console.WriteLine($"{images.Count} images in {images.Classes.Length} classes: {string.Join(", ", images.Classes)}");
        if (images.Skipped.Count > 0) {
            Console.WriteLine($"Warning: {images.Skipped.Count} images are not used, because of their format or place. The first one: {images.Skipped[0]}");
        }

        using PackedDataset packed = Pack(images, arguments[0], size * 3 / 2);

        // Only the training part is augmented. Validation images are just resized.
        Subset<Sample>[] parts = DatasetSplit.Stratified(packed, images.Labels, new Random(1), 0.8, 0.2);
        ITransform augment = new Compose(new RandomResizedCrop(size, size, SmallestShare: 0.5f), new RandomHorizontalFlip(), new ColorJitter(0.2f, 0.2f, 0.2f), new RandomErasing(0.25f));
        DataLoader training = new(parts[0], 32, shuffle: true, transform: augment.OnInput(), workers: 4);
        DataLoader validation = new(parts[1], 32, transform: new Resize(size, size).OnInput(), workers: 4);
        if (validation.BatchCount is 0) {
            throw new ArgumentException("There are too few images. Use at least a few dozen per class.");
        }

        Tensor.Seed(1);
        string best = Path.Combine(arguments[0], "best.safetensors");
        Module model = Networks.Cnn(images.Classes.Length);
        ConfusionMetric f1 = ConfusionMetric.MacroF1(images.Classes.Length);
        HtmlReport report = new(Path.Combine(arguments[0], "report.html"), $"Images in {Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(arguments[0])))}") {
            Classes = images.Classes, Examples = new MapDataset<Sample, Sample>(parts[1], sample => new Resize(size, size).OnInput()(sample, new Random(0))), SampleInput = Tensor.Zeros(1, 3, size, size),
            Settings = new Dictionary<string, string> { ["images"] = $"{images.Count}", ["image size"] = $"{size}", ["batch size"] = "32" }
        };
        Console.WriteLine($"Report: {Path.Combine(arguments[0], "report.html")}");
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions {
            Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.003, training.BatchCount), Metrics = [new Accuracy(), f1],
            Callbacks = [new ProgressBar(), report, new SaveBest(best, "accuracy", higherIsBetter: true)]
        });
        trainer.Fit(training, validation);
        Checkpoint.Load(best, model);
        trainer.Evaluate(validation);
        Console.WriteLine($"Best model saved as {best}. Right answers per class:");
        for (int index = 0; index < images.Classes.Length; index++) {
            int total = Enumerable.Range(0, images.Classes.Length).Sum(other => f1.Counts[index, other]);
            Console.WriteLine($"  {images.Classes[index]}: {f1.Counts[index, index]} of {total}");
        }
    }

    /// <summary>Shrinks all images once and keeps them in one file, so later epochs and later runs start at once.</summary>
    /// <param name="images">The images.</param>
    /// <param name="folder">Where to write the file.</param>
    /// <param name="shortSide">New length of the shorter side.</param>
    /// <returns>The shrunk images.</returns>
    public static PackedDataset Pack(ImageFolder images, string folder, int shortSide) => PackedDataset.Create(
        Path.Combine(folder, $"images{shortSide}.pack"), images, new ResizeShortSide(shortSide, OnlyShrink: true).OnInput(), compact: true, done => Console.WriteLine($"  {done} of {images.Count} images packed"));

    /// <summary>Which folder names the class of an image.</summary>
    /// <param name="choice">One of: top, last, path.</param>
    /// <returns>The function for <see cref="ImageFolder"/>.</returns>
    public static Func<string, string?> ClassOf(string choice) => choice switch {
        "top" => ImageFolder.TopFolder,
        "last" => ImageFolder.LastFolder,
        "path" => ImageFolder.FolderPath,
        _ => throw new ArgumentException($"'{choice}' is not one of: top, last, path.")
    };
}
