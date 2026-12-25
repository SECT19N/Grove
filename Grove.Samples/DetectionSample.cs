using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Finds objects and draws boxes around them.</summary>
static class DetectionSample {
    /// <summary>Runs the sample.</summary>
    /// <param name="arguments">Number of epochs, image size, and optionally a folder with photos, one with YOLO text files, and the class names with commas in between. Without them, it uses the pedestrians.</param>
    public static void Run(string[] arguments) {
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0]) : 20, size = arguments.Length > 1 ? int.Parse(arguments[1]) : 256;
        if (arguments.Length is 3 or 4) {
            throw new ArgumentException("Name the folder with photos, the folder with text files, and the classes.");
        }
        string root = arguments.Length > 4 ? arguments[2] : SegmentationSample.Pedestrians();
        DetectionDataset photos = arguments.Length > 4 ? DetectionDataset.FromYolo(root, arguments[3], arguments[4].Split(','))
            : DetectionDataset.FromMasks(Path.Combine(root, "PNGImages"), Path.Combine(root, "PedMasks"), "pedestrian", maskEnding: "_mask");
        using PackedDataset packed = PackedDataset.Create(Path.Combine(root, $"boxes{size}.pack"), photos, new ResizeShortSide(size * 5 / 4, OnlyShrink: true).OnBoxes(), compact: true);
        Subset<Sample>[] parts = DatasetSplit.Random(packed, new Random(1), 0.8, 0.2);
        Console.WriteLine($"{parts[0].Count} photos for training and {parts[1].Count} for validation. Classes: {string.Join(", ", photos.Classes)}");

        ITransform augment = new Compose(new RandomResizedCrop(size, size, SmallestShare: 0.4f), new RandomHorizontalFlip(), new ColorJitter(0.3f, 0.3f, 0.3f)), prepare = new Resize(size, size);
        DataLoader training = new(parts[0], 8, shuffle: true, collate: Collate.Boxes, workers: 4, transform: TransformExtensions.Mosaic(parts[0], size, size, 0.3f, otherwise: augment));
        DataLoader validation = new(parts[1], 8, collate: Collate.Boxes, transform: prepare.OnBoxes());

        Tensor.Seed(1);
        Sequential backbone = Pretrained.ResNet18(head: false, download: true);
        backbone.FreezeUntil("stage1");
        Detector model = new(backbone, photos.Classes.Length);
        string report = Path.Combine(root, "detect.html"), best = Path.Combine(root, "detector.safetensors");
        Trainer trainer = new(model, new DetectionLoss(), new AdamW(0.001f), new TrainingOptions {
            Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.001, 2 * training.BatchCount), ClipNorm = 10, Metrics = [DetectionPrecision.AtHalf(), DetectionPrecision.Strict()],
            Callbacks = [new ProgressBar(), new HtmlReport(report, "Finding objects") { Classes = photos.Classes, Examples = new MapDataset<Sample, Sample>(parts[1], sample => prepare.OnBoxes()(sample, new Random(0))) }]
        });
        EpochResult last = trainer.Fit(training, validation)[^1];
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\nPrecision at half overlap {last.Metrics["map50"]:F3}, strict {last.Metrics["map"]:F3}\nReport: {report}"));

        IO.ModelFile.Save(best, model);
        Detector loaded = (Detector) IO.ModelFile.Load(best);
        Tensor image = prepare.Apply(parts[1][0].Input, new Random(0));
        foreach (Detection found in loaded.Find(image.Unsqueeze(0))) {
            Console.WriteLine($"  {photos.Classes[found.Class]} {found.Score:P0} at {string.Join(", ", found.Box.Select(value => value.ToString("F0")))}");
        }
    }
}
