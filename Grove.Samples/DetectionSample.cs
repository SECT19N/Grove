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
    /// <param name="arguments">"masks" to also find the shape of each pedestrian, number of epochs, image size, and optionally a folder with photos, one with YOLO text files, and the class names with commas in between. Without them, it uses the pedestrians.</param>
    public static void Run(string[] arguments) {
        bool withMasks = arguments is ["masks", ..];
        if (withMasks) {
            arguments = arguments[1..];
        }
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0]) : 20, size = arguments.Length > 1 ? int.Parse(arguments[1]) : 256;
        if (arguments.Length is 3 or 4) {
            throw new ArgumentException("Name the folder with photos, the folder with text files, and the classes.");
        }
        string root = arguments.Length > 4 ? arguments[2] : SegmentationSample.Pedestrians();
        DetectionDataset photos = arguments.Length > 4 ? DetectionDataset.FromYolo(root, arguments[3], arguments[4].Split(','))
            : DetectionDataset.FromMasks(Path.Combine(root, "PNGImages"), Path.Combine(root, "PedMasks"), "pedestrian", maskEnding: "_mask");
        if (withMasks) {
            photos = photos.WithMasks();
        }
        using PackedDataset packed = PackedDataset.Create(Path.Combine(root, $"{(withMasks ? "shapes" : "boxes")}{size}.pack"), photos, new ResizeShortSide(size * 5 / 4, OnlyShrink: true).OnBoxes(), compact: true);
        Subset<Sample>[] parts = DatasetSplit.Random(packed, new Random(1), 0.8, 0.2);
        Console.WriteLine($"{parts[0].Count} photos for training and {parts[1].Count} for validation. Classes: {string.Join(", ", photos.Classes)}");

        ITransform augment = new Compose(new RandomResizedCrop(size, size, SmallestShare: 0.4f), new RandomHorizontalFlip(), new ColorJitter(0.3f, 0.3f, 0.3f)), prepare = new Resize(size, size);
        DataLoader training = new(parts[0], 8, shuffle: true, collate: Collate.Boxes, workers: 4, transform: TransformExtensions.Mosaic(parts[0], size, size, 0.3f, otherwise: augment));
        DataLoader validation = new(parts[1], 8, collate: Collate.Boxes, transform: prepare.OnBoxes());

        Tensor.Seed(1);
        Sequential backbone = Pretrained.ResNet18(head: false, download: true);
        backbone.FreezeUntil("stage1");
        Detector detector = new(backbone, photos.Classes.Length);
        Module model = withMasks ? new MaskDetector(detector) : detector;
        string name = withMasks ? "detect-masks" : "detect", report = Path.Combine(root, $"{name}.html"), best = Path.Combine(root, $"{name}.safetensors");
        Metric[] metrics = [DetectionPrecision.AtHalf(), DetectionPrecision.Strict()];
        if (withMasks) {
            metrics = [.. metrics.Select(metric => new OutputMetric(DetectionOutput.Objects, metric)), MaskPrecision.AtHalf(), MaskPrecision.Strict()];
        }
        Trainer trainer = new(model, withMasks ? new MaskDetectionLoss() : new DetectionLoss(), new AdamW(0.001f), new TrainingOptions {
            Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.001, 2 * training.BatchCount), ClipNorm = 10, Metrics = metrics,
            Callbacks = [new ProgressBar(), new HtmlReport(report, "Finding objects") { Classes = photos.Classes, Examples = new MapDataset<Sample, Sample>(parts[1], sample => prepare.OnBoxes()(sample, new Random(0))) }]
        });
        EpochResult last = trainer.Fit(training, validation)[^1];
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\nPrecision after {last.Epoch} epochs: {string.Join(", ", last.Metrics.Select(entry => $"{entry.Key} {entry.Value.ToString("F3", CultureInfo.InvariantCulture)}"))}\nReport: {report}"));

        IO.ModelFile.Save(best, model);
        Module loaded = IO.ModelFile.Load(best);
        Tensor image = prepare.Apply(parts[1][0].Input, new Random(0));
        foreach (Detection found in loaded is MaskDetector shapes ? shapes.Find(image.Unsqueeze(0)) : ((Detector) loaded).Find(image.Unsqueeze(0))) {
            string area = found.Mask is Tensor mask ? $", {mask.Sum().Item():F0} pixels" : "";
            Console.WriteLine($"  {photos.Classes[found.Class]} {found.Score:P0} at {string.Join(", ", found.Box.Select(value => value.ToString("F0")))}{area}");
        }
    }
}
