using System.Globalization;
using System.IO.Compression;
using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Marks objects pixel by pixel, once with a network from nothing and once with a pretrained start.</summary>
static class SegmentationSample {
    /// <summary>Street photos with pedestrians, made by the universities of Pennsylvania and Fudan. They are downloaded from their site when needed and not passed on.</summary>
    /// <param name="folder">Where to keep them, or null for the usual place.</param>
    /// <returns>The folder with PNGImages and PedMasks.</returns>
    public static string Pedestrians(string? folder = null) {
        folder ??= Download.DefaultFolder("pennfudan");
        string unpacked = Path.Combine(folder, "PennFudanPed");
        if (!Directory.Exists(unpacked)) {
            string archive = Download.Fetch(folder, "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip", "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2", allowed: true);
            ZipFile.ExtractToDirectory(archive, folder);
        }
        return unpacked;
    }

    /// <summary>Runs the sample.</summary>
    /// <param name="arguments">Number of epochs, image size, and optionally a folder with photos and one with masks that hold class numbers. Without them, it uses the pedestrians.</param>
    public static void Run(string[] arguments) {
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0]) : 10, size = arguments.Length > 1 ? int.Parse(arguments[1]) : 192;
        if (arguments.Length is 3) {
            throw new ArgumentException("Name also the folder with the masks.");
        }
        string root = arguments.Length > 3 ? arguments[2] : Pedestrians();
        MaskFolder photos = arguments.Length > 3 ? new(root, arguments[3]) : new(Path.Combine(root, "PNGImages"), Path.Combine(root, "PedMasks"), MaskKind.ObjectNumbers, maskEnding: "_mask");
        using PackedDataset packed = PackedDataset.Create(Path.Combine(root, $"masks{size}.pack"), photos, new ResizeShortSide(size * 5 / 4, OnlyShrink: true).OnMask(), compact: true);
        int classCount = 1 + (int) Enumerable.Range(0, packed.Count).Max(index => packed[index].Target.Max().Item());
        Subset<Sample>[] parts = DatasetSplit.Random(packed, new Random(1), 0.8, 0.2);
        ITransform augment = new Compose(new RandomResizedCrop(size, size, SmallestShare: 0.4f), new RandomHorizontalFlip(), new ColorJitter(0.2f, 0.2f, 0.2f));
        DataLoader training = new(parts[0], 8, shuffle: true, transform: augment.OnMask(), workers: 4), validation = new(parts[1], 8, transform: new Resize(size, size).OnMask());
        Console.WriteLine($"{parts[0].Count} photos for training and {parts[1].Count} for validation, {classCount} classes with the background");

        string report = Path.Combine(root, "segment.html");
        Tensor.Seed(1);
        double scratch = Train("From nothing", new UNet(classCount, filters: 16), epochs);
        Tensor.Seed(1);
        Sequential backbone = Pretrained.ResNet18(head: false, download: true);
        backbone.FreezeUntil("stage1");
        double pretrained = Train("From ResNet-18", UNet.On(backbone, classCount), epochs, new HtmlReport(report, "Segmentation from ResNet-18") {
            Examples = new MapDataset<Sample, Sample>(parts[1], sample => new Resize(size, size).OnMask()(sample, new Random(0)))
        });
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\nBest mean overlap: {scratch:P1} from nothing, {pretrained:P1} from ResNet-18\nReport: {report}"));

        double Train(string name, Module model, int epochs, params Callback[] callbacks) {
            Console.WriteLine($"\n{name}:");
            Trainer trainer = new(model, new PixelOverlapLoss(), new AdamW(0.001f), new TrainingOptions {
                Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.001, training.BatchCount), Metrics = [ConfusionMetric.MeanIou(classCount), .. classCount is 2 ? (Metric[]) [ConfusionMetric.Iou(2, 1, "iou objects")] : []],
                Callbacks = [new ProgressBar(), .. callbacks]
            });
            return trainer.Fit(training, validation).Max(result => result.Metrics["iou"]);
        }
    }
}
