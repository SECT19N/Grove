using System.Diagnostics;
using Grove.Core;
using Grove.Data;
using Grove.Diagnostics;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Networks that have already learned from many photos.</summary>
static class PretrainedSamples {
    /// <summary>Names what is in photos.</summary>
    /// <param name="arguments">Image files.</param>
    public static void Recognize(string[] arguments) {
        if (arguments.Length is 0) {
            throw new ArgumentException("Name one or more JPEG, PNG or BMP files.");
        }
        Module model = Pretrained.ResNet18(download: true);
        string[] names = Pretrained.ImageNetClasses(download: true);
        model.SetTraining(false);
        using IDisposable pause = Autograd.NoGrad();
        ITransform prepare = new Compose(new ResizeShortSide(256), new CenterCrop(224, 224));
        foreach (string path in arguments) {
            Tensor image = prepare.Apply(ImageFile.Read(path, 3), new Random(0));
            float[] chances = Activations.Softmax(model.Forward(image.Unsqueeze(0)), 1).ToArray();
            Console.WriteLine($"{Path.GetFileName(path)}: " + string.Join(", ", Enumerable.Range(0, names.Length).OrderByDescending(id => chances[id]).Take(3).Select(id => $"{names[id]} {chances[id]:P0}")));
        }
    }

    /// <summary>Trains the same network twice on a small image folder: once from nothing, and once starting from pretrained weights.</summary>
    /// <param name="arguments">Folder, and optionally the number of epochs, the image size, and which folder names the class: top, last or path.</param>
    public static void FineTune(string[] arguments) {
        if (arguments.Length is 0) {
            throw new ArgumentException("Name a folder that has one subfolder of JPEG, PNG or BMP files per class.");
        }
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1]) : 5, size = arguments.Length > 2 ? int.Parse(arguments[2]) : 160;
        ImageFolder images = new(arguments[0], classOf: ImageSamples.ClassOf(arguments.Length > 3 ? arguments[3] : "top"), shortSide: size * 3 / 2);
        using PackedDataset packed = ImageSamples.Pack(images, arguments[0], size * 3 / 2);
        Subset<Sample>[] parts = DatasetSplit.Stratified(packed, images.Labels, new Random(1), 0.7, 0.3);
        ITransform augment = new Compose(new RandomResizedCrop(size, size, SmallestShare: 0.4f), new RandomHorizontalFlip());
        ITransform prepare = new Compose(new ResizeShortSide(size * 8 / 7), new CenterCrop(size, size));
        DataLoader Loader(int part) => new(parts[part], 16, shuffle: part is 0, transform: (part is 0 ? augment : prepare).OnInput(), workers: 4);
        Console.WriteLine($"{parts[0].Count} images for training and {parts[1].Count} for validation, in {images.Classes.Length} classes");

        Tensor.Seed(1);
        Console.WriteLine("\nFrom nothing:");
        double scratch = Train(Networks.ResNet(images.Classes.Length, smallImages: false), new AdamW(0.001f));

        Console.WriteLine("\nFrom pretrained weights:");
        Sequential backbone = Pretrained.ResNet18(head: false, download: true);
        backbone.FreezeUntil("stage2");                      // edges and textures are useful for any photo
        Module model = new Sequential(backbone, new Dense(images.Classes.Length));
        Console.WriteLine(model.Summary(Tensor.Zeros(1, 3, size, size)));
        double tuned = Train(model, new AdamW(0.001f), new UnfreezeLater(epochs / 2, rateScale: 0.1f, backbone["stage3"], backbone["stage4"]));
        Console.WriteLine($"\nBest accuracy: {scratch:P1} from nothing, {tuned:P1} from pretrained weights");

        double Train(Module model, Optimizer optimizer, params Callback[] callbacks) {
            long start = Stopwatch.GetTimestamp();
            Trainer trainer = new(model, new CrossEntropyLoss(), optimizer, new TrainingOptions { Epochs = epochs, Metrics = [new Accuracy()], Callbacks = [new ProgressBar(), .. callbacks] });
            List<EpochResult> history = trainer.Fit(Loader(0), Loader(1));
            Console.WriteLine($"{Stopwatch.GetElapsedTime(start).TotalSeconds:F0} s");
            return history.Max(result => result.Metrics["accuracy"]);
        }
    }
}
