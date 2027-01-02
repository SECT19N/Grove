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
    /// <summary>All networks by name, for images of a given size.</summary>
    static readonly (string Name, Func<bool, int, Sequential> Create)[] Backbones = [
        ("resnet18", (head, _) => Pretrained.ResNet18(head, download: true)), ("resnet34", (head, _) => Pretrained.ResNet34(head, download: true)), ("resnet50", (head, _) => Pretrained.ResNet50(head, download: true)),
        ("efficientnet", (head, _) => Pretrained.EfficientNetB0(head, download: true)), ("mobilenet", (head, _) => Pretrained.MobileNetV3(head, download: true)),
        ("convnext", (head, _) => Pretrained.ConvNextAtto(head, download: true)), ("vit", (head, size) => Pretrained.VitTiny(head, size, download: true))
    ];

    static (string Name, Func<bool, int, Sequential> Create)[] Choose(string name) => name is "all" ? Backbones
        : Backbones.Any(entry => entry.Name == name) ? Array.FindAll(Backbones, entry => entry.Name == name)
        : throw new ArgumentException($"There is no network '{name}'. Choose all or one of {string.Join(", ", Backbones.Select(entry => entry.Name))}.");

    static double CountMillions(Module model) => model.Parameters().Sum(parameter => (double) parameter.Shape.Aggregate(1, (a, b) => a * b)) / 1e6;

    /// <summary>Names what is in photos.</summary>
    /// <param name="arguments">Image files, and optionally first the name of a network, or "all".</param>
    public static void Recognize(string[] arguments) {
        if (arguments.Length is 0) {
            throw new ArgumentException($"Name one or more images ({string.Join(" ", ImageFile.Extensions)}).");
        }
        bool isNamed = arguments[0] is "all" || Backbones.Any(entry => entry.Name == arguments[0]);
        (string Name, Func<bool, int, Sequential> Create)[] chosen = Choose(isNamed ? arguments[0] : "resnet18");
        string[] names = Pretrained.ImageNetClasses(download: true);
        using IDisposable pause = Autograd.NoGrad();
        ITransform prepare = new Compose(new ResizeShortSide(256), new CenterCrop(224, 224));
        foreach ((string name, Func<bool, int, Sequential> create) in chosen) {
            Module model = create(true, 224);
            model.SetTraining(false);
            Console.WriteLine($"{name}, {CountMillions(model):F1} million weights");
            foreach (string path in arguments.Skip(isNamed ? 1 : 0)) {
                Tensor image = prepare.Apply(ImageFile.Read(path, 3), new Random(0)).Unsqueeze(0);
                model.Forward(image);                                           // the first run is slower
                long start = Stopwatch.GetTimestamp();
                float[] chances = Activations.Softmax(model.Forward(image), 1).ToArray();
                Console.WriteLine($"  {Path.GetFileName(path)} in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms: " + string.Join(", ", Enumerable.Range(0, names.Length).OrderByDescending(id => chances[id]).Take(3).Select(id => $"{names[id]} {chances[id]:P0}")));
            }
        }
    }

    /// <summary>Draws where a network looks, with the main methods or with all variations. The pictures land in the current folder, such as heatmap-resnet18-gradcam.png.</summary>
    /// <param name="arguments">Image file, and optionally the name of a network, the number of the class to explain or "best", and "all" for the slower variations too.</param>
    public static void DrawHeatmaps(string[] arguments) {
        if (arguments.Length is 0) {
            throw new ArgumentException($"Name an image ({string.Join(" ", ImageFile.Extensions)}).");
        }
        (string name, Func<bool, int, Sequential> create) = Choose(arguments.Length > 1 ? arguments[1] : "resnet18")[0];
        int? classId = arguments.Length > 2 && arguments[2] is not "best" ? int.Parse(arguments[2]) : null;
        string[] names = Pretrained.ImageNetClasses(download: true);
        Module model = create(true, 224);
        Tensor photo = new Compose(new ResizeShortSide(256), new CenterCrop(224, 224)).Apply(ImageFile.Read(arguments[0], 3), new Random(0));
        Draw("gradcam", () => Heatmaps.GradCam(model, photo, classId));
        Draw("gradients", () => Heatmaps.IntegratedGradients(model, photo, classId));
        Draw("occlusion", () => Heatmaps.Occlusion(model, photo, classId));
        if (name is "vit") {
            Draw("rollout", () => Heatmaps.AttentionRollout(model, photo));
            Draw("gradient-rollout", () => Heatmaps.GradientRollout(model, photo, classId));
        }
        if (arguments.Length > 3 && arguments[3] is "all") {
            Draw("gradcam-plusplus", () => Heatmaps.GradCamPlusPlus(model, photo, classId));
            Draw("layercam", () => Heatmaps.LayerCam(model, photo, classId));
            Draw("scorecam", () => Heatmaps.ScoreCam(model, photo, classId));
            Draw("eigencam", () => Heatmaps.EigenCam(model, photo));
            Draw("smoothgrad", () => Heatmaps.SmoothGrad(model, photo, classId));
            Draw("gradients-blurred", () => Heatmaps.IntegratedGradients(model, photo, classId, baseline: Baselines.Blurred(photo)));
            Draw("xrai", () => Heatmaps.Xrai(model, photo, classId));
            Draw("occlusion-blurred", () => Heatmaps.Occlusion(model, photo, classId, cover: Cover.Blur));
            Draw("rise", () => Heatmaps.Rise(model, photo, classId));
            Draw("lime", () => Heatmaps.Lime(model, photo, classId));
            Draw("shap", () => Heatmaps.Shap(model, photo, classId));
            if (name is "vit") {
                Draw("flow", () => Heatmaps.AttentionFlow(model, photo));
            }
        }

        void Draw(string method, Func<Heatmap> compute) {
            long start = Stopwatch.GetTimestamp();
            Heatmap map = compute();
            string file = $"heatmap-{name}-{method}.png";
            ImageFile.WritePng(file, map.Over(photo));
            Console.WriteLine($"{file} in {Stopwatch.GetElapsedTime(start).TotalSeconds:F1} s{(map.ClassId is int id ? $", for {names[id]}" : "")}");
        }
    }

    /// <summary>Trains on a small image folder, once from nothing and once starting from pretrained weights. It can also compare all pretrained networks.</summary>
    /// <param name="arguments">Folder, and optionally the number of epochs, the image size, which folder names the class (top, last or path), and the pretrained networks to compare, such as "nothing,resnet18,vit", or "all".</param>
    public static void FineTune(string[] arguments) {
        if (arguments.Length is 0) {
            throw new ArgumentException("Name a folder that has one subfolder of images per class.");
        }
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1]) : 5, size = arguments.Length > 2 ? int.Parse(arguments[2]) : 160;
        ImageFolder images = new(arguments[0], classOf: ImageSamples.ClassOf(arguments.Length > 3 ? arguments[3] : "top"), shortSide: size * 3 / 2);
        using PackedDataset packed = ImageSamples.Pack(images, arguments[0], size * 3 / 2);
        Subset<Sample>[] parts = DatasetSplit.Stratified(packed, images.Labels, new Random(1), 0.7, 0.3);
        ITransform augment = new Compose(new RandomResizedCrop(size, size, SmallestShare: 0.4f), new RandomHorizontalFlip());
        ITransform prepare = new Compose(new ResizeShortSide(size * 8 / 7), new CenterCrop(size, size));
        DataLoader Loader(int part) => new(parts[part], 16, shuffle: part is 0, transform: (part is 0 ? augment : prepare).OnInput(), workers: 4);
        Console.WriteLine($"{parts[0].Count} images for training and {parts[1].Count} for validation, in {images.Classes.Length} classes");

        string network = arguments.Length > 4 ? arguments[4] : "nothing,resnet18";
        List<(string Name, double Accuracy, double Seconds, double Weights)> results = [];
        string[] starts = network is "all" ? ["nothing", .. Backbones.Select(entry => entry.Name)] : network.Split(',');
        if (starts.Contains("nothing")) {
            Tensor.Seed(1);
            Console.WriteLine("\nFrom nothing:");
            results.Add(Train("nothing", Networks.ResNet(images.Classes.Length, smallImages: false), new AdamW(0.001f)));
        }
        foreach ((string name, Func<bool, int, Sequential> create) in starts.Where(start => start is not "nothing").SelectMany(Choose)) {
            Tensor.Seed(1);
            Console.WriteLine($"\nFrom {name}:");
            Sequential backbone = create(false, size);
            string[] stages = [.. backbone.Children.Select(child => child.Name).Where(part => part.StartsWith("stage", StringComparison.Ordinal))];
            string lastFixed = stages[stages.Length / 2 - 1];                    // edges and textures are useful for any photo
            backbone.FreezeUntil(lastFixed);
            Module[] later = [.. backbone.Children.SkipWhile(child => child.Name != lastFixed).Skip(1).Select(child => child.Value)];
            Module model = new Sequential(backbone, new Dense(images.Classes.Length));
            Console.WriteLine(model.Summary(Tensor.Zeros(1, 3, size, size)));
            results.Add(Train(name, model, new AdamW(0.001f), new UnfreezeLater(epochs / 2, rateScale: 0.1f, later)));
        }
        Console.WriteLine($"\n{"Start",-14} {"Best accuracy",14} {"Million weights",16} {"Training",10}");
        foreach ((string name, double accuracy, double seconds, double weights) in results) {
            Console.WriteLine($"{name,-14} {accuracy,14:P1} {weights,16:F1} {seconds,8:F0} s");
        }

        (string, double, double, double) Train(string name, Module model, Optimizer optimizer, params Callback[] callbacks) {
            long start = Stopwatch.GetTimestamp();
            Trainer trainer = new(model, new CrossEntropyLoss(), optimizer, new TrainingOptions { Epochs = epochs, Metrics = [new Accuracy()], Callbacks = [new ProgressBar(), .. callbacks] });
            List<EpochResult> history = trainer.Fit(Loader(0), Loader(1));
            return (name, history.Max(result => result.Metrics["accuracy"]), Stopwatch.GetElapsedTime(start).TotalSeconds, CountMillions(model));
        }
    }
}
