using System.Diagnostics;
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

/// <summary>Stores models in smaller number types and shows what that costs.</summary>
static class CompressionSample {
    static readonly NumberType[] Types = [NumberType.Float32, NumberType.Float16, NumberType.BFloat16, NumberType.Int8, NumberType.Int4, NumberType.Nf4, NumberType.Ternary];

    /// <summary>Compares size, speed and accuracy of a small CNN, and of ResNet-18 if there are photos.</summary>
    /// <param name="arguments">MNIST folder and a folder with photos, both optional.</param>
    public static void Run(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0] : Download.DefaultFolder("mnist");
        LabelledImages training = BuiltInDatasets.Mnist(folder, training: true, download: true), test = BuiltInDatasets.Mnist(folder, training: false, download: true);
        string saved = Path.Combine(folder, "compress.safetensors");
        Module plain = Train(NumberType.Float32), ternary = Train(NumberType.Ternary);
        Tensor digits = new DataLoader(test, 256).First().Input;

        Console.WriteLine("\nLeNet on 10,000 test digits");
        Console.WriteLine($"{"type",-24} {"file",9} {"256 digits",11} {"accuracy",9}");
        foreach (NumberType type in Types) {
            Report(plain, type.ToString(), type);
        }
        Report(ternary, "Ternary, trained as such", NumberType.Ternary);

        if (arguments.Length > 1) {
            Photos(arguments[1]);
        }

        Module Train(NumberType type) {
            Tensor.Seed(1);
            Module Wrap(Module layer) => type is NumberType.Float32 ? layer : new QuantizationAware(layer, type);
            Module model = new Sequential(Wrap(new Conv2D(16, 3, padding: 1)), new BatchNorm(), new Relu(), new MaxPool2D(2), Wrap(new Conv2D(32, 3, padding: 1)), new BatchNorm(), new Relu(), new MaxPool2D(2),
                                          new Flatten(), Wrap(new Dense(128)), new Relu(), Wrap(new Dense(10)));
            Console.WriteLine(type is NumberType.Float32 ? "Normal training:" : "Training with weights rounded to -1, 0 and 1:");
            new Trainer(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Epochs = 3, Schedule = Schedulers.WarmupCosine(0.003, 200), Metrics = [new Accuracy()], Callbacks = [new ProgressBar()] })
                .Fit(new DataLoader(training, 64, shuffle: true, workers: 4), new DataLoader(test, 256, workers: 4));
            return model;
        }

        void Report(Module model, string name, NumberType type) {
            Checkpoint.Save(saved, model);
            model.Quantize(type);
            string packed = Path.Combine(folder, "packed.safetensors");
            Checkpoint.Save(packed, model);
            double accuracy = new Trainer(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Epochs = 1, Metrics = [new Accuracy()] }).Test(new DataLoader(test, 256, workers: 4)).Metrics["accuracy"];
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name,-24} {new FileInfo(packed).Length / 1024,6} KB {Milliseconds(model, digits),8:F1} ms {accuracy,9:P2}"));
            Checkpoint.Load(saved, model);
        }
    }

    static void Photos(string folder) {
        ITransform prepare = new Compose(new ResizeShortSide(256), new CenterCrop(224, 224));
        Tensor[] photos = [.. Directory.EnumerateFiles(folder, "*.jpg", SearchOption.AllDirectories).Order(StringComparer.Ordinal).Take(200).Select(path => prepare.Apply(ImageFile.Read(path, 3), new Random(0)).Unsqueeze(0))];
        if (photos.Length is 0) {
            throw new ArgumentException($"There are no .jpg files in {folder}.");
        }
        Console.WriteLine($"\nResNet-18 on {photos.Length} photos, compared with its own answers in 32 bits");
        Console.WriteLine($"{"type",-24} {"memory",9} {"one photo",11} {"same answer",11}");
        int[]? expected = null;
        foreach ((string name, Func<string, NumberType> choose) in Types.Take(6).Select(type => (type.ToString(), (Func<string, NumberType>) (_ => type)))
                     .Append(("Int8, first layer Float16", weight => weight.StartsWith("stem", StringComparison.Ordinal) ? NumberType.Float16 : NumberType.Int8))) {
            Module model = Pretrained.ResNet18(download: true);
            model.SetTraining(false);
            model.Quantize(choose);
            using IDisposable pause = Autograd.NoGrad();
            int[] answers = [.. photos.Select(photo => {
                float[] scores = model.Forward(photo).ToArray();
                return Array.IndexOf(scores, scores.Max());
            })];
            expected ??= answers;
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name,-24} {model.ByteCount() / 1048576.0,6:F1} MB {Milliseconds(model, photos[0]),8:F1} ms {answers.Zip(expected).Count(pair => pair.First == pair.Second) / (double) answers.Length,11:P1}"));
        }
    }

    /// <summary>Middle of 20 runs.</summary>
    static double Milliseconds(Module model, Tensor input) {
        model.SetTraining(false);
        using IDisposable pause = Autograd.NoGrad();
        for (int i = 0; i < 10; i++) {
            model.Forward(input);
        }
        double[] times = [.. Enumerable.Range(0, 20).Select(_ => {
            long start = Stopwatch.GetTimestamp();
            model.Forward(input);
            return Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }).Order()];
        return times[10];
    }
}
