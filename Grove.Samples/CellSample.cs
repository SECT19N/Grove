using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Counts made-up cells that touch each other, with a U-Net that also learns the borders between them.</summary>
static class CellSample {
    const int Size = 96;

    /// <summary>Trains once without and once with borders, and compares the counts.</summary>
    /// <param name="arguments">Number of epochs, and an SVG file for examples. Both optional.</param>
    public static void Run(string[] arguments) {
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0], CultureInfo.InvariantCulture) : 10;
        string page = arguments.Length > 1 ? arguments[1] : "cells.svg";
        Random random = new(1);
        (Tensor Image, Tensor Numbers)[] training = [.. Enumerable.Range(0, 320).Select(_ => Draw(random))], test = [.. Enumerable.Range(0, 100).Select(_ => Draw(random))];
        int[] truth = Array.ConvertAll(test, entry => (int) entry.Numbers.Max().Item());
        Console.WriteLine($"{training.Length} images for training and {test.Length} for the test, with {truth.Min()} to {truth.Max()} cells each");
        Tensor[] without = Count("Only cells", 2, numbers => numbers.Gt(0)), with = Count("Cells and borders", 3, numbers => ObjectNumbers.WithBorders(numbers, reach: 2));

        List<Tensor> pictures = [];
        List<string> captions = [];
        for (int i = 0; i < 4; i++) {
            pictures.AddRange([Chart.Paint(test[i].Image, test[i].Numbers), Chart.Paint(test[i].Image, without[i]), Chart.Paint(test[i].Image, with[i])]);
            captions.AddRange([$"truth: {truth[i]}", $"only cells: {without[i].Max().Item()}", $"with borders: {with[i].Max().Item()}"]);
        }
        Chart.Images("A color for each counted cell", pictures, captions, perRow: 3).Save(page);
        Console.WriteLine($"Examples: {Path.GetFullPath(page)}");

        // Trains a network on the classes that come from the object numbers, and numbers the areas that it finds.
        Tensor[] Count(string name, int classCount, Func<Tensor, Tensor> classesOf) {
            const int LeastArea = 8;
            Tensor.Seed(1);
            Stopwatch watch = Stopwatch.StartNew();
            Module model = new UNet(classCount, filters: 8, depth: 3);
            DataLoader data = new(new ListDataset<Sample>(Array.ConvertAll(training, entry => new Sample(entry.Image, classesOf(entry.Numbers)))), 16, shuffle: true);
            new Trainer(model, new PixelOverlapLoss(), new AdamW(0.004f), new TrainingOptions { Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.004, data.BatchCount) }).Fit(data);
            model.SetTraining(false);
            using IDisposable pause = Autograd.NoGrad();
            Tensor[] areas = Array.ConvertAll(test, entry => ObjectNumbers.Separate(model.Forward(entry.Image.Unsqueeze(0)).Argmax(1).Squeeze(0), LeastArea));
            int[] errors = [.. areas.Zip(truth, (own, real) => Math.Abs((int) own.Max().Item() - real))];
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name,-18} the count is off by {errors.Average():F2} cells on average, and exact in {errors.Count(error => error is 0)} of {test.Length} images ({watch.Elapsed.TotalSeconds:F0} s)"));
            return areas;
        }
    }

    /// <summary>Round cells of different size and brightness in clusters, with noise, and the number of the cell in each pixel.</summary>
    static (Tensor Image, Tensor Numbers) Draw(Random random) {
        const int MostTries = 200;
        int wanted = random.Next(4, 15);
        List<(double X, double Y, double Radius)> cells = [];
        for (int attempt = 0; attempt < MostTries && cells.Count < wanted; attempt++) {
            double radius = 6 + 5 * random.NextDouble(), x = Size * random.NextDouble(), y = Size * random.NextDouble();
            if (cells.Count > 0 && random.Next(4) > 0) {
                // Most cells lie directly next to another one.
                (double X, double Y, double Radius) other = cells[random.Next(cells.Count)];
                double angle = 2 * Math.PI * random.NextDouble(), distance = (other.Radius + radius) * 0.97;
                (x, y) = (other.X + distance * Math.Cos(angle), other.Y + distance * Math.Sin(angle));
            }
            if (x > radius && y > radius && x < Size - radius && y < Size - radius && cells.TrueForAll(cell => Math.Sqrt(Math.Pow(cell.X - x, 2) + Math.Pow(cell.Y - y, 2)) >= 0.96 * (cell.Radius + radius))) {
                cells.Add((x, y, radius));
            }
        }
        float[] pixels = new float[Size * Size], numbers = new float[Size * Size], lights = [.. cells.Select(_ => 0.45f + 0.35f * random.NextSingle())];
        for (int i = 0; i < pixels.Length; i++) {
            double x = i % Size + 0.5, y = i / Size + 0.5;
            (int index, double share) = cells.Select((cell, index) => (index, Math.Sqrt(Math.Pow(cell.X - x, 2) + Math.Pow(cell.Y - y, 2)) / cell.Radius)).MinBy(entry => entry.Item2);
            (pixels[i], numbers[i]) = share <= 1 ? (lights[index], index + 1) : (0.2f, 0);
            pixels[i] = Math.Clamp(pixels[i] + 0.16f * (random.NextSingle() - 0.5f), 0, 1);
        }
        return (Tensor.FromArray(pixels, 1, Size, Size), Tensor.FromArray(numbers, Size, Size));
    }
}
