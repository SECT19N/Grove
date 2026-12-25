using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Finds good settings for a small CNN by trying many.</summary>
static class SearchSample {
    /// <summary>Searches on a tenth of MNIST, then trains once with the best settings and measures that on the test data.</summary>
    /// <param name="arguments">Data folder and number of runs, both optional.</param>
    public static void Run(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0] : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Grove", "mnist");
        int runs = arguments.Length > 1 ? int.Parse(arguments[1]) : 20;
        LabelledImages all = BuiltInDatasets.Mnist(folder, training: true, download: true), test = BuiltInDatasets.Mnist(folder, training: false, download: true);
        // The test data must play no part in the search, so the judge is another part of the training data.
        Subset<Sample>[] parts = DatasetSplit.Random(all, new Random(1), 0.1, 0.05, 0.85);

        SearchRun Create(SearchSettings settings) {
            Tensor.Seed(1);
            int filters = settings.Get<int>("filters");
            Module model = new Sequential(new Conv2D(filters, 5, padding: 2), new Relu(), new MaxPool2D(2), new Conv2D(2 * filters, 5), new Relu(), new MaxPool2D(2), new Flatten(),
                                          new Dropout(settings.Get<float>("dropout")), new Dense(10));
            Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions {
                Epochs = 5, Schedule = Schedulers.WarmupCosine(settings.Get<double>("rate"), 20), Metrics = [new Accuracy()]
            });
            return new SearchRun(trainer, new DataLoader(parts[0], settings.Get<int>("batch"), shuffle: true, workers: 4), new DataLoader(parts[1], 256, workers: 4));
        }

        SearchSpace space = new SearchSpace().Range("rate", 1e-4, 0.3, logarithmic: true).Choice("batch", 16, 32, 64, 128).Whole("filters", 4, 24, logarithmic: true).Range("dropout", 0, 0.6);
        SearchResult result = SettingsSearch.Run(space.Random(runs, new Random(1)), Create, "accuracy", higherIsBetter: true, log: Console.Out);
        string report = Path.Combine(folder, "search.html");
        SearchReport.Write(report, result, "Settings for a small CNN");
        Console.WriteLine($"\nBest: {result.Best.Settings}\nReport: {report}");

        (Trainer trainer, DataLoader training, _) = Create(result.Best.Settings);
        trainer.Fit(training);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"Trained again with these settings: {trainer.Test(new DataLoader(test, 256, workers: 4)).Metrics["accuracy"]:P1} on the test data, {result.Best.Value:P1} in the search"));
    }
}
