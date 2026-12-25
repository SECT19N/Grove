using Grove.Core;
using Grove.Data;
using Grove.Diagnostics;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Grokking: a small network first learns sums by heart, and understands the rule only much later.</summary>
static class GrokkingSample {
    const int Prime = 97;

    /// <summary>Trains on some of the sums (a + b) mod 97 and checks the others.</summary>
    /// <param name="arguments">Number of epochs and the file for the report, both optional.</param>
    public static void Run(string[] arguments) {
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0]) : 1500;
        string path = Path.GetFullPath(arguments.Length > 1 ? arguments[1] : "grokking.html");
        float[] pairs = [.. Enumerable.Range(0, Prime * Prime).SelectMany(i => (float[]) [i / Prime, i % Prime])];
        float[] sums = [.. Enumerable.Range(0, Prime * Prime).Select(i => (float) ((i / Prime + i % Prime) % Prime))];
        TensorDataset all = new(Tensor.FromArray(pairs, Prime * Prime, 2), Tensor.FromArray(sums, Prime * Prime));
        Subset<Sample>[] parts = DatasetSplit.Random(all, new Random(1), 0.4, 0.6);
        Console.WriteLine($"{parts[0].Count} sums to learn from, {parts[1].Count} sums to check. Report: {path}");

        Tensor.Seed(1);
        Module model = new Sequential(new Embedding(Prime, 128), new Flatten(), new Dense(256), new Relu(), new Dense(Prime));
        CrossEntropyLoss loss = new();
        Sample known = Collate.Stack([.. Enumerable.Range(0, 1000).Select(i => parts[0][i])]);
        Chart? early = null;
        HtmlReport report = new(path, "Grokking (a + b) mod 97") {
            LogEpochs = true, Settings = new Dictionary<string, string> { ["weight decay"] = "1", ["share of sums to learn from"] = "40 %" }
        };
        report.With("Landscape while learning by heart", () => early);

        // Strong weight decay is what slowly pushes the network from memory to understanding.
        Trainer trainer = new(model, loss, new AdamW(0.001f, weightDecay: 1), new TrainingOptions {
            Epochs = epochs, Metrics = [new Accuracy()],
            Callbacks = [
                new PrintProgress(line: result => Show.Epoch(result)) { Every = Math.Max(1, epochs / 30) },
                new AfterMemorizing(() => early = Landscape("Learned by heart: loss around the weights")),
                report
            ]
        });
        List<EpochResult> history = trainer.Fit(new DataLoader(parts[0], 512, shuffle: true), new DataLoader(parts[1], 2048));
        report.Add(trainer, Landscape("At the end: loss around the weights"));

        int memorized = history.FindIndex(result => result.TrainingMetrics["accuracy"] > 0.99), understood = history.FindIndex(result => result.Metrics["accuracy"] > 0.95);
        Console.WriteLine(memorized < 0 ? "The sums were not even learned by heart. Train longer."
            : understood < 0 ? $"Learned by heart after epoch {memorized + 1}, but not understood yet. Train longer."
            : $"Learned by heart after epoch {memorized + 1}, understood after epoch {understood + 1}.");

        Chart Landscape(string title) => LossLandscape.Compute(model, loss, known.Input, known.Target, new Random(1), points: 21).ToSurface(title);
    }

    /// <summary>Does something once, as soon as the training data is known by heart.</summary>
    private sealed class AfterMemorizing(Action action) : Callback {
        private bool isDone;

        /// <inheritdoc/>
        public override void OnEpochEnd(Trainer trainer, EpochResult result) {
            if (!isDone && result.TrainingMetrics["accuracy"] > 0.99) {
                isDone = true;
                action();
            }
        }
    }
}
