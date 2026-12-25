using Grove.Data;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train.Tests;

/// <summary>Tests for what training shows, and for the callbacks around it.</summary>
public class ProgressTests {
    static readonly TensorDataset Data = SyntheticData.Moons(new Random(1), 60);

    static Module CreateModel() {
        Tensor.Seed(5);
        Module model = new Sequential(new Dense(8), new BatchNorm(), new Relu(), new Dense(2));
        model.Build(Tensor.Zeros(1, 2));
        return model;
    }

    static List<EpochResult> Fit(Module model, TrainingOptions options, float rate = 0.02f)
        => new Trainer(model, new CrossEntropyLoss(), new AdamW(rate), options).Fit(new DataLoader(Data, 16, shuffle: true), new DataLoader(Data, 50));

    /// <summary>What a terminal shows in the end: a carriage return starts to overwrite the line.</summary>
    static string[] Screen(string output) => [.. output.Split(Environment.NewLine).Select(line => {
        char[] shown = [];
        foreach (string part in line.Split('\r')) {
            shown = [.. part, .. shown.Skip(part.Length)];
        }
        return new string(shown).TrimEnd();
    })];

    /// <summary>The bar never leaves traces, fits the width, and shows the chosen parts.</summary>
    [Fact]
    public void BarIsReplacedByEpochLines() {
        StringWriter output = new();
        Fit(CreateModel(), new TrainingOptions {
            Epochs = 2, ClipNorm = 1, Metrics = [new Accuracy()],
            Callbacks = [new ProgressBar(output, isLive: true, width: 150) { Parts = [Show.Loss, Show.Score("accuracy"), Show.GradientNorm, Show.LearningRate, _ => "", progress => $"mine {progress.Batch}"] }]
        });
        string[] screen = Screen(output.ToString());
        Assert.Equal(3, screen.Length);
        Assert.Matches(@"^epoch 1  loss \d\.\d{4}  validation \d\.\d{4}  accuracy \d\.\d{4} \(training \d\.\d{4}\)  rate 0\.02  \d+\.\d s$", screen[0]);
        Assert.StartsWith("epoch 2", screen[1]);
        Assert.Equal("", screen[2]);
        string[] drawn = output.ToString().Split('\r', '\n');
        Assert.All(drawn, line => Assert.True(line.Length < 150));
        Assert.Contains(drawn, line => line.StartsWith("epoch 1/2") && line.Contains("8/8") && line.Contains("  accuracy ") && line.Contains("  gradient ") && line.Contains("  rate 0.02  mine 8"));
        Assert.Contains(drawn, line => line.Contains("3/3  validating"));
    }

    /// <summary>Files get only the epoch lines, and the line can be changed.</summary>
    [Fact]
    public void PlainOutput() {
        StringWriter output = new();
        Fit(CreateModel(), new TrainingOptions { Epochs = 2, Callbacks = [new ProgressBar(output, isLive: false) { EpochLine = result => $"#{result.Epoch}" }] });
        Assert.Equal(["#1", "#2", ""], output.ToString().Split(Environment.NewLine));
    }

    /// <summary>The bar is wiped before an error message appears.</summary>
    [Fact]
    public void ErrorsLeaveACleanLine() {
        StringWriter output = new();
        TrainingOptions options = new() { Epochs = 1, Callbacks = [new ProgressBar(output, isLive: true, width: 80), new Failing()] };
        Assert.Throws<InvalidOperationException>(() => Fit(CreateModel(), options));
        Assert.Contains("epoch 1/1", output.ToString());
        Assert.Equal([""], Screen(output.ToString()));
        Assert.EndsWith("\r", output.ToString());
    }

    sealed class Failing : Callback {
        public override void OnBatch(BatchProgress progress) => throw new InvalidOperationException("test");
    }

    /// <summary>Early stopping gives back the weights and running statistics of the best epoch.</summary>
    [Fact]
    public void RestoresTheBestEpoch() {
        Module model = CreateModel();
        Remember seen = new();
        // The score falls after the third epoch, whatever the model does.
        int epoch = 0;
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.02f), new TrainingOptions {
            Epochs = 10, Metrics = [new Counting(() => epoch)], Callbacks = [seen, new Tick(() => epoch++), new EarlyStopping(patience: 1, metric: "score", higherIsBetter: true, restoreBest: true)]
        });
        trainer.Fit(new DataLoader(Data, 16, shuffle: true));
        Assert.Equal(5, seen.Values.Count);
        Assert.Equal(seen.Values[2], Remember.All(model));
        Assert.NotEqual(seen.Values[4], Remember.All(model));
    }

    sealed class Counting(Func<int> epoch) : Metric {
        public override string Name => "score";
        public override void Reset() { }
        public override void Update(Tensor prediction, Tensor target) { }
        public override double Compute() => epoch() <= 2 ? epoch() : 0;
    }

    sealed class Tick(Action action) : Callback {
        public override void OnEpochEnd(Trainer trainer, EpochResult result) => action();
    }

    sealed class Remember : Callback {
        public List<float[]> Values { get; } = [];
        public static float[] All(Module model) => [.. model.Parameters().SelectMany(weight => weight.Value.ToArray()), .. model.NamedBuffers().SelectMany(entry => entry.Value.Value.ToArray())];
        public override void OnEpochEnd(Trainer trainer, EpochResult result) => Values.Add(All(trainer.Model));
    }

    /// <summary>Warm-up and lowering on a plateau work together, and the lower rate stays.</summary>
    [Fact]
    public void PlateauWorksWithASchedule() {
        List<EpochResult> history = Fit(CreateModel(), new TrainingOptions {
            Epochs = 6, Schedule = Schedulers.WithWarmup(4, (_, _) => 0.01), Metrics = [new ConfusionMetric("flat", 2, _ => 0)],
            Callbacks = [new LowerRateOnPlateau(0.5f, patience: 1, lowestRate: 0.004f, metric: "flat")]
        });
        // The epoch line is made before the callback runs, so a cut shows up one epoch later.
        Check.Close([0.01f, 0.01f, 0.01f, 0.005f, 0.005f, 0.004f], [.. history.Select(result => (float) result.LearningRate)], 1e-6);
        LearningRateSchedule schedule = Schedulers.WithWarmup(4, (step, total) => 1 - (double) step / total);
        Check.Close([0.25f, 1, 1, 0.5f], [(float) schedule(0, 14), (float) schedule(3, 14), (float) schedule(4, 14), (float) schedule(9, 14)]);
    }

    /// <summary>Testing returns loss and scores, own metrics are averaged over all samples, and training scores are kept apart.</summary>
    [Fact]
    public void TestAndOwnMetrics() {
        Module model = CreateModel();
        TrainingOptions options = new() { Epochs = 3, Metrics = [new Accuracy(), new FunctionMetric("wrong", (prediction, target) => 1f - prediction.Argmax(1).Eq(target)), ConfusionMetric.MacroRecall(2)] };
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.02f), options);
        List<EpochResult> history = trainer.Fit(new DataLoader(Data, 16, shuffle: true), new DataLoader(Data, 50));
        TestResult test = trainer.Test(new DataLoader(Data, 7));
        Check.Close(history[^1].ValidationLoss!.Value, test.Loss, 1e-4);
        Check.Close(1, test.Metrics["accuracy"] + test.Metrics["wrong"], 1e-6);
        Check.Close(test.Metrics["accuracy"], test.Metrics["recall"], 1e-6);        // both classes have the same size
        Assert.Contains("accuracy", test.ToString());
        Assert.Equal(options.Metrics.Select(metric => metric.Name), history[0].TrainingMetrics.Keys);
        Assert.NotEqual(history[0].TrainingMetrics["accuracy"], history[0].Metrics["accuracy"]);
    }

    /// <summary>Pretrained parts stay fixed at first and then learn with their own rate.</summary>
    [Fact]
    public void UnfreezesLater() {
        Sequential model = new(new Dense(8), new Relu(), new Dense(2));
        model.Build(Tensor.Zeros(1, 2));
        Remember seen = new();
        float[] before = Remember.All(model["0"]);
        Trainer trainer = new(model, new CrossEntropyLoss(), new Sgd(0.1f), new TrainingOptions { Epochs = 3, Callbacks = [seen, new UnfreezeLater(2, 0.1f, model["0"])] });
        trainer.Fit(new DataLoader(Data, 16));
        Assert.Equal(before, seen.Values[1][..before.Length]);
        Assert.NotEqual(before, seen.Values[2][..before.Length]);
    }

    /// <summary>The suggested rate learns well, and the trial leaves no trace in the model, its averages or the loader.</summary>
    [Fact]
    public void FindsALearningRate() {
        Module model = CreateModel();
        float[] before = Remember.All(model);
        DataLoader data = new(Data, 16, shuffle: true) { Epoch = 3 };
        RateTrial trial = LearningRateFinder.Run(model, new CrossEntropyLoss(), () => new Sgd(0.1f), data, 1e-5, 100);
        Assert.Equal(before, Remember.All(model));
        Assert.Equal(3, data.Epoch);
        Assert.True(model.IsTraining);
        Assert.InRange(trial.Suggestion, 0.001, 10);
        Assert.True(trial.Rates.Zip(trial.Rates.Skip(1)).All(pair => pair.First < pair.Second));

        double Trained(double rate) {
            Module fresh = CreateModel();
            return new Trainer(fresh, new CrossEntropyLoss(), new Sgd((float) rate), new TrainingOptions { Epochs = 5 }).Fit(data)[^1].TrainingLoss;
        }
        Assert.True(Trained(trial.Suggestion) < 0.7 * Trained(trial.Suggestion / 100));
    }

    /// <summary>Precision and recall by hand, and a split that keeps rare classes in every part.</summary>
    [Fact]
    public void PrecisionRecallAndStratifiedSplit() {
        Tensor scores = Check.Of([1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0], 4, 3), truth = Check.Of([0, 0, 1, 1], 4);
        ConfusionMetric precision = ConfusionMetric.MacroPrecision(3), recall = ConfusionMetric.MacroRecall(3);
        precision.Update(scores, truth);
        recall.Update(scores, truth);
        Check.Close((2.0 / 3 + 1) / 2, precision.Compute());
        Check.Close((1 + 0.5) / 2, recall.Compute());

        int[] labels = [.. Enumerable.Range(0, 100).Select(i => i < 90 ? 0 : 1)];
        Subset<int>[] parts = DatasetSplit.Stratified(new ListDataset<int>(labels), labels, new Random(1), 0.7, 0.2, 0.1);
        Assert.Equal([(63, 7), (18, 2), (9, 1)], parts.Select(part => {
            int rare = Enumerable.Range(0, part.Count).Sum(i => part[i]);
            return (part.Count - rare, rare);
        }));
    }
}
