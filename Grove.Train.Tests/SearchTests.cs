using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train.Tests;

/// <summary>Tests for the settings search and for checkpoints within an epoch.</summary>
public sealed class SearchTests : IDisposable {
    readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    static readonly TensorDataset Data = SyntheticData.Moons(new Random(1), 60);

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    static Module CreateModel() {
        Tensor.Seed(5);
        Module model = new Sequential(new Dense(16), new BatchNorm(), new Relu(), new Dropout(0.3f), new Dense(2));
        model.Build(Tensor.Zeros(1, 2));
        return model;
    }

    static float[] Weights(Module model) => [.. model.Parameters().SelectMany(weight => weight.Value.ToArray())];

    sealed class StopAt(int step, CancellationTokenSource source) : Callback {
        public override void OnBatch(BatchProgress progress) {
            if (progress.Trainer.Step == step) {
                source.Cancel();
            }
        }
    }

    /// <summary>Random draws stay inside the space, differ from each other, and spread a logarithmic range evenly over the powers of ten.</summary>
    [Fact]
    public void RandomSettingsFitTheSpace() {
        SearchSpace space = new SearchSpace().Range("rate", 1e-4, 1, logarithmic: true).Whole("size", 8, 11).Choice("kind", "a", "b");
        List<SearchSettings> found = space.Random(400, new Random(1));
        Assert.Equal(400, found.Count);
        Assert.Equal(400, found.Select(settings => settings.ToString()).Distinct().Count());
        Assert.All(found, settings => Assert.InRange(settings.Get<double>("rate"), 1e-4, 1));
        Assert.Equal([8, 9, 10, 11], found.Select(settings => settings.Get<int>("size")).Distinct().Order());
        Assert.InRange(found.Count(settings => settings.Get<double>("rate") < 1e-2), 160, 240);
        Assert.Equal(2, new SearchSpace().Choice("kind", 1, 2).Random(10, new Random(1)).Count);
        Assert.Throws<ArgumentException>(() => found[0].Get<int>("other"));
    }

    /// <summary>A grid has every combination once, with both ends of the ranges.</summary>
    [Fact]
    public void GridHasEveryCombination() {
        List<SearchSettings> grid = new SearchSpace().Range("rate", 0.001, 0.1, logarithmic: true).Whole("size", 1, 5).Choice("kind", "a", "b").Grid(3);
        Assert.Equal(18, grid.Select(settings => settings.ToString()).Distinct().Count());
        double[] rates = [.. grid.Select(settings => settings.Get<double>("rate")).Distinct()];
        Check.Close(0.001, rates[0], 1e-9);
        Check.Close(0.01, rates[1], 1e-9);
        Check.Close(0.1, rates[2], 1e-9);
        Assert.Equal([1, 3, 5], grid.Select(settings => settings.Get<int>("size")).Distinct());
    }

    static SearchRun CreateRun(double rate) {
        Tensor.Seed(5);
        Trainer trainer = new(new Sequential(new Dense(16, Activations.Tanh), new Dense(2)), new CrossEntropyLoss(), new Sgd((float) rate), new TrainingOptions { Epochs = 12, Metrics = [new Accuracy()] });
        return new SearchRun(trainer, new DataLoader(Data, 16, shuffle: true), new DataLoader(Data, 60));
    }

    /// <summary>The search finds the good rate, ends the hopeless ones early and goes on after a run that blew up.</summary>
    [Fact]
    public void FindsTheGoodRateAndStopsWeakRuns() {
        SearchSettings[] candidates = [.. new[] { 0.1, 1, 0.5, 1e-6, 1e39, 0.8 }.Select(rate => new SearchSettings(("rate", rate)))];
        StringWriter log = new();
        SearchResult result = SettingsSearch.Run(candidates, settings => CreateRun(settings.Get<double>("rate")), stopAfter: 2, log: log);
        Assert.Equal(6, result.Trials.Count);
        Assert.InRange(result.Best.Settings.Get<double>("rate"), 0.5, 1);
        Assert.True(result.Trials[3].StoppedEarly);
        Assert.Equal(2, result.Trials[3].Epochs.Count);
        Assert.NotNull(result.Trials[4].Problem);
        Assert.True(double.IsNaN(result.Trials[4].Value));
        Assert.Equal(5, result.Ranking.Count);
        Assert.Equal(6, log.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries).Length);
        Assert.Equal(12, result.Trials[1].Epochs.Count);
    }

    /// <summary>Without early stops every run is complete, and a score can be the judge.</summary>
    [Fact]
    public void CanFinishEveryRun() {
        SearchSettings[] candidates = [.. new[] { 0.5, 0.4, 0.3, 1e-6 }.Select(rate => new SearchSettings(("rate", rate)))];
        SearchResult result = SettingsSearch.Run(candidates, settings => CreateRun(settings.Get<double>("rate")), "accuracy", higherIsBetter: true, stopAfter: null);
        Assert.All(result.Trials, trial => Assert.Equal(12, trial.Epochs.Count));
        Assert.Equal(result.Trials.Max(trial => trial.Value), result.Best.Value);
    }

    /// <summary>A run that is cut off within an epoch continues as if nothing had happened, with accumulation, dropout, averaging and shuffling.</summary>
    [Fact]
    public void ContinuesWithinAnEpoch() {
        string path = Path.Combine(folder, "run.safetensors");
        DataLoader Load(int workers = 0) => new(Data, 6, shuffle: true, seed: 3, workers: workers);
        TrainingOptions options = new() { Epochs = 3, AverageDecay = 0.9f, ClipNorm = 1, AccumulationSteps = 2, Schedule = Schedulers.WarmupCosine(0.02, 5) };
        Module straight = CreateModel();
        List<EpochResult> whole = new Trainer(straight, new CrossEntropyLoss(), new Adam(), options).Fit(Load(), Load());

        using CancellationTokenSource source = new();
        options = options with { CheckpointPath = path, CheckpointEvery = 3 };
        Assert.Throws<OperationCanceledException>(() => new Trainer(CreateModel(), new CrossEntropyLoss(), new Adam(), options with { Callbacks = [new StopAt(17, source)] }).Fit(Load(), Load(), source.Token));
        Dictionary<string, string> state = IO.Safetensors.Load(path).Metadata;
        Assert.NotEqual("0", state["batch"]);

        Module resumed = CreateModel();
        List<EpochResult> rest = new Trainer(resumed, new CrossEntropyLoss(), new Adam(), options with { Resume = true }).Fit(Load(workers: 2), Load());
        Assert.Equal(Weights(straight), Weights(resumed));
        Assert.Equal(whole[^1].ValidationLoss, rest[^1].ValidationLoss);
        Assert.Equal(whole[^rest.Count].TrainingLoss, rest[0].TrainingLoss, 1e-9);
    }

    /// <summary>Another batch size cannot continue in the middle of an epoch.</summary>
    [Fact]
    public void RefusesAnotherBatchSizeWithinAnEpoch() {
        string path = Path.Combine(folder, "run.safetensors");
        using CancellationTokenSource source = new();
        TrainingOptions options = new() { Epochs = 2, CheckpointPath = path, CheckpointEvery = 2, Resume = true };
        Assert.Throws<OperationCanceledException>(() => new Trainer(CreateModel(), new CrossEntropyLoss(), new Adam(), options with { Callbacks = [new StopAt(3, source)] }).Fit(new DataLoader(Data, 6), null, source.Token));
        Assert.Throws<InvalidOperationException>(() => new Trainer(CreateModel(), new CrossEntropyLoss(), new Adam(), options).Fit(new DataLoader(Data, 12)));
    }

    /// <summary>The last files stay, newest first, and if the newest one is gone the next one is used.</summary>
    [Fact]
    public void KeepsTheLastFiles() {
        string path = Path.Combine(folder, "run.safetensors");
        TrainingOptions options = new() { Epochs = 5, CheckpointPath = path, KeepCheckpoints = 3 };
        new Trainer(CreateModel(), new CrossEntropyLoss(), new Adam(), options).Fit(new DataLoader(Data, 20));
        Assert.Equal(["run.1.safetensors", "run.2.safetensors", "run.safetensors"], Directory.GetFiles(folder).Select(file => Path.GetFileName(file)).Order(StringComparer.Ordinal));
        string EpochOf(string name) => IO.Safetensors.Load(Path.Combine(folder, name)).Metadata["epoch"];
        Assert.Equal(("5", "4", "3"), (EpochOf("run.safetensors"), EpochOf("run.1.safetensors"), EpochOf("run.2.safetensors")));
        File.Delete(path);
        List<EpochResult> rest = new Trainer(CreateModel(), new CrossEntropyLoss(), new Adam(), options with { Resume = true }).Fit(new DataLoader(Data, 20));
        Assert.Equal([5], rest.Select(result => result.Epoch));
    }

    /// <summary>The loader leaves out batches only once and does not change the others.</summary>
    [Fact]
    public void LoaderSkipsOnce() {
        DataLoader whole = new(Data, 10, shuffle: true), part = new(Data, 10, shuffle: true, workers: 2) { Skip = 4 };
        Assert.Equal(whole.Skip(4).Select(batch => batch.Input.ToArray()), part.Select(batch => batch.Input.ToArray()));
        Assert.Equal(whole.BatchCount, part.Count());
    }
}
