using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train;

/// <summary>Settings of a training run.</summary>
/// <remarks>Start with <c>Epochs</c> and <c>Metrics</c>. Add <c>ClipNorm</c> if the loss jumps, and a checkpoint if a run takes longer than you want to repeat. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="TrainingOptions" /></example>
public sealed record TrainingOptions {
    /// <summary>Passes over the training data.</summary>
    public int Epochs { get; init; } = 10;

    /// <summary>Batches whose gradients are averaged before each update. Acts like a larger batch without the memory.</summary>
    public int AccumulationSteps { get; init; } = 1;

    /// <summary>Largest joint size of all gradients, or null for no limit.</summary>
    public float? ClipNorm { get; init; }

    /// <summary>Keeps a running average of the weights with this decay, such as 0.999. Validation uses the average.</summary>
    public float? AverageDecay { get; init; }

    /// <summary>Learning rate for each update, or null to keep the rate of the optimizer.</summary>
    public LearningRateSchedule? Schedule { get; init; }

    /// <summary>Scores to report, for the validation data and also for the training data as it was seen while learning.</summary>
    public IReadOnlyList<Metric> Metrics { get; init; } = [];

    /// <summary>Extra actions during training.</summary>
    public IReadOnlyList<Callback> Callbacks { get; init; } = [];

    /// <summary>File for saving everything after each epoch, or null.</summary>
    public string? CheckpointPath { get; init; }

    /// <summary>Save also after this many updates, for long epochs, or null.</summary>
    public int? CheckpointEvery { get; init; }

    /// <summary>Number of checkpoint files to keep. The newest has the name in <see cref="CheckpointPath"/>. For run.safetensors, the one before is run.1.safetensors, then run.2.safetensors and so on.</summary>
    public int KeepCheckpoints { get; init; } = 1;

    /// <summary>Continue from <see cref="CheckpointPath"/> if that file exists. The result is the same as without the pause, except that the training scores of an epoch that was cut in two cover only its second part.</summary>
    public bool Resume { get; init; }

    /// <summary>Start of the random choices inside the model, such as dropout.</summary>
    public int Seed { get; init; }
}

/// <summary>What happened in one epoch.</summary>
/// <param name="Epoch">Number of the epoch, from 1.</param>
/// <param name="TrainingLoss">Mean loss while training.</param>
/// <param name="ValidationLoss">Mean loss on the validation data, or null without any.</param>
/// <param name="Metrics">Scores by name, of the validation data if there is any.</param>
/// <param name="LearningRate">Rate of the last update.</param>
/// <param name="Duration">Time spent.</param>
public sealed record EpochResult(int Epoch, double TrainingLoss, double? ValidationLoss, IReadOnlyDictionary<string, double> Metrics,
                                 double LearningRate, TimeSpan Duration) {
    /// <summary>Scores of the training data by name. If they are much better than those of the validation data, the model learns by heart.</summary>
    public IReadOnlyDictionary<string, double> TrainingMetrics { get; init; } = new Dictionary<string, double>();

    /// <summary>Looks up a value.</summary>
    /// <param name="metric">Name of a metric, or null for the validation loss, or the training loss without validation data.</param>
    /// <returns>The value.</returns>
    public double Value(string? metric) => metric is null ? ValidationLoss ?? TrainingLoss
        : Metrics.TryGetValue(metric, out double value) ? value
        : throw new ArgumentException($"There is no metric '{metric}'. Metrics: {string.Join(", ", Metrics.Keys)}.", nameof(metric));
}

/// <summary>How good a model is on some data.</summary>
/// <param name="Loss">Mean loss.</param>
/// <param name="Metrics">Scores by name.</param>
public sealed record TestResult(double Loss, IReadOnlyDictionary<string, double> Metrics) {
    /// <inheritdoc/>
    public override string ToString() => string.Create(CultureInfo.InvariantCulture, $"loss {Loss:F4}")
        + string.Concat(Metrics.Select(entry => string.Create(CultureInfo.InvariantCulture, $"  {entry.Key} {entry.Value:F4}")));
}

/// <summary>Trains a model on batches.</summary>
/// <remarks>Use it if you want metrics, checkpoints, reports or a schedule. For a first try, <c>model.Fit(...)</c> from <see cref="QuickTraining"/> is shorter. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Trainer" /></example>
public sealed class Trainer {
    private readonly Loss loss;
    private readonly TrainingOptions options;
    private readonly Dictionary<string, Tensor> average = [];
    private EpochPart finishedPart;

    /// <summary>Creates the trainer.</summary>
    /// <param name="model">Model to train.</param>
    /// <param name="loss">What to make small.</param>
    /// <param name="optimizer">How to change the weights.</param>
    /// <param name="options">Settings, or null for the usual ones.</param>
    public Trainer(Module model, Loss loss, Optimizer optimizer, TrainingOptions? options = null) {
        Model = model;
        Optimizer = optimizer;
        this.loss = loss;
        this.options = options ?? new TrainingOptions();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(this.options.AccumulationSteps);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(this.options.KeepCheckpoints);
        if (this.options.CheckpointEvery is int updates) {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(updates);
        }
    }

    /// <summary>Batches of an epoch that are already done, with the sum of their losses.</summary>
    private readonly record struct EpochPart(int Batches, double LossSum, int Samples);

    /// <summary>True if the last run ended because the loss was no longer a number.</summary>
    internal bool HasDiverged { get; private set; }

    /// <summary>One more callback, for tools that run a trainer which somebody else set up.</summary>
    internal Callback? Supervisor { get; set; }

    private IEnumerable<Callback> Callbacks => Supervisor is null ? options.Callbacks : options.Callbacks.Append(Supervisor);

    /// <summary>The model.</summary>
    public Module Model { get; }

    /// <summary>The optimizer.</summary>
    public Optimizer Optimizer { get; }

    /// <summary>The settings of the run.</summary>
    public TrainingOptions Options => options;

    /// <summary>Kind of loss, for reports.</summary>
    public string LossName => loss.GetType().Name;

    /// <summary>Updates made so far.</summary>
    public int Step { get; private set; }

    /// <summary>Updates in the whole run.</summary>
    public int TotalSteps { get; private set; }

    /// <summary>Joint size of all gradients at the last update, before clipping. Null without <see cref="TrainingOptions.ClipNorm"/>.</summary>
    public float? GradientNorm { get; private set; }

    /// <summary>Multiplier on top of <see cref="TrainingOptions.Schedule"/>. <see cref="LowerRateOnPlateau"/> lowers it.</summary>
    public float RateFactor { get; set; } = 1;

    /// <summary>True if a schedule sets the learning rate before each update.</summary>
    internal bool HasSchedule => options.Schedule is not null;

    /// <summary>Callbacks set this to end training after the current epoch.</summary>
    public bool StopRequested { get; set; }

    /// <summary>Runs the training.</summary>
    /// <param name="training">Batches to learn from.</param>
    /// <param name="validation">Batches for checking, or null.</param>
    /// <param name="cancellation">Stops between two batches. The last checkpoint stays valid.</param>
    /// <returns>One result for each epoch of this call.</returns>
    public List<EpochResult> Fit(DataLoader training, DataLoader? validation = null, CancellationToken cancellation = default) {
        if (training.BatchCount is 0) {
            throw new ArgumentException("The training data has no batches.", nameof(training));
        }
        int updatesPerEpoch = (training.BatchCount + options.AccumulationSteps - 1) / options.AccumulationSteps;
        TotalSteps = options.Epochs * updatesPerEpoch;
        Step = 0;
        StopRequested = false;
        RateFactor = 1;
        GradientNorm = null;
        HasDiverged = false;
        average.Clear();
        finishedPart = default;
        int firstEpoch = options.Resume && NewestCheckpoint() is string path ? Restore(path, training) : 0;
        List<EpochResult> history = [];
        foreach (Callback callback in Callbacks) {
            callback.OnStart(this, firstEpoch);
        }
        try {
            for (int epoch = firstEpoch; epoch < options.Epochs && !StopRequested; epoch++) {
                Stopwatch clock = Stopwatch.StartNew();
                training.Epoch = epoch;                              // the same order again after resuming
                if (validation is not null) {
                    validation.Epoch = epoch;
                }
                double trainingLoss = RunEpoch(training, epoch + 1, cancellation);
                Dictionary<string, double> trainingScores = Scores();
                WithAverage(() => {
                    double? validationLoss = validation is null ? null : Measure(validation, epoch + 1, cancellation);
                    EpochResult result = new(epoch + 1, trainingLoss, validationLoss, validation is null ? trainingScores : Scores(), Optimizer.LearningRate, clock.Elapsed) {
                        TrainingMetrics = trainingScores
                    };
                    history.Add(result);
                    foreach (Callback callback in Callbacks) {
                        callback.OnEpochEnd(this, result);
                    }
                });
                if (options.CheckpointPath is not null) {
                    Store(options.CheckpointPath, epoch + 1, default, training.BatchCount);
                }
            }
        } finally {
            Arrays.Clear();                                          // nobody needs these sizes after the training
            foreach (Callback callback in Callbacks) {
                callback.OnEnd(this);
            }
        }
        return history;
    }

    /// <summary>Measures the loss and all metrics without learning.</summary>
    /// <param name="data">Batches to check.</param>
    /// <param name="cancellation">Stops between two batches.</param>
    /// <returns>The mean loss. Read the scores from the metrics.</returns>
    public double Evaluate(DataLoader data, CancellationToken cancellation = default) => Measure(data, null, cancellation);

    /// <summary>Measures the finished model on data that played no part in training or in any choice. Do it once, at the very end.</summary>
    /// <param name="data">Test batches.</param>
    /// <param name="cancellation">Stops between two batches.</param>
    /// <returns>Loss and scores.</returns>
    public TestResult Test(DataLoader data, CancellationToken cancellation = default) => new(Measure(data, null, cancellation), Scores());

    /// <summary>Value of a metric for the batches seen since the current pass over the data began.</summary>
    /// <param name="metric">Name of the metric.</param>
    /// <returns>The score so far.</returns>
    public double CurrentScore(string metric) => (options.Metrics.FirstOrDefault(entry => entry.Name == metric)
        ?? throw new ArgumentException($"There is no metric '{metric}'. Metrics: {string.Join(", ", options.Metrics.Select(entry => entry.Name))}.", nameof(metric))).Compute();

    private Dictionary<string, double> Scores() => options.Metrics.ToDictionary(metric => metric.Name, metric => metric.Compute());

    /// <summary>Checks a dataset. With an epoch number, the callbacks hear about every batch.</summary>
    private double Measure(DataLoader data, int? epoch, CancellationToken cancellation) {
        foreach (Metric metric in options.Metrics) {
            metric.Reset();
        }
        return InEvaluation(() => {
            Stopwatch clock = Stopwatch.StartNew();
            double sum = 0;
            int samples = 0, index = 0;
            foreach (Sample batch in data) {
                cancellation.ThrowIfCancellationRequested();
                Answers answers = Answers.Of(Model, batch);
                int size = batch.Input.Size(0);
                sum += answers.Loss(loss).Item() * size;
                samples += size;
                index++;
                foreach (Metric metric in options.Metrics) {
                    answers.AddTo(metric);
                }
                if (epoch is int number) {
                    Report(new BatchProgress(this, number, options.Epochs, true, index, data.BatchCount, sum / samples, clock.Elapsed));
                }
            }
            return sum / samples;
        });
    }

    private void Report(BatchProgress progress) {
        foreach (Callback callback in Callbacks) {
            callback.OnBatch(progress);
        }
    }

    /// <summary>Runs the model without learning.</summary>
    /// <param name="inputs">Inputs, [samples, ...].</param>
    /// <param name="batchSize">Samples to run at once.</param>
    /// <returns>Model outputs, [samples, ...].</returns>
    public Tensor Predict(Tensor inputs, int batchSize = 64) => InEvaluation(() => {
        int count = inputs.Size(0);
        return Tensor.Cat(0, [.. Enumerable.Range(0, (count + batchSize - 1) / batchSize)
            .Select(batch => Model.Forward(inputs.Slice(0, batch * batchSize, Math.Min(count, (batch + 1) * batchSize))))]);
    });

    /// <summary>Runs a model with named inputs without learning.</summary>
    /// <param name="inputs">Inputs by name, each [samples, ...].</param>
    /// <param name="batchSize">Samples to run at once.</param>
    /// <returns>Model outputs by name, each [samples, ...].</returns>
    public IReadOnlyDictionary<string, Tensor> Predict(IReadOnlyDictionary<string, Tensor> inputs, int batchSize = 64) => InEvaluation(() => {
        MultiModule model = Model as MultiModule ?? throw new InvalidOperationException($"{Model.GetType().Name} has no named inputs.");
        int count = inputs.Values.First().Size(0);
        IReadOnlyDictionary<string, Tensor>[] parts = [.. Enumerable.Range(0, (count + batchSize - 1) / batchSize)
            .Select(batch => model.Forward(inputs.ToDictionary(entry => entry.Key, entry => entry.Value.Slice(0, batch * batchSize, Math.Min(count, (batch + 1) * batchSize)))))];
        return parts[0].Keys.ToDictionary(name => name, name => Tensor.Cat(0, Array.ConvertAll(parts, part => part[name])));
    });

    /// <summary>Replaces the weights of the model by their running average. Call it after training if you use <see cref="TrainingOptions.AverageDecay"/>.</summary>
    public void UseAverage() {
        foreach ((string name, Parameter parameter) in Model.NamedParameters()) {
            parameter.Value = average.GetValueOrDefault(name, parameter.Value);
        }
    }

    private double RunEpoch(DataLoader training, int epoch, CancellationToken cancellation) {
        foreach (Metric metric in options.Metrics) {
            metric.Reset();
        }
        Model.SetTraining(true);
        Stopwatch clock = Stopwatch.StartNew();
        (int index, double sum, int samples) = finishedPart;
        finishedPart = default;
        training.Skip = index;
        int groupSize = 1;
        foreach (Sample batch in training) {
            cancellation.ThrowIfCancellationRequested();
            if (index % options.AccumulationSteps is 0) {
                Model.ZeroGrad();
                groupSize = Math.Min(options.AccumulationSteps, training.BatchCount - index);    // the last group may be smaller
            }
            Tensor.Seed(unchecked(options.Seed * 1_000_003 + Step * options.AccumulationSteps + index % options.AccumulationSteps));
            Answers answers = Answers.Of(Model, batch);
            Tensor value = answers.Loss(loss);
            float number = value.Item();
            if (!float.IsFinite(number)) {
                HasDiverged = true;
                throw new InvalidOperationException($"The loss became {number} at update {Step + 1}. Try a lower learning rate or set ClipNorm.");
            }
            (value / groupSize).Backward();
            sum += (double) number * batch.Input.Size(0);
            samples += batch.Input.Size(0);
            foreach (Metric metric in options.Metrics) {
                answers.AddTo(metric);
            }
            index++;
            if (index % options.AccumulationSteps is 0 || index == training.BatchCount) {
                UpdateWeights();
                if (options.CheckpointPath is not null && options.CheckpointEvery is int every && Step % every is 0 && index < training.BatchCount) {
                    Store(options.CheckpointPath, epoch - 1, new EpochPart(index, sum, samples), training.BatchCount);
                }
            }
            Report(new BatchProgress(this, epoch, options.Epochs, false, index, training.BatchCount, sum / samples, clock.Elapsed));
        }
        Model.ZeroGrad();
        return sum / samples;
    }

    private void UpdateWeights() {
        Parameter[] parameters = [.. Model.Parameters().Where(parameter => parameter.Grad is not null)];
        if (options.ClipNorm is float limit) {
            GradientNorm = Gradients.ClipGradNorm(parameters, limit);
        }
        if (options.Schedule is not null) {
            Optimizer.LearningRate = (float) options.Schedule(Step, TotalSteps) * RateFactor;
        }
        Optimizer.Step(parameters);
        Step++;
        foreach (Callback callback in Callbacks) {
            callback.OnStep(this);
        }
        if (options.AverageDecay is float decay) {
            using IDisposable pause = Autograd.NoGrad();
            foreach ((string name, Parameter parameter) in Model.NamedParameters()) {
                average[name] = average.TryGetValue(name, out Tensor? old) ? decay * old + (1 - decay) * parameter.Value : parameter.Value.Detach();
            }
        }
    }

    /// <summary>Runs something while the model holds the averaged weights.</summary>
    private void WithAverage(Action run) {
        (Parameter Parameter, Tensor Value)[] live = [.. Model.Parameters().Select(parameter => (parameter, parameter.Value))];
        UseAverage();
        try {
            run();
        } finally {
            foreach ((Parameter parameter, Tensor value) in live) {
                parameter.Value = value;
            }
        }
    }

    private T InEvaluation<T>(Func<T> run) {
        bool wasTraining = Model.IsTraining;
        Model.SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            return run();
        } finally {
            Model.SetTraining(wasTraining);
        }
    }

    /// <summary>Name of a checkpoint file. 0 is the newest, 1 the one before.</summary>
    private static string Numbered(string path, int age) => age is 0 ? path : Path.Combine(Path.GetDirectoryName(path) ?? "", $"{Path.GetFileNameWithoutExtension(path)}.{age}{Path.GetExtension(path)}");

    /// <summary>The file to continue from. The newest one is missing if the program was stopped while files were renamed.</summary>
    private string? NewestCheckpoint() => options.CheckpointPath is not string path ? null
        : Enumerable.Range(0, options.KeepCheckpoints).Select(age => Numbered(path, age)).FirstOrDefault(File.Exists);

    private void Store(string path, int finishedEpochs, EpochPart part, int batchCount) {
        Dictionary<string, string> state = new() {
            ["epoch"] = finishedEpochs.ToString(CultureInfo.InvariantCulture),
            ["step"] = Step.ToString(CultureInfo.InvariantCulture),
            ["learningRate"] = Optimizer.LearningRate.ToString("R", CultureInfo.InvariantCulture),
            ["rateFactor"] = RateFactor.ToString("R", CultureInfo.InvariantCulture),
            ["stopped"] = StopRequested.ToString(),
            ["batch"] = part.Batches.ToString(CultureInfo.InvariantCulture),
            ["batchCount"] = batchCount.ToString(CultureInfo.InvariantCulture),
            ["lossSum"] = part.LossSum.ToString("R", CultureInfo.InvariantCulture),
            ["samples"] = part.Samples.ToString(CultureInfo.InvariantCulture)
        };
        for (int i = 0; i < options.Callbacks.Count; i++) {
            if (options.Callbacks[i].SaveState() is string text) {
                state[$"callback{i}"] = text;
            }
        }
        if (options.KeepCheckpoints is 1) {
            Checkpoint.Save(path, Model, Optimizer, state, average);
            return;
        }
        string complete = path + ".new";                         // the older files move only once the new one is safe
        Checkpoint.Save(complete, Model, Optimizer, state, average);
        for (int age = options.KeepCheckpoints - 1; age > 0; age--) {
            if (File.Exists(Numbered(path, age - 1))) {
                File.Move(Numbered(path, age - 1), Numbered(path, age), overwrite: true);
            }
        }
        File.Move(complete, path, overwrite: true);
    }

    private int Restore(string path, DataLoader training) {
        Answers.Build(Model, training);
        Dictionary<string, string> state = Checkpoint.Load(path, Model, Optimizer);
        foreach ((string name, Tensor value) in Checkpoint.LoadExtra(path)) {
            average[name] = value;
        }
        for (int i = 0; i < options.Callbacks.Count; i++) {
            if (state.TryGetValue($"callback{i}", out string? text)) {
                options.Callbacks[i].LoadState(text);
            }
        }
        Step = int.Parse(state["step"], CultureInfo.InvariantCulture);
        Optimizer.LearningRate = float.Parse(state["learningRate"], CultureInfo.InvariantCulture);
        RateFactor = float.Parse(state.GetValueOrDefault("rateFactor", "1"), CultureInfo.InvariantCulture);
        StopRequested = bool.Parse(state["stopped"]);
        finishedPart = new EpochPart(int.Parse(state.GetValueOrDefault("batch", "0"), CultureInfo.InvariantCulture), double.Parse(state.GetValueOrDefault("lossSum", "0"), CultureInfo.InvariantCulture),
                                     int.Parse(state.GetValueOrDefault("samples", "0"), CultureInfo.InvariantCulture));
        if (finishedPart.Batches > 0 && state["batchCount"] != training.BatchCount.ToString(CultureInfo.InvariantCulture)) {
            throw new InvalidOperationException($"{path} was saved within an epoch of {state["batchCount"]} batches, but there are {training.BatchCount} now. Use the same data and batch size to continue.");
        }
        return int.Parse(state["epoch"], CultureInfo.InvariantCulture);
    }
}
