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

    /// <summary>Scores to report. They use the validation data if there is any, and the training data otherwise.</summary>
    public IReadOnlyList<Metric> Metrics { get; init; } = [];

    /// <summary>Extra actions during training.</summary>
    public IReadOnlyList<Callback> Callbacks { get; init; } = [];

    /// <summary>File for saving everything after each epoch, or null.</summary>
    public string? CheckpointPath { get; init; }

    /// <summary>Continue from <see cref="CheckpointPath"/> if that file exists.</summary>
    public bool Resume { get; init; }

    /// <summary>Start of the random choices inside the model, such as dropout.</summary>
    public int Seed { get; init; }
}

/// <summary>What happened in one epoch.</summary>
/// <param name="Epoch">Number of the epoch, from 1.</param>
/// <param name="TrainingLoss">Mean loss while training.</param>
/// <param name="ValidationLoss">Mean loss on the validation data, or null without any.</param>
/// <param name="Metrics">Scores by name.</param>
/// <param name="LearningRate">Rate of the last update.</param>
/// <param name="Duration">Time spent.</param>
public sealed record EpochResult(int Epoch, double TrainingLoss, double? ValidationLoss, IReadOnlyDictionary<string, double> Metrics,
                                 double LearningRate, TimeSpan Duration) {
    /// <summary>Looks up a value.</summary>
    /// <param name="metric">Name of a metric, or null for the validation loss, or the training loss without validation data.</param>
    /// <returns>The value.</returns>
    public double Value(string? metric) => metric is null ? ValidationLoss ?? TrainingLoss
        : Metrics.TryGetValue(metric, out double value) ? value
        : throw new ArgumentException($"There is no metric '{metric}'. Metrics: {string.Join(", ", Metrics.Keys)}.", nameof(metric));
}

/// <summary>Trains a model on batches.</summary>
public sealed class Trainer {
    private readonly Loss loss;
    private readonly TrainingOptions options;
    private readonly Dictionary<string, Tensor> average = [];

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
    }

    /// <summary>The model.</summary>
    public Module Model { get; }

    /// <summary>The optimizer.</summary>
    public Optimizer Optimizer { get; }

    /// <summary>Updates made so far.</summary>
    public int Step { get; private set; }

    /// <summary>Updates in the whole run.</summary>
    public int TotalSteps { get; private set; }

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
        average.Clear();
        int firstEpoch = options.Resume && File.Exists(options.CheckpointPath) ? Restore(options.CheckpointPath, training) : 0;
        List<EpochResult> history = [];
        foreach (Callback callback in options.Callbacks) {
            callback.OnStart(this, firstEpoch);
        }
        for (int epoch = firstEpoch; epoch < options.Epochs && !StopRequested; epoch++) {
            Stopwatch clock = Stopwatch.StartNew();
            training.Epoch = epoch;                              // the same order again after resuming
            if (validation is not null) {
                validation.Epoch = epoch;
            }
            double trainingLoss = RunEpoch(training, measure: validation is null, cancellation);
            WithAverage(() => {
                double? validationLoss = validation is null ? null : Evaluate(validation, cancellation);
                Dictionary<string, double> scores = options.Metrics.ToDictionary(metric => metric.Name, metric => metric.Compute());
                EpochResult result = new(epoch + 1, trainingLoss, validationLoss, scores, Optimizer.LearningRate, clock.Elapsed);
                history.Add(result);
                foreach (Callback callback in options.Callbacks) {
                    callback.OnEpochEnd(this, result);
                }
            });
            if (options.CheckpointPath is not null) {
                Store(options.CheckpointPath, epoch + 1);
            }
        }
        return history;
    }

    /// <summary>Measures the loss and all metrics without learning.</summary>
    /// <param name="data">Batches to check.</param>
    /// <param name="cancellation">Stops between two batches.</param>
    /// <returns>The mean loss. Read the scores from the metrics.</returns>
    public double Evaluate(DataLoader data, CancellationToken cancellation = default) {
        foreach (Metric metric in options.Metrics) {
            metric.Reset();
        }
        return InEvaluation(() => {
            double sum = 0;
            int samples = 0;
            foreach (Sample batch in data) {
                cancellation.ThrowIfCancellationRequested();
                Tensor prediction = Model.Forward(batch.Input);
                int size = batch.Input.Size(0);
                sum += loss.Compute(prediction, batch.Target).Item() * size;
                samples += size;
                foreach (Metric metric in options.Metrics) {
                    metric.Update(prediction, batch.Target);
                }
            }
            return sum / samples;
        });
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

    /// <summary>Replaces the weights of the model by their running average. Call it after training if you use <see cref="TrainingOptions.AverageDecay"/>.</summary>
    public void UseAverage() {
        foreach ((string name, Parameter parameter) in Model.NamedParameters()) {
            parameter.Value = average.GetValueOrDefault(name, parameter.Value);
        }
    }

    private double RunEpoch(DataLoader training, bool measure, CancellationToken cancellation) {
        foreach (Metric metric in options.Metrics) {
            metric.Reset();
        }
        Model.SetTraining(true);
        double sum = 0;
        int samples = 0, index = 0, groupSize = 1;
        foreach (Sample batch in training) {
            cancellation.ThrowIfCancellationRequested();
            if (index % options.AccumulationSteps is 0) {
                Model.ZeroGrad();
                groupSize = Math.Min(options.AccumulationSteps, training.BatchCount - index);    // the last group may be smaller
            }
            Tensor.Seed(unchecked(options.Seed * 1_000_003 + Step * options.AccumulationSteps + index % options.AccumulationSteps));
            Tensor prediction = Model.Forward(batch.Input), value = loss.Compute(prediction, batch.Target);
            float number = value.Item();
            if (!float.IsFinite(number)) {
                throw new InvalidOperationException($"The loss became {number} at update {Step + 1}. Try a lower learning rate or set ClipNorm.");
            }
            (value / groupSize).Backward();
            sum += (double) number * batch.Input.Size(0);
            samples += batch.Input.Size(0);
            if (measure) {
                foreach (Metric metric in options.Metrics) {
                    metric.Update(prediction.Detach(), batch.Target);
                }
            }
            index++;
            if (index % options.AccumulationSteps is 0 || index == training.BatchCount) {
                UpdateWeights();
            }
        }
        Model.ZeroGrad();
        return sum / samples;
    }

    private void UpdateWeights() {
        Parameter[] parameters = [.. Model.Parameters().Where(parameter => parameter.Grad is not null)];
        if (options.ClipNorm is float limit) {
            Gradients.ClipGradNorm(parameters, limit);
        }
        if (options.Schedule is not null) {
            Optimizer.LearningRate = (float) options.Schedule(Step, TotalSteps);
        }
        Optimizer.Step(parameters);
        Step++;
        foreach (Callback callback in options.Callbacks) {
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

    private void Store(string path, int finishedEpochs) {
        Dictionary<string, string> state = new() {
            ["epoch"] = finishedEpochs.ToString(CultureInfo.InvariantCulture),
            ["step"] = Step.ToString(CultureInfo.InvariantCulture),
            ["learningRate"] = Optimizer.LearningRate.ToString("R", CultureInfo.InvariantCulture),
            ["stopped"] = StopRequested.ToString()
        };
        for (int i = 0; i < options.Callbacks.Count; i++) {
            if (options.Callbacks[i].SaveState() is string text) {
                state[$"callback{i}"] = text;
            }
        }
        Checkpoint.Save(path, Model, Optimizer, state, average);
    }

    private int Restore(string path, DataLoader training) {
        if (!Model.Parameters().Any()) {
            Model.Build(training.First().Input);
        }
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
        StopRequested = bool.Parse(state["stopped"]);
        return int.Parse(state["epoch"], CultureInfo.InvariantCulture);
    }
}
