using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train;

/// <summary>Training in one line, with settings that work well for most models. Use <see cref="Trainer"/> for everything beyond that.</summary>
/// <remarks>
/// <para>The shortest way to a trained model. Change to a <see cref="Trainer"/> when you need checkpoints or more control.</para>
/// <para>Without an optimizer, it is <see cref="AdamW"/> with a rate of 0.001. The rate rises during the first 5 percent of the updates and then falls slowly to 0.
/// With <see cref="CrossEntropyLoss"/> and without metrics, the accuracy is reported, also for each such output in a <see cref="MultiLoss"/>. More in the <see href="https://sect19n.github.io/Grove/guides/getting-started.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="QuickTraining" /></example>
public static class QuickTraining {
    const int UsualBatch = 32;

    /// <summary>Trains a model on a dataset.</summary>
    /// <param name="model">Model to train.</param>
    /// <param name="training">Samples to learn from. They are shuffled for each epoch.</param>
    /// <param name="loss">What to make small, such as <see cref="CrossEntropyLoss"/> for classes or <see cref="MseLoss"/> for numbers.</param>
    /// <param name="epochs">Passes over the data.</param>
    /// <param name="validation">Samples for checking, or null.</param>
    /// <param name="batchSize">Samples per update.</param>
    /// <param name="optimizer">How to change the weights. Its learning rate is the highest one of the run. Null for the usual one.</param>
    /// <param name="metrics">Scores to report, or null for the usual ones.</param>
    /// <param name="transform">Changes each training sample, for example an augmentation, or null.</param>
    /// <param name="callbacks">Extra actions, such as early stopping or a report, or null.</param>
    /// <param name="quiet">Show no progress bar.</param>
    /// <returns>One result for each epoch.</returns>
    public static List<EpochResult> Fit(this Module model, IDataset<Sample> training, Loss loss, int epochs = 10, IDataset<Sample>? validation = null, int batchSize = UsualBatch,
                                        Optimizer? optimizer = null, IReadOnlyList<Metric>? metrics = null, Func<Sample, Random, Sample>? transform = null,
                                        IReadOnlyList<Callback>? callbacks = null, bool quiet = false)
        => model.Fit(new DataLoader(training, batchSize, shuffle: true, transform: transform, workers: WorkersFor(training)), loss, epochs,
                     validation is null ? null : new DataLoader(validation, batchSize, workers: WorkersFor(validation)), optimizer, metrics, callbacks, quiet);

    /// <summary>Trains a model on tensors.</summary>
    /// <param name="model">Model to train.</param>
    /// <param name="inputs">Inputs, [samples, ...].</param>
    /// <param name="targets">Wanted outputs or class ids, [samples, ...].</param>
    /// <param name="loss">What to make small.</param>
    /// <param name="epochs">Passes over the data.</param>
    /// <param name="validationShare">Share of the samples to keep for checking, such as 0.2. They are chosen at random, but always the same ones.</param>
    /// <param name="batchSize">Samples per update.</param>
    /// <param name="optimizer">How to change the weights, or null for the usual one.</param>
    /// <param name="metrics">Scores to report, or null for the usual ones.</param>
    /// <param name="callbacks">Extra actions, or null.</param>
    /// <param name="quiet">Show no progress bar.</param>
    /// <returns>One result for each epoch.</returns>
    public static List<EpochResult> Fit(this Module model, Tensor inputs, Tensor targets, Loss loss, int epochs = 10, double validationShare = 0, int batchSize = UsualBatch,
                                        Optimizer? optimizer = null, IReadOnlyList<Metric>? metrics = null, IReadOnlyList<Callback>? callbacks = null, bool quiet = false) {
        if (validationShare is < 0 or >= 1) {
            throw new ArgumentOutOfRangeException(nameof(validationShare), "The share must be at least 0 and below 1.");
        }
        TensorDataset all = new(inputs, targets);
        if (validationShare is 0) {
            return model.Fit(all, loss, epochs, null, batchSize, optimizer, metrics, null, callbacks, quiet);
        }
        Subset<Sample>[] parts = DatasetSplit.Random(all, new Random(0), 1 - validationShare, validationShare);
        return model.Fit(parts[0], loss, epochs, parts[1], batchSize, optimizer, metrics, null, callbacks, quiet);
    }

    /// <summary>Trains a model on batches that you prepare yourself.</summary>
    /// <param name="model">Model to train.</param>
    /// <param name="training">Batches to learn from.</param>
    /// <param name="loss">What to make small.</param>
    /// <param name="epochs">Passes over the data.</param>
    /// <param name="validation">Batches for checking, or null.</param>
    /// <param name="optimizer">How to change the weights, or null for the usual one.</param>
    /// <param name="metrics">Scores to report, or null for the usual ones.</param>
    /// <param name="callbacks">Extra actions, or null.</param>
    /// <param name="quiet">Show no progress bar.</param>
    /// <returns>One result for each epoch.</returns>
    public static List<EpochResult> Fit(this Module model, DataLoader training, Loss loss, int epochs = 10, DataLoader? validation = null, Optimizer? optimizer = null,
                                        IReadOnlyList<Metric>? metrics = null, IReadOnlyList<Callback>? callbacks = null, bool quiet = false) {
        optimizer ??= new AdamW();
        double rate = optimizer.LearningRate;
        List<EpochResult> history = new Trainer(model, loss, optimizer, new TrainingOptions {
            Epochs = epochs, Metrics = MetricsFor(loss, metrics), Callbacks = [.. quiet ? [] : (Callback[]) [new ProgressBar()], .. callbacks ?? []],
            Schedule = (step, total) => Schedulers.WarmupCosine(rate, Math.Clamp(total / 20, 1, 500))(step, total)
        }).Fit(training, validation);
        optimizer.LearningRate = (float) rate;                      // ready for another call with the same optimizer
        return history;
    }

    /// <summary>Measures a finished model on data that it has not seen.</summary>
    /// <param name="model">The model.</param>
    /// <param name="data">Test samples.</param>
    /// <param name="loss">The loss of the training.</param>
    /// <param name="metrics">Scores to measure. Without any, the usual ones.</param>
    /// <returns>Loss and scores.</returns>
    public static TestResult Evaluate(this Module model, IDataset<Sample> data, Loss loss, params Metric[] metrics)
        => new Trainer(model, loss, new Sgd(0), new TrainingOptions { Metrics = MetricsFor(loss, metrics.Length is 0 ? null : metrics) }).Test(new DataLoader(data, UsualBatch, workers: WorkersFor(data)));

    /// <summary>Runs a model on many samples without learning, in batches that fit in memory.</summary>
    /// <param name="model">The model.</param>
    /// <param name="inputs">Inputs, [samples, ...].</param>
    /// <param name="batchSize">Samples to run at once.</param>
    /// <returns>Model outputs, [samples, ...].</returns>
    public static Tensor Predict(this Module model, Tensor inputs, int batchSize = UsualBatch) => new Trainer(model, new MseLoss(), new Sgd(0)).Predict(inputs, batchSize);

    /// <summary>Runs a model with named inputs on many samples without learning.</summary>
    /// <param name="model">The model.</param>
    /// <param name="inputs">Inputs by name, each [samples, ...].</param>
    /// <param name="batchSize">Samples to run at once.</param>
    /// <returns>Model outputs by name, each [samples, ...].</returns>
    public static IReadOnlyDictionary<string, Tensor> Predict(this MultiModule model, IReadOnlyDictionary<string, Tensor> inputs, int batchSize = UsualBatch)
        => new Trainer(model, new MseLoss(), new Sgd(0)).Predict(inputs, batchSize);

    private static IReadOnlyList<Metric> MetricsFor(Loss loss, IReadOnlyList<Metric>? metrics) => metrics ?? loss switch {
        MultiLoss several => [.. several.Parts.Where(part => AccuracyFor(part.Loss) is not null).Select(part => new OutputMetric(part.Output, AccuracyFor(part.Loss)!))],
        _ => AccuracyFor(loss) is { } accuracy ? [accuracy] : []
    };

    // These losses find the classes in the last dimension, also when there is a class per token.
    private static Accuracy? AccuracyFor(Loss loss) => loss switch {
        CrossEntropyLoss classes => new Accuracy(classDimension: -1, classes.IgnoreIndex),
        SoftCrossEntropyLoss => new Accuracy(classDimension: -1),
        _ => null
    };

    // Tensors in memory need no preparation, so background work would only cost time.
    private static int WorkersFor(IDataset<Sample> data) => data is TensorDataset or MultiTensorDataset ? 0 : Math.Clamp(Environment.ProcessorCount / 2, 1, 4);
}
