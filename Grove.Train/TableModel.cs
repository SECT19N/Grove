using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train;

/// <summary>A network and the preparation of its table, which belong together. It goes from raw rows to answers.</summary>
/// <remarks>Use it for raw tables with texts, dates and gaps. For fewer than a few thousand rows, also try <c>BoostedTrees</c>. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="TableModel" /></example>
public sealed class TableModel {
    const string PreparationNote = "table";

    /// <summary>Joins a network and a preparation.</summary>
    /// <param name="network">Network with <see cref="TablePreparation.OutputCount"/> outputs.</param>
    /// <param name="preparation">Preparation that was made from the training rows, with a target.</param>
    public TableModel(Module network, TablePreparation preparation) {
        if (preparation.Target is null) {
            throw new ArgumentException("The preparation needs a target column.", nameof(preparation));
        }
        Network = network;
        Preparation = preparation;
    }

    /// <summary>The network.</summary>
    public Module Network { get; }

    /// <summary>The preparation.</summary>
    public TablePreparation Preparation { get; }

    private bool IsRegression => Preparation.Classes is null;

    /// <summary>What <see cref="Score"/> measures.</summary>
    public string ScoreName => IsRegression ? "explained variance" : "accuracy";

    /// <summary>Trains the network.</summary>
    /// <param name="training">Training rows. Rows without a target are left out.</param>
    /// <param name="epochs">Passes over the rows.</param>
    /// <param name="validation">Rows for checking, or null.</param>
    /// <param name="batchSize">Rows per update.</param>
    /// <param name="optimizer">How to change the weights, or null for the usual one.</param>
    /// <param name="callbacks">Extra actions, or null.</param>
    /// <param name="quiet">Show no progress bar.</param>
    /// <returns>One result for each epoch.</returns>
    public List<EpochResult> Fit(CsvTable training, int epochs = 50, CsvTable? validation = null, int batchSize = 32, Optimizer? optimizer = null,
                                 IReadOnlyList<Callback>? callbacks = null, bool quiet = false)
        => Network.Fit(Preparation.Samples(training), IsRegression ? new HuberLoss() : new CrossEntropyLoss(), epochs, validation is null ? null : Preparation.Samples(validation),
                       batchSize, optimizer, callbacks: callbacks, quiet: quiet);

    /// <summary>Predicts the target of new rows.</summary>
    /// <param name="table">Rows. The target column is not needed.</param>
    /// <returns>One text per row, as it would stand in the target column.</returns>
    public string[] Predict(CsvTable table) => Preparation.Answers(Network.Predict(Preparation.Inputs(table), 256));

    /// <summary>Predicts numbers, in the units of the table.</summary>
    /// <param name="table">Rows. The target column is not needed.</param>
    /// <returns>One number per row.</returns>
    public float[] PredictNumbers(CsvTable table) => Preparation.Numbers(Network.Predict(Preparation.Inputs(table), 256));

    /// <summary>Predicts how likely each class is.</summary>
    /// <param name="table">Rows. The target column is not needed.</param>
    /// <returns>Chances shaped [rows, classes], in the order of <see cref="TablePreparation.Classes"/>.</returns>
    public Tensor PredictChances(CsvTable table) => IsRegression ? throw new InvalidOperationException("The target is a number, so there are no classes.")
        : Activations.Softmax(Network.Predict(Preparation.Inputs(table), 256), 1);

    /// <summary>Measures how good the predictions are: the share of right classes, or how much of the ups and downs of the numbers is explained. 1 is perfect. For numbers, 0 is as good as always saying the mean.</summary>
    /// <param name="table">Rows with the target column that played no part in training.</param>
    /// <returns>The score.</returns>
    public double Score(CsvTable table) {
        TensorDataset samples = Preparation.Samples(table);
        Tensor outputs = Network.Predict(samples.Inputs, 256);
        if (!IsRegression) {
            return ClassificationMetrics.Accuracy(outputs, samples.Targets);
        }
        double mean = samples.Targets.ToArray().Average(value => (double) value);
        double Sum(IEnumerable<double> errors) => errors.Sum(error => error * error);
        double total = Sum(samples.Targets.ToArray().Select(value => value - mean));
        return total is 0 ? 0 : 1 - Sum(outputs.ToArray().Zip(samples.Targets.ToArray(), (guess, truth) => (double) guess - truth)) / total;
    }

    /// <summary>Shows which columns the model relies on. Each column is mixed up between the rows, and the loss in score is what it was worth.</summary>
    /// <param name="table">Rows with the target column that played no part in training.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="repeats">Times to mix each column. The mean is less a matter of luck.</param>
    /// <returns>Columns and the score that is lost without them, most important first. Two columns that say the same can both look unimportant.</returns>
    public List<(string Column, double Worth)> ColumnWorth(CsvTable table, Random random, int repeats = 3) {
        double whole = Score(table);
        return [.. Preparation.Columns.Where(column => column.Kind is not ColumnKind.Ignored).Select(column => (column.Name, whole - Enumerable.Range(0, repeats).Average(_ => {
            string[] values = table.Column(column.Name);
            random.Shuffle(values);
            return Score(table.WithColumn(column.Name, values));
        }))).OrderByDescending(entry => entry.Item2)];
    }

    /// <summary>Saves network and preparation in one file.</summary>
    /// <param name="path">File to create or replace.</param>
    public void Save(string path) => ModelFile.Save(path, Network, new Dictionary<string, string> { [PreparationNote] = Preparation.ToJson() });

    /// <summary>Loads a saved model. No other code is needed to predict new rows.</summary>
    /// <param name="path">File written by <see cref="Save"/>.</param>
    /// <returns>The model.</returns>
    public static TableModel Load(string path) {
        SavedModel saved = ModelFile.Open(path);
        return saved.Notes.TryGetValue(PreparationNote, out string? json) ? new TableModel(saved.Model, TablePreparation.FromJson(json))
            : throw new InvalidDataException($"{path} holds no table preparation. Was it saved with TableModel.Save?");
    }
}
