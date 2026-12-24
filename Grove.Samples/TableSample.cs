using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Compares a neural network with boosted trees on a CSV file.</summary>
static class TableSample {
    /// <summary>Runs the sample.</summary>
    /// <param name="arguments">CSV file with a header, and the name of the column to predict.</param>
    public static void Run(string[] arguments) {
        if (arguments.Length < 2) {
            throw new ArgumentException("Name a CSV file and the column to predict.");
        }
        CsvTable table = CsvTable.Load(arguments[0]);
        string[] columns = [.. table.Columns.Where(column => column != arguments[1]
            && table.Column(column).All(text => string.IsNullOrWhiteSpace(text) || float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out _)))];
        if (columns.Length is 0) {
            throw new ArgumentException("The file has no numeric columns.");
        }
        string[] answers = table.Column(arguments[1]);
        CategoryEncoder classes = new(answers);
        Console.WriteLine($"{table.RowCount} rows, {columns.Length} numeric columns, classes: {string.Join(", ", classes.Categories)}");

        // Everything learned from data, such as means, must come from the training rows only.
        int[] order = [.. Enumerable.Range(0, table.RowCount)];
        new Random(1).Shuffle(order);
        int trainingCount = table.RowCount * 4 / 5;
        Tensor Rows(Tensor values, Range range) => values.IndexSelect(0, Tensor.FromArray(Array.ConvertAll(order[range], row => (float) row), order[range].Length));
        Tensor all = table.ToTensor(columns), labels = classes.ToIds(answers);
        Tensor training = Rows(all, ..trainingCount), test = Rows(all, trainingCount..), medians = Tables.MedianWithoutMissing(training);
        training = Tables.FillMissing(training, medians);
        test = Tables.FillMissing(test, medians);
        ColumnScaler scaler = ColumnScaler.Standard(training);
        Tensor trainingLabels = Rows(labels, ..trainingCount), testLabels = Rows(labels, trainingCount..);

        BoostedTrees trees = BoostedTrees.FitClasses(training, trainingLabels, classes.Categories.Length);
        Console.WriteLine($"Boosted trees:  accuracy {ClassificationMetrics.Accuracy(trees.Predict(test), testLabels):F3}");
        Tensor.Seed(1);
        Trainer trainer = new(Networks.Mlp([64, 32], classes.Categories.Length, dropout: 0.1f), new CrossEntropyLoss(), new AdamW(0.003f), new TrainingOptions { Epochs = 60 });
        trainer.Fit(new DataLoader(new TensorDataset(scaler.Apply(training), trainingLabels), 32, shuffle: true));
        Console.WriteLine($"Neural network: accuracy {ClassificationMetrics.Accuracy(trainer.Predict(scaler.Apply(test)), testLabels):F3}");
    }
}
