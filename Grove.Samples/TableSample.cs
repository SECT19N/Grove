using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Goes from a raw table to predictions, and compares a neural network with boosted trees.</summary>
static class TableSample {
    /// <summary>Runs the sample.</summary>
    /// <param name="arguments">CSV or TSV file with a header, and the name of the column to predict. Without them, it makes up a table of house sales.</param>
    public static void Run(string[] arguments) {
        if (arguments.Length is 1) {
            throw new ArgumentException("Name also the column to predict.");
        }
        (CsvTable table, string target) = arguments.Length is 0 ? (MadeUpHouses(), "price") : (CsvTable.Load(arguments[0]), arguments[1]);
        CsvTable[] parts = table.Split(new Random(1), 0.8, 0.2);
        TablePreparation preparation = TablePreparation.Fit(parts[0], target);           // learns from the training rows only
        Console.WriteLine($"{table.RowCount} rows\n{preparation}\n{preparation.FeatureNames.Length} inputs for the model\n");

        Tensor.Seed(1);
        TableModel model = new(Networks.Mlp([64, 32], preparation.OutputCount, dropout: 0.1f), preparation);
        model.Fit(parts[0], epochs: 60, optimizer: new AdamW(0.003f), quiet: true);
        TensorDataset training = preparation.Samples(parts[0]), test = preparation.Samples(parts[1]);
        BoostedTrees trees = preparation.Classes is null ? BoostedTrees.FitValues(training.Inputs, training.Targets) : BoostedTrees.FitClasses(training.Inputs, training.Targets, preparation.OutputCount);
        Tensor guesses = trees.Predict(test.Inputs);
        double treeScore = preparation.Classes is null ? 1 - (guesses.Reshape(-1) - test.Targets.Reshape(-1)).Square().Mean().Item() / MathOps.Var(test.Targets.Reshape(-1), 0, unbiased: false).Item()
            : ClassificationMetrics.Accuracy(guesses, test.Targets);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"Neural network: {model.ScoreName} {model.Score(parts[1]):F3}\nBoosted trees:  {model.ScoreName} {treeScore:F3}\n\nWorth of each column for the network:"));
        foreach ((string column, double worth) in model.ColumnWorth(parts[1], new Random(1))) {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {column,-14} {worth,7:F3}"));
        }

        string path = Path.Combine(Path.GetTempPath(), "table.safetensors");
        model.Save(path);
        CsvTable fresh = parts[1].Rows([0, 1, 2]);
        Console.WriteLine($"\nLoaded from {path}:");
        foreach ((string guess, string truth) in TableModel.Load(path).Predict(fresh).Zip(fresh.Column(target))) {
            Console.WriteLine($"  guess {guess}, truth {truth}");
        }
    }

    /// <summary>House sales with gaps, dates and texts. Prices rise over time and are higher in spring.</summary>
    static CsvTable MadeUpHouses() {
        Random random = new(5);
        string[] towns = ["Oakfield", "Riverside", "Hilltop", "Lakeview"], heating = ["gas", "heat pump", "oil"];
        return CsvTable.FromRows(["area", "town", "heating", "sold", "garden", "remark", "price"], Enumerable.Range(0, 3000).Select(number => {
            int area = random.Next(40, 220), town = random.Next(towns.Length), heat = random.Next(heating.Length);
            DateTime sold = new DateTime(2020, 1, 1).AddDays(random.Next(5 * 365));
            bool hasGarden = random.Next(3) > 0;
            double price = area * (2200 + 500 * town) + (hasGarden ? 40000 : 0) + heat * -8000 + (sold - new DateTime(2020, 1, 1)).TotalDays * 40 + (sold.Month is 4 or 5 or 6 ? 30000 : 0) + random.Next(-15000, 15000);
            return (string[]) [random.Next(12) is 0 ? "NA" : $"{area}", random.Next(300) is 0 ? $"Village {number}" : towns[town], random.Next(8) is 0 ? "" : heating[heat], $"{sold:yyyy-MM-dd}",
                hasGarden ? "yes" : "no", $"sale {number}", $"{Math.Round(price / 100) * 100}"];
        }));
    }
}
