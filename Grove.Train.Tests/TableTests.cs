using Grove.Data;
using Grove.Models;

namespace Grove.Train.Tests;

/// <summary>Tests for the way from raw tables to predictions.</summary>
public class TableTests {
    const string Text = """
        size,color,bought,note,code,price
        1,red,2024-01-01,first,7,10.5
        3,blue,2024-12-31,second,7,30.5
        NA,red,,third,7,20.5
        5,?,2024-07-01,fourth,7,50.5
        2,green,2024-01-08,fifth,7,
        """;

    static CsvTable Read(string text) => CsvTable.Read(new StringReader(text));

    /// <summary>Kinds, gaps, rare texts and useless columns are found.</summary>
    [Fact]
    public void StudiesColumns() {
        TablePreparation preparation = TablePreparation.Fit(Read(Text), "price", new TableOptions { Kinds = new Dictionary<string, ColumnKind> { ["note"] = ColumnKind.Ignored } });
        Assert.Equal([ColumnKind.Number, ColumnKind.Category, ColumnKind.Date, ColumnKind.Ignored, ColumnKind.Ignored], preparation.Columns.Select(column => column.Kind));
        Assert.Equal(["size", "size = (missing)", "color = red", "color = (other)", "color = (missing)", "bought: days", "bought: year", "bought: month (sine)", "bought: month (cosine)", "bought: day",
            "bought: weekday (sine)", "bought: weekday (cosine)", "bought = (missing)"], preparation.FeatureNames);
        Assert.Contains("always has the same value", preparation.Columns[4].Reason);
        Assert.Contains("price: to predict, a number", preparation.ToString());
        Assert.Null(preparation.Classes);
        Assert.Equal(1, preparation.OutputCount);
    }

    /// <summary>The inputs match a calculation by hand. Months are points on a circle.</summary>
    [Fact]
    public void NumbersMatchByHand() {
        TablePreparation preparation = TablePreparation.Fit(Read(Text), "price");
        float[] inputs = preparation.Inputs(Read(Text)).ToArray();
        float[] Column(string name) => [.. inputs.Chunk(preparation.FeatureNames.Length).Select(row => row[Array.IndexOf(preparation.FeatureNames, name)])];
        // 1, 3, 2.5 (the median), 5, 2 have mean 2.7 and variance 1.76.
        Check.Close([.. new[] { 1, 3, 2.5, 5, 2 }.Select(value => (float) ((value - 2.7) / Math.Sqrt(1.76)))], Column("size"), 1e-5);
        Assert.Equal([0, 0, 1, 0, 0], Column("size = (missing)"));
        Assert.Equal([1, 0, 1, 0, 0], Column("color = red"));
        Assert.Equal([0, 1, 0, 0, 1], Column("color = (other)"));
        Assert.Equal([0, 0, 0, 1, 0], Column("color = (missing)"));
        float[] days = Column("bought: days");
        Assert.Equal(7f / 365, (days[4] - days[0]) / (days[1] - days[0]), 1e-5f);
        Assert.Equal(days[0], preparation.Inputs(Read(Text).Rows([0, 0])).ToArray()[Array.IndexOf(preparation.FeatureNames, "bought: days")]);

        TensorDataset samples = preparation.Samples(Read(Text));
        Assert.Equal(4, samples.Count);                              // one row has no price
        Check.Close([10.5f, 30.5f, 20.5f, 50.5f], preparation.Numbers(samples.Targets), 1e-4);
        Assert.Equal(0, samples.Targets.ToArray().Average(), 1e-5f);
    }

    /// <summary>New rows may have texts that were never seen, new gaps, another order of columns, and no target.</summary>
    [Fact]
    public void NewRowsNeverBreak() {
        TablePreparation original = TablePreparation.Fit(Read(Text), "price"), preparation = TablePreparation.FromJson(original.ToJson());
        CsvTable fresh = Read("note,color,extra,bought,code,size\nx,pink,1,2030-02-03,,\ny,red,1,null,9,4\n");
        Tensor inputs = preparation.Inputs(fresh);
        Assert.Equal([2, original.FeatureNames.Length], inputs.Shape);
        Assert.All(inputs.ToArray(), value => Assert.True(float.IsFinite(value)));
        Assert.Equal(original.Inputs(fresh).ToArray(), inputs.ToArray());
        Assert.Contains("There is no column 'bought'", Assert.Throws<ArgumentException>(() => preparation.Inputs(Read("size,color,code,note\n1,red,7,x\n"))).Message);
        Assert.Contains("'big'", Assert.Throws<InvalidDataException>(() => preparation.Inputs(Read("size,color,bought,code,note\nbig,red,,7,x\n"))).Message);
        Assert.Throws<InvalidDataException>(() => TablePreparation.FromJson("{}"));
    }

    /// <summary>Unclear columns are left out with a reason, and options decide them.</summary>
    [Fact]
    public void ExplainsUnclearColumns() {
        string text = "when,mostly,id,kind\n" + string.Concat(Enumerable.Range(1, 40).Select(i => $"{i % 12 + 1:00}/05/2024 , {(i is 7 ? "unknown" : i.ToString())},name{i},{i % 2}\n"));
        ColumnPlan[] plans = [.. TablePreparation.Fit(Read(text + "1/02/2023,1,x,0\n"), null).Columns];
        Assert.Contains("DateFormats", plans[0].Reason);
        Assert.Contains("'unknown'. Add it to MissingTexts", plans[1].Reason);
        Assert.Contains("41 different texts", plans[2].Reason);

        TablePreparation chosen = TablePreparation.Fit(Read(text), "kind", new TableOptions { DateFormats = ["MM/dd/yyyy"], MissingTexts = ["unknown"] });
        Assert.Equal([ColumnKind.Date, ColumnKind.Number, ColumnKind.Ignored], chosen.Columns.Select(column => column.Kind));
        Assert.Equal(["0", "1"], chosen.Classes);
        Assert.Throws<ArgumentException>(() => TablePreparation.Fit(Read(text), "kind", new TableOptions { Kinds = new Dictionary<string, ColumnKind> { ["mostly"] = ColumnKind.Number } }));
        Assert.Throws<ArgumentException>(() => TablePreparation.Fit(Read(text), "nothing"));
        Assert.Contains("nothing to learn", Assert.Throws<ArgumentException>(() => TablePreparation.Fit(Read("a,b\n1,2\n2,2\n"), "b")).Message);
    }

    /// <summary>Times of day are read and lie on a circle too.</summary>
    [Fact]
    public void ReadsTimes() {
        TablePreparation preparation = TablePreparation.Fit(Read("at\n2024-01-01 00:00\n2024-01-01 06:00\n2024-01-01 18:00\n"), null);
        Assert.Equal(["at: hour (sine)", "at: hour (cosine)"], preparation.FeatureNames[^2..]);
        float[] sine = [.. preparation.Inputs(Read("at\n2024-01-01 00:00\n2024-01-01 06:00\n2024-01-01 18:00\n")).ToArray().Chunk(9).Select(row => row[7])];
        Assert.Equal(0, sine[0], 1e-5f);
        Assert.Equal(-sine[1], sine[2], 1e-5f);
    }

    static CsvTable Orders(int count) {
        Random random = new(3);
        return CsvTable.FromRows(["size", "color", "day", "noise", "price", "kind"], Enumerable.Range(0, count).Select(_ => {
            int size = random.Next(1, 10), color = random.Next(3);
            DateTime day = new DateTime(2024, 1, 1).AddDays(random.Next(700));
            double price = 10 * size + 40 * color + (day.Month is 12 ? 50 : 0);
            return (string[]) [random.Next(20) is 0 ? "" : size.ToString(), ((string[]) ["red", "green", "blue"])[color], $"{day:yyyy-MM-dd}", $"{random.Next(100)}", $"{price}", price > 90 ? "dear" : "cheap"];
        }));
    }

    /// <summary>A model learns from raw rows, comes back from its file, and knows which columns matter.</summary>
    [Theory]
    [InlineData("price")]
    [InlineData("kind")]
    public void LearnsSavesAndExplains(string target) {
        Tensor.Seed(1);
        CsvTable[] parts = Orders(800).Split(new Random(1), 0.8, 0.2);
        string leak = target is "price" ? "kind" : "price";
        TablePreparation preparation = TablePreparation.Fit(parts[0], target, new TableOptions { Kinds = new Dictionary<string, ColumnKind> { [leak] = ColumnKind.Ignored } });
        TableModel model = new(Networks.Mlp([32, 32], preparation.OutputCount), preparation);
        model.Fit(parts[0], epochs: 30, quiet: true);
        Assert.True(model.Score(parts[1]) > 0.85, $"{model.ScoreName} {model.Score(parts[1])}");
        List<(string Column, double Worth)> worth = model.ColumnWorth(parts[1], new Random(1));
        Assert.Equal("color", worth[0].Column);
        Assert.Equal(["size", "color", "day", "noise"], worth.Select(entry => entry.Column).Order(StringComparer.Ordinal).OrderBy(name => Array.IndexOf(["size", "color", "day", "noise"], name)));
        Assert.True(Math.Abs(worth.Single(entry => entry.Column is "noise").Worth) < 0.1);

        string path = Path.GetTempFileName();
        try {
            model.Save(path);
            TableModel loaded = TableModel.Load(path);
            Assert.Equal(model.Predict(parts[1]), loaded.Predict(parts[1]));
            Assert.Equal(model.ScoreName, loaded.ScoreName);
        } finally {
            File.Delete(path);
        }
        Assert.Equal(parts[1].RowCount, model.Predict(parts[1]).Length);
        if (target is "kind") {
            Assert.All(model.Predict(parts[1]), answer => Assert.Contains(answer, (string[]) ["cheap", "dear"]));
            Assert.Equal(1, model.PredictChances(parts[1].Rows([0])).Sum().Item(), 1e-5f);
            Assert.Throws<InvalidOperationException>(() => model.PredictNumbers(parts[1]));
        } else {
            Assert.Throws<InvalidOperationException>(() => model.PredictChances(parts[1]));
        }
    }
}
