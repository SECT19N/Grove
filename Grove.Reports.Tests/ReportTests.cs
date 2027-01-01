using System.Text.RegularExpressions;
using System.Xml.Linq;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Reports.Tests;

/// <summary>Tests for charts and report files.</summary>
public sealed class ReportTests : IDisposable {
    private readonly string folder = Directory.CreateTempSubdirectory().FullName;

    /// <summary>Removes the test files.</summary>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private string At(string name) => Path.Combine(folder, name);

    static XElement[] Parts(Chart chart, string name) => [.. XDocument.Parse(chart.ToString()).Descendants().Where(element => element.Name.LocalName == name)];

    /// <summary>The page of a search names every run, also failed ones, and draws one chart for each setting.</summary>
    [Fact]
    public void SearchReportShowsEveryRun() {
        SearchTrial Create(double rate, string kind, double value, string? problem = null, bool stopped = false)
            => new(new SearchSettings(("rate", rate), ("kind", kind)), [new EpochResult(1, 1, value, new Dictionary<string, double>(), 0.1, TimeSpan.Zero)], value, stopped, problem, TimeSpan.FromSeconds(2));
        SearchResult result = new([Create(1e-4, "a", 0.9, stopped: true), Create(1e-3, "b", 0.5), Create(1e-2, "a", 0.2), Create(3e-2, "b", 0.3), Create(0.1, "a", 0.4), Create(0.5, "b", 0.6), Create(9, "<odd>", double.NaN, "The loss became NaN")], null, false);
        SearchReport.Write(At("search.html"), result);
        string page = File.ReadAllText(At("search.html"));
        Assert.Contains("7 runs, 1 stopped early, 1 failed", page);
        Assert.Contains("The loss became NaN", page);
        Assert.Contains("log10 of rate", page);
        Assert.Contains("Best loss for each kind", page);
        Assert.Contains("&lt;odd&gt;", page);
        Assert.DoesNotContain("<odd>", page);
        SearchReport.Write(At("failed.html"), new SearchResult([result.Trials[^1]], null, false));
        Assert.Contains("1 failed", File.ReadAllText(At("failed.html")));
    }

    /// <summary>All kinds of charts are valid XML, also with odd names and undefined values, and never contain undefined positions.</summary>
    [Fact]
    public void ChartsAreValid() {
        const string Odd = "<b>\"A\" & 'B'</b>";
        double[,] grid = { { 1, 2, 3 }, { 4, double.NaN, 6 }, { 7, 8, double.PositiveInfinity } };
        Chart[] charts = [
            Chart.Lines(Odd, Odd, [new Series(Odd, [1, double.NaN, 3]), new Series("b", [2, 2, 2])]),
            Chart.Lines("log", "x", [new Series("a", [0, 1, 10, 100], [0, 0.1, 10, 5000])], logX: true, logY: true, mark: 10),
            Chart.Lines("one point", "x", [new Series("a", [5])]), Chart.Lines("nothing", "x", [new Series("a", [])]),
            Chart.Scatter(Odd, Odd, Odd, [new Series(Odd, [1, 2], [3, double.NaN])]),
            Chart.Bars(Odd, [Odd, "b", "c"], [1, -2, double.NaN]), Chart.Bars("zeros", ["a"], [0]),
            Chart.Histogram(Odd, Odd, [1, 1, 1]), Chart.Histogram("h", "x", [1, 2, double.NaN, 5], 4),
            Chart.HeatMap(Odd, [Odd, "b", "c"], ["x", "y", Odd], grid, "rows", "columns", logColor: true), Chart.HeatMap("zeros", ["a"], ["b"], new double[1, 1]),
            Chart.Images(Odd, [Tensor.Rand(3, 4, 5), Tensor.Rand(1, 4, 5)], [Odd, "b"], [true, false]),
            Chart.Contour(Odd, grid, logHeight: true), Chart.Surface(Odd, grid), Chart.Surface("flat", new double[3, 3])
        ];
        foreach (Chart chart in charts) {
            string text = chart.ToString();
            XDocument.Parse(text);
            Assert.DoesNotContain("<b>", text);
            Assert.False(Regex.IsMatch(Regex.Replace(text, "<title>.*?</title>|data-points='.*?'", ""), "NaN|∞|Infinity"), chart.Title);
        }
        charts[0].Save(At("chart.svg"));
        XDocument.Load(At("chart.svg"));
    }

    /// <summary>One line for each tried rate. A line stops before the loss explodes, and a trial without a sweep has only this chart.</summary>
    [Fact]
    public void ShowsTriedRates() {
        RateRun[] runs = [new(0.001, [2, 1.9, 1.8], true), new(0.01, [2, 1.5, 1, 0.5], false), new(1, [2, 500, 9000], true)];
        RateTrial trial = new([], [], 0.01, runs);
        Assert.Equal(["update", "0.001", "0.01 (suggested)", "1"], trial.ToRunsChart().Table[0]);
        Assert.Equal(5, trial.ToRunsChart().Table.Count);
        Assert.Equal("", trial.ToRunsChart().Table[2][3]);
        Assert.Equal(trial.ToRunsChart().Table[0], trial.ToChart().Table[0]);
        Assert.Equal(["learning rate", "loss"], (trial with { Rates = [0.1, 1], Losses = [2, 1] }).ToChart().Table[0]);
        Assert.Equal(9, new RateTrial([], [], null, [.. Enumerable.Range(1, 12).Select(i => new RateRun(i, [2, 1], false))]).ToRunsChart().Table[0].Length);
    }

    /// <summary>Marks are where the values say, and the table holds the numbers.</summary>
    [Fact]
    public void MarksFitTheValues() {
        Chart bars = Chart.Bars("b", ["one", "two"], [5, 10]);
        double[] ends = [.. Parts(bars, "path").Select(path => double.Parse(Regex.Match(path.Attribute("d")!.Value, @"Q([\d.]+)").Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture))];
        double zero = double.Parse(Regex.Match(Parts(bars, "path")[0].Attribute("d")!.Value, @"M([\d.]+)").Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
        Check.Close(2, (ends[1] - zero) / (ends[0] - zero), 0.01);
        Assert.Equal([["name", "value"], ["one", "5"], ["two", "10"]], bars.Table);

        Chart lines = Chart.Lines("l", "epoch", [new Series("a", [1, 2, 3]), new Series("b", [2, 3], [7, 8])]);
        Assert.Equal([["epoch", "a", "b"], ["1", "1", ""], ["2", "2", "7"], ["3", "3", "8"]], lines.Table);
        Assert.DoesNotContain(Parts(lines, "text"), text => text.Value is "1.5");
        Assert.Equal(["1 to 2", "2"], Chart.Histogram("h", "x", [1, 1.5, 3], 2).Table[1]);
        Assert.InRange(Chart.Lines("long", "x", [new Series("a", new double[20_000])], logX: true).Table.Count, 50, 520);
        Assert.Throws<ArgumentException>(() => Chart.Lines("l", "x", [.. Enumerable.Range(0, 9).Select(i => new Series($"{i}", [1]))]));
        Assert.Throws<ArgumentException>(() => Chart.Lines("l", "x", [new Series("a", [1, 2], [1])]));
    }

    /// <summary>Numbers are short and do not depend on the language of the computer.</summary>
    [Theory]
    [InlineData(0, "0"), InlineData(0.98765, "0.9877"), InlineData(12.3456, "12.346"), InlineData(1234.56, "1,234.6"), InlineData(61706, "61.7K"), InlineData(-11_200_000, "-11.2M"), InlineData(0.0000123, "1.23E-5"), InlineData(double.NaN, "–")]
    public void Numbers(double value, string expected) => Assert.Equal([["name", "value"], ["a", expected]], Chart.Bars("b", ["a"], [value]).Table);

    static LabelledImages Pictures() {
        Random random = new(1);
        byte[] labels = [.. Enumerable.Range(0, 40).Select(i => (byte) (i % 2))];
        return new LabelledImages([.. labels.SelectMany(label => Enumerable.Range(0, 64).Select(_ => (byte) (random.Next(100) + 100 * label)))], labels, ["dark <1>", "bright"], 1, 8, 8);
    }

    private List<EpochResult> Fit(HtmlReport report, int epochs, bool resume = false, float rate = 0.01f, params Callback[] more) {
        LabelledImages data = Pictures();
        Tensor.Seed(1);
        Trainer trainer = new(new Sequential(new Flatten(), new Dense(8), new Tanh(), new Dense(2)), new CrossEntropyLoss(), new AdamW(rate), new TrainingOptions {
            Epochs = epochs, Metrics = [new Accuracy(), ConfusionMetric.MacroF1(2)], Callbacks = [report, .. more], CheckpointPath = resume ? At("run.safetensors") : null, Resume = resume
        });
        return trainer.Fit(new DataLoader(data, 8, shuffle: true), new DataLoader(data, 40));
    }

    /// <summary>The page has all parts, refreshes only while training runs, and shows names as text and never as HTML.</summary>
    [Fact]
    public void WritesAReport() {
        string during = "";
        LabelledImages data = Pictures();
        HtmlReport report = new(At("sub/run.html"), "Test <run>") {
            Classes = data.Classes, Examples = data, SampleInput = Tensor.Zeros(1, 1, 8, 8), Pause = TimeSpan.Zero, Settings = new Dictionary<string, string> { ["images"] = "40" }
        };
        report.With("later", () => Chart.Bars("Drawn each time", ["a"], [1]));
        Fit(report, 3, more: new Peek(() => during = File.ReadAllText(At("sub/run.html"))));
        string page = File.ReadAllText(At("sub/run.html"));
        Assert.Contains("http-equiv='refresh'", during);
        Assert.Contains("Running: epoch", during);
        Assert.DoesNotContain("http-equiv='refresh'", page);
        foreach (string part in new[] { "Finished after 3 epochs", "Loss", "accuracy", "Learning rate", "Confusion matrix", "Gradient size", "Examples", "Drawn each time", "Settings", "Layers", "AdamW", "Dense", "data:image/png" }) {
            Assert.Contains(part, page);
        }
        Assert.DoesNotContain("<run>", page);
        Assert.DoesNotContain("dark <1>", page);
        Assert.False(File.Exists(At("sub/run.html.partial")));
    }

    sealed class Peek(Action action) : Callback {
        public override void OnEpochEnd(Trainer trainer, EpochResult result) => action();
    }

    /// <summary>Photos with masks are shown as photo, truth and answer.</summary>
    [Fact]
    public void ShowsMasks() {
        Tensor images = Tensor.Rand(6, 3, 8, 8);
        TensorDataset data = new(images, images.Mean(1).Gt(0.5f));
        HtmlReport report = new(At("masks.html")) { Examples = data };
        new Trainer(new Conv2D(2, 1), new PixelOverlapLoss(), new AdamW(0.01f), new TrainingOptions { Epochs = 1, Callbacks = [report] }).Fit(new DataLoader(data, 3));
        string page = File.ReadAllText(At("masks.html"));
        Assert.Contains("true mask", page);
        Assert.Contains("Hardest images", page);
        Assert.Contains("model, overlap", page);
        Assert.Equal(30, Regex.Count(page, "data:image/png"));             // two times five photos, three pictures each
    }

    /// <summary>One small network for a photo and a number.</summary>
    sealed class TwoAnswers : MultiModule {
        private readonly Module photo, kind, size;

        public TwoAnswers() {
            photo = AddChild(new Sequential(new Flatten(), new Dense(4)), "photo");
            kind = AddChild(new Dense(2), "kind");
            size = AddChild(new Dense(3), "size");
        }

        protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
            Tensor both = Tensor.Cat(1, photo.Forward(inputs["photo"]), inputs["row"]);
            return new Dictionary<string, Tensor> { ["kind"] = kind.Forward(both), ["size"] = size.Forward(both) };
        }
    }

    /// <summary>Every output with classes gets its own matrix with its own names.</summary>
    [Fact]
    public void ShowsSeveralOutputs() {
        MultiTensorDataset data = new(new Dictionary<string, Tensor> { ["photo"] = Tensor.Rand(6, 1, 8, 8), ["row"] = Tensor.Rand(6, 2) },
                                      new Dictionary<string, Tensor> { ["kind"] = Check.Of([0, 1, 0, 1, 0, 1], 6), ["size"] = Check.Of([0, 1, 2, 0, 1, 2], 6) });
        HtmlReport report = new(At("several.html")) { Examples = data, OutputClasses = new Dictionary<string, IReadOnlyList<string>> { ["kind"] = ["cat", "dog"], ["size"] = ["small", "middle", "large"] } };
        MultiLoss loss = new(("kind", new CrossEntropyLoss(), 1), ("size", new CrossEntropyLoss(), 1));
        new TwoAnswers().Fit(data, loss, 1, metrics: [new OutputMetric("kind", ConfusionMetric.MacroF1(2)), new OutputMetric("size", ConfusionMetric.MacroF1(3))], callbacks: [report], quiet: true);
        string page = File.ReadAllText(At("several.html"));
        foreach (string part in new[] { "Confusion matrix of kind", "Confusion matrix of size", "middle", "dog", "Examples" }) {
            Assert.Contains(part, page);
        }
        Assert.True(Regex.Count(page, "data:image/png") >= 6);
    }

    /// <summary>Boxes get frames with names, real ones dashed.</summary>
    [Fact]
    public void ShowsBoxes() {
        TensorDataset data = new(Tensor.Rand(4, 3, 16, 16), Check.Of([.. Enumerable.Repeat((float[]) [0, 2, 2, 9, 9, -1, -1, -1, -1, -1], 4).SelectMany(row => row)], 4, 2, 5));
        Sequential backbone = new(new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1));
        HtmlReport report = new(At("boxes.html")) { Examples = data, Classes = ["<cat>"] };
        new Trainer(new Detector(backbone, 1, 8), new DetectionLoss(), new AdamW(0.01f), new TrainingOptions { Epochs = 1, Callbacks = [report] }).Fit(new DataLoader(data, 2));
        string page = File.ReadAllText(At("boxes.html"));
        Assert.Equal(4, Regex.Count(page, "data:image/png"));
        Assert.Equal(4, Regex.Count(page, "really &lt;cat&gt;"));
        Assert.Throws<ArgumentException>(() => Chart.Frames("x", [Tensor.Zeros(1, 4, 4)], []));
    }

    /// <summary>Real and found shapes are shown next to each other, and colors leave the rest gray.</summary>
    [Fact]
    public void ShowsShapes() {
        Tensor numbers = Tensor.Cat(0, Tensor.Ones(8, 16), Tensor.Zeros(8, 16));
        ListDataset<Sample> data = new([.. Enumerable.Range(0, 4).Select(_ => (Sample) new MultiSample(new Dictionary<string, Tensor> { ["image"] = Tensor.Rand(3, 16, 16) },
            new Dictionary<string, Tensor> { ["objects"] = Check.Of([0, 0, 0, 16, 8], 1, 5), ["masks"] = numbers }))]);
        Sequential backbone = new(new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1));
        HtmlReport report = new(At("shapes.html")) { Examples = data, Classes = ["<cat>"] };
        new Trainer(new MaskDetector(new Detector(backbone, 1, 8), 4, 8), new MaskDetectionLoss(), new AdamW(0.01f), new TrainingOptions { Epochs = 1, Metrics = [MaskPrecision.AtHalf()], Callbacks = [report] })
            .Fit(new DataLoader(data, 2, collate: Collate.Boxes), new DataLoader(data, 2, collate: Collate.Boxes));
        string page = File.ReadAllText(At("shapes.html"));
        Assert.Equal(8, Regex.Count(page, "data:image/png"));
        Assert.Equal(4, Regex.Count(page, "really &lt;cat&gt;"));

        Tensor painted = Chart.Paint(Tensor.Full(0.5f, 1, 16, 16), numbers, 1);
        Check.Close([37 / 255f, 125 / 255f, 224 / 255f], painted.Slice(1, 0, 1).Slice(2, 0, 1), 1e-5);
        Check.Close([0.5f, 0.5f, 0.5f], painted.Slice(1, 15, 16).Slice(2, 0, 1), 1e-5);
        Assert.Throws<ArgumentException>(() => Chart.Paint(Tensor.Zeros(3, 4, 4), numbers));
    }

    /// <summary>A run that continues later shows its earlier epochs too, and a failed run says that it stopped.</summary>
    [Fact]
    public void ContinuesAndStops() {
        Fit(new HtmlReport(At("run.html")), 2, resume: true);
        Assert.Equal([3, 4], Fit(new HtmlReport(At("run.html")), 4, resume: true).Select(result => result.Epoch));
        Assert.Equal([1, 2, 3, 4], ReportPageRows(At("run.html")));
        Assert.Throws<InvalidOperationException>(() => Fit(new HtmlReport(At("bad.html")) { Pause = TimeSpan.Zero }, 5, more: new Peek(() => throw new InvalidOperationException())));
        Assert.Contains("Stopped after 1 of 5 epochs", File.ReadAllText(At("bad.html")));
        Assert.DoesNotContain("http-equiv='refresh'", File.ReadAllText(At("bad.html")));
    }

    static int[] ReportPageRows(string path) => [.. Regex.Matches(Regex.Match(File.ReadAllText(path), "id=\"run\">(.*?)</script>").Groups[1].Value, "\"Epoch\":(\\d+)").Select(match => int.Parse(match.Groups[1].Value))];

    /// <summary>The overview sorts the runs and names only the settings that differ.</summary>
    [Fact]
    public void ComparesRuns() {
        Fit(new HtmlReport(At("a.html"), "slow") { Settings = new Dictionary<string, string> { ["size"] = "8" } }, 3, rate: 0.00001f);
        Fit(new HtmlReport(At("b.html"), "fast") { Settings = new Dictionary<string, string> { ["size"] = "8" } }, 3, rate: 0.02f);
        File.WriteAllText(At("other.html"), "<html></html>");
        string page = File.ReadAllText(RunOverview.Write(folder));
        Assert.Contains("2 runs, best first", page);
        Assert.True(page.IndexOf("<a href='b.html'>", StringComparison.Ordinal) < page.IndexOf("<a href='a.html'>", StringComparison.Ordinal));
        Assert.Contains("<th>learning rate</th>", page);
        Assert.DoesNotContain("<th>size</th>", page);
        Assert.Contains("2 runs", File.ReadAllText(RunOverview.Write(folder, "accuracy", higherIsBetter: true)));       // its own page is not a run
        Assert.Throws<ArgumentException>(() => RunOverview.Write(folder, "unknown"));
    }
}
