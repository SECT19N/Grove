using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Grove.Core;
using Grove.Data;
using Grove.Diagnostics;
using Grove.Metrics;
using Grove.Nn;
using Grove.Train;

namespace Grove.Reports;

/// <summary>Keeps one HTML file up to date during a training run: loss, scores, gradients, confusion matrix, example predictions and settings. An open page refreshes itself until the run ends.</summary>
/// <remarks>Use it for every run that takes longer than a minute. You see early if something goes wrong, and can compare runs later. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="HtmlReport" /></example>
public sealed class HtmlReport : Callback {
    const int MostGradientRows = 40;
    const int MostRatePoints = 2000;
    const int ExampleCount = 12;
    const int MostChecked = 500;
    const int MaskExampleCount = 5;
    const int MostCheckedMasks = 100;
    const int BoxExampleCount = 9;
    const int ShapeExampleCount = 6;

    /// <summary>Objects with a lower chance are not shown in the examples.</summary>
    const float LeastScore = 0.3f;

    private readonly string path;
    private readonly string title;
    private readonly SortedDictionary<int, RunRow> rows = [];
    private readonly SortedDictionary<int, Dictionary<string, double>> gradients = [];
    private readonly Dictionary<string, (double Sum, int Count)> gradientSums = [];
    private readonly List<(double Step, double Rate)> rates = [];
    private readonly List<Chart> extra = [];
    private List<(string Title, Func<Chart?> Make)> lateCharts = [];
    private Chart? mistakes;
    private int stepsPerEpoch = 1;
    private long lastWritten;
    private bool isRunning;

    /// <summary>Creates the callback.</summary>
    /// <param name="path">File to create or replace, ending in .html.</param>
    /// <param name="title">Name of the run.</param>
    public HtmlReport(string path, string title = "Training run") {
        this.path = path;
        this.title = title;
    }

    /// <summary>Extra facts to list, such as the image size or the split.</summary>
    public IReadOnlyDictionary<string, string> Settings { get; init; } = new Dictionary<string, string>();

    /// <summary>Class names, for the confusion matrix and the examples.</summary>
    public IReadOnlyList<string>? Classes { get; init; }

    /// <summary>Prepared validation samples to show with the model's answers. They must be images with one class each, with a mask of one class per pixel, or with boxes as in <see cref="DetectionDataset"/>. After the last epoch, the worst mistakes among the first 500 classes or 100 masks are shown too.</summary>
    public IDataset<Sample>? Examples { get; init; }

    /// <summary>One input of the right shape, for the table of layers. Null leaves the table out.</summary>
    public Tensor? SampleInput { get; init; }

    /// <summary>The same for a model with named inputs.</summary>
    public IReadOnlyDictionary<string, Tensor>? SampleInputs { get; init; }

    /// <summary>Class names of single outputs, by output, for a model with named outputs. Outputs without an entry use <see cref="Classes"/>.</summary>
    public IReadOnlyDictionary<string, IReadOnlyList<string>>? OutputClasses { get; init; }

    /// <summary>Epochs on a scale where equal steps multiply. For very long runs in which much happens at the start.</summary>
    public bool LogEpochs { get; init; }

    /// <summary>Shortest time between two updates of the file while training.</summary>
    public TimeSpan Pause { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>What is known about one epoch.</summary>
    internal sealed record RunRow(int Epoch, double TrainingLoss, double? ValidationLoss, Dictionary<string, double> Metrics, Dictionary<string, double> TrainingMetrics, double LearningRate, double Seconds);

    /// <summary>What <see cref="RunOverview"/> reads from a report.</summary>
    internal sealed record RunData(string Title, DateTime Finished, bool IsRunning, Dictionary<string, string> Settings, List<RunRow> Rows);

    private sealed record State(List<RunRow> Rows, Dictionary<int, Dictionary<string, double>> Gradients, List<double[]> Rates);

    /// <summary>Adds a chart of your own, for example a loss landscape after training. The file is written again at once if training is over.</summary>
    /// <param name="trainer">The trainer that ran.</param>
    /// <param name="chart">The chart.</param>
    public void Add(Trainer trainer, Chart chart) {
        extra.Add(chart);
        if (!isRunning) {
            Write(trainer);
        }
    }

    /// <summary>Adds a chart that is drawn anew with every update.</summary>
    /// <param name="title">Name used if the chart cannot be drawn.</param>
    /// <param name="make">Draws the chart, or returns null to leave it out for now.</param>
    /// <returns>The same report, to chain calls.</returns>
    public HtmlReport With(string title, Func<Chart?> make) {
        lateCharts = [.. lateCharts, (title, make)];
        return this;
    }

    /// <inheritdoc/>
    public override void OnStart(Trainer trainer, int finishedEpochs) {
        if (finishedEpochs is 0) {
            rows.Clear();
            gradients.Clear();
            rates.Clear();
        }
        extra.Clear();
        mistakes = null;
        gradientSums.Clear();
        isRunning = true;
        stepsPerEpoch = Math.Max(1, trainer.TotalSteps / Math.Max(1, trainer.Options.Epochs));
        Write(trainer);
    }

    /// <inheritdoc/>
    public override void OnStep(Trainer trainer) {
        int every = Math.Max(1, trainer.TotalSteps / MostRatePoints);
        if (trainer.Step % every is 0) {
            rates.Add((trainer.Step, trainer.Optimizer.LearningRate));
        }
        // About ten looks per epoch, and none in most epochs of a very long run.
        if (trainer.Step % Math.Max(1, stepsPerEpoch / 10) is not 0 || !ShowsEpoch(1 + (trainer.Step - 1) / stepsPerEpoch, trainer.Options.Epochs)) {
            return;
        }
        foreach ((string name, Parameter parameter) in trainer.Model.NamedParameters().Where(entry => entry.Value.IsTrainable && LossLandscape.IsMainWeight(entry.Name, entry.Value)).Take(MostGradientRows)) {
            if (parameter.Grad is not null) {
                (double sum, int count) = gradientSums.GetValueOrDefault(name);
                gradientSums[name] = (sum + parameter.Grad.Detach().Square().Mean().Sqrt().Item(), count + 1);
            }
        }
    }

    /// <inheritdoc/>
    public override void OnEpochEnd(Trainer trainer, EpochResult result) {
        rows[result.Epoch] = new RunRow(result.Epoch, result.TrainingLoss, result.ValidationLoss, new(result.Metrics), new(result.TrainingMetrics), result.LearningRate, result.Duration.TotalSeconds);
        if (gradientSums.Count > 0) {
            gradients[result.Epoch] = gradientSums.ToDictionary(entry => entry.Key, entry => entry.Value.Sum / entry.Value.Count);
            gradientSums.Clear();
        }
        bool isLast = result.Epoch >= trainer.Options.Epochs || trainer.StopRequested;
        if (isLast && Examples is not null) {
            mistakes = Mistakes(trainer);
        }
        if (isLast || Stopwatch.GetElapsedTime(lastWritten) >= Pause) {
            Write(trainer);
        }
    }

    /// <inheritdoc/>
    public override void OnEnd(Trainer trainer) {
        isRunning = false;
        Write(trainer);
    }

    /// <inheritdoc/>
    public override string SaveState() => JsonSerializer.Serialize(new State([.. rows.Values], new(gradients), [.. rates.Select(entry => (double[]) [entry.Step, entry.Rate])]), JsonOptions);

    /// <inheritdoc/>
    public override void LoadState(string state) {
        State saved = JsonSerializer.Deserialize<State>(state, JsonOptions) ?? throw new InvalidDataException("The saved report is empty.");
        saved.Rows.ForEach(row => rows[row.Epoch] = row);
        foreach ((int epoch, Dictionary<string, double> sizes) in saved.Gradients) {
            gradients[epoch] = sizes;
        }
        rates.AddRange(saved.Rates.Select(entry => (entry[0], entry[1])));
    }

    /// <summary>Losses may be infinite, which plain JSON does not allow.</summary>
    internal static JsonSerializerOptions JsonOptions { get; } = new() { TypeInfoResolver = JsonSettings.Resolver, NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals };

    /// <summary>The gradient chart has room for about 40 epochs.</summary>
    static bool ShowsEpoch(int epoch, int epochs) => epochs <= 40 || epoch % ((epochs + 39) / 40) is 0 || epoch is 1;

    private void Write(Trainer trainer) {
        lastWritten = Stopwatch.GetTimestamp();
        int epochs = trainer.Options.Epochs, finished = rows.Count > 0 ? rows.Keys.Last() : 0;
        string status = isRunning ? $"Running: epoch {Math.Min(finished + 1, epochs)} of {epochs}"
            : finished >= epochs ? $"Finished after {finished} epochs" : $"Stopped after {finished} of {epochs} epochs";
        Dictionary<string, string> settings = AllSettings(trainer);
        List<Chart> charts = [.. RunCharts(trainer)];
        foreach ((_, Func<Chart?> make) in lateCharts) {
            if (make() is Chart chart) {
                charts.Add(chart);
            }
        }
        charts.AddRange(extra);
        StringBuilder page = new();
        page.Append($"<p class='status'>{Chart.Escape(status)}</p><div class='tiles'>");
        foreach ((string label, string value) in Tiles(trainer)) {
            page.Append($"<div class='tile'><span>{Chart.Escape(label)}</span><b>{Chart.Escape(value)}</b></div>");
        }
        page.Append("</div><div class='charts'>");
        foreach (Chart chart in charts) {
            page.Append(ReportPage.Figure(chart));
        }
        page.Append("</div>");
        page.Append(ReportPage.Section("Settings", [["setting", "value"], .. settings.Select(entry => (string[]) [entry.Key, entry.Value])]));
        ModelSummary? summary = finished is 0 ? null : SampleInputs is not null && trainer.Model is MultiModule named ? named.Summary(SampleInputs) : SampleInput is not null ? trainer.Model.Summary(SampleInput) : null;
        if (summary is not null) {
            page.Append(ReportPage.Section("Layers", [["layer", "type", "output", "weights", "ms"], .. summary.Layers.Select(layer => (string[]) [
                new string('\u2003', layer.Depth) + (layer.Name.Length is 0 ? "model" : layer.Name), layer.Type, layer.OutputShape.Length > 0 ? $"[{string.Join(", ", layer.OutputShape)}]" : "",
                layer.Parameters.ToString("N0", CultureInfo.InvariantCulture), layer.OutputShape.Length > 0 ? layer.Time.TotalMilliseconds.ToString("F2", CultureInfo.InvariantCulture) : ""])]));
        }
        string data = JsonSerializer.Serialize(new RunData(title, DateTime.Now, isRunning, settings, Shown()), JsonOptions);
        ReportPage.Write(path, title, page.ToString(), refresh: isRunning, data);
    }

    /// <summary>All epochs, or about 500 of them for very long runs.</summary>
    private List<RunRow> Shown() {
        int every = Math.Max(1, rows.Count / 500);
        return [.. rows.Values.Where((_, index) => every is 1 || LogEpochs && index < 500 || index % every is 0 || index == rows.Count - 1)];
    }

    private IEnumerable<(string Label, string Value)> Tiles(Trainer trainer) {
        if (rows.Count > 0) {
            RunRow best = rows.Values.MinBy(row => row.ValidationLoss ?? row.TrainingLoss)!, last = rows.Values.Last();
            yield return (best.ValidationLoss is null ? "Lowest training loss" : "Lowest validation loss", $"{Chart.Number(best.ValidationLoss ?? best.TrainingLoss)} (epoch {best.Epoch})");
            foreach ((string name, double value) in last.Metrics) {
                yield return ($"Last {name}", Chart.Number(value));
            }
            TimeSpan time = TimeSpan.FromSeconds(rows.Values.Sum(row => row.Seconds));
            yield return ("Time", time.TotalMinutes < 1 ? $"{time.TotalSeconds.ToString("F0", CultureInfo.InvariantCulture)} s" : $"{(int) time.TotalMinutes} min {time.Seconds} s");
        }
        yield return ("Weights", Chart.Number(trainer.Model.Parameters().Sum(parameter => parameter.Shape.Aggregate(1L, (product, size) => product * size))));
    }

    private Dictionary<string, string> AllSettings(Trainer trainer) {
        TrainingOptions options = trainer.Options;
        Dictionary<string, string> settings = new() {
            ["model"] = trainer.Model.GetType().Name, ["optimizer"] = trainer.Optimizer.GetType().Name, ["loss"] = trainer.LossName, ["epochs"] = $"{options.Epochs}", ["updates per epoch"] = $"{stepsPerEpoch}",
            ["learning rate"] = options.Schedule is null ? Chart.Number(rates.Count > 0 ? rates[0].Rate : trainer.Optimizer.LearningRate) : "follows a schedule",
            ["clip norm"] = options.ClipNorm?.ToString(CultureInfo.InvariantCulture) ?? "off", ["accumulation steps"] = $"{options.AccumulationSteps}", ["seed"] = $"{options.Seed}"
        };
        foreach ((string name, string value) in Settings) {
            settings[name] = value;
        }
        return settings;
    }

    private IEnumerable<Chart> RunCharts(Trainer trainer) {
        RunRow[] shown = [.. rows.Values];
        double[] epochs = [.. shown.Select(row => (double) row.Epoch)];
        if (shown.Length > 0) {
            bool logLoss = shown.Max(row => row.TrainingLoss) > 100 * Math.Max(1e-12, shown.Min(row => row.TrainingLoss));
            Series training = new("training", epochs, [.. shown.Select(row => row.TrainingLoss)]);
            yield return Chart.Lines("Loss", "epoch", shown[0].ValidationLoss is null ? [training] : [training, new Series("validation", epochs, [.. shown.Select(row => row.ValidationLoss ?? double.NaN)])], LogEpochs, logLoss);
            foreach (string name in shown[0].Metrics.Keys) {
                Series own = new("training", epochs, [.. shown.Select(row => row.TrainingMetrics.GetValueOrDefault(name, double.NaN))]);
                yield return Chart.Lines(name, "epoch", shown[0].ValidationLoss is null ? [own] : [own, new Series("validation", epochs, [.. shown.Select(row => row.Metrics.GetValueOrDefault(name, double.NaN))])], LogEpochs);
            }
        }
        if (rates.Count > 1) {
            yield return Chart.Lines("Learning rate", "update", [new Series("rate", [.. rates.Select(entry => entry.Step)], [.. rates.Select(entry => entry.Rate)])], LogEpochs);
        }
        if (shown.Length > 0 && trainer.Options.Metrics.OfType<ConfusionMetric>().FirstOrDefault() is ConfusionMetric confusion && confusion.Counts.GetLength(0) <= 60) {
            yield return Confusion(confusion.Counts, null);
        }
        foreach (OutputMetric metric in shown.Length > 0 ? trainer.Options.Metrics.OfType<OutputMetric>().Where(metric => metric.Inner is ConfusionMetric).DistinctBy(metric => metric.Output) : []) {
            int[,] counts = ((ConfusionMetric) metric.Inner).Counts;
            if (counts.GetLength(0) <= 60) {
                yield return Confusion(counts, metric.Output);
            }
        }
        if (gradients.Count > 0) {
            string[] names = [.. gradients.Values.SelectMany(sizes => sizes.Keys).Distinct()];
            int[] columns = [.. gradients.Keys];
            double[,] sizes = new double[names.Length, columns.Length];
            for (int row = 0; row < names.Length; row++) {
                for (int column = 0; column < columns.Length; column++) {
                    sizes[row, column] = gradients[columns[column]].GetValueOrDefault(names[row], double.NaN);
                }
            }
            yield return Chart.HeatMap("Gradient size per layer: near 0, a layer hardly learns", names, [.. columns.Select(epoch => $"{epoch}")], sizes, "", "epoch", logColor: true);
        }
        if (shown.Length > 0 && Examples is { Count: > 0 }) {
            int[] chosen = [.. Enumerable.Range(0, Math.Min(ExampleCount, Examples.Count)).Select(i => (int) ((long) i * Examples.Count / Math.Min(ExampleCount, Examples.Count)))];
            yield return HasShapes ? ShapeAnswers(trainer, chosen.Take(ShapeExampleCount)) : HasBoxes ? BoxAnswers(trainer, chosen.Take(BoxExampleCount)) : HasMasks ? MaskAnswers("Examples: photo, true mask, and mask of the model", AskMasks(trainer, chosen.Take(MaskExampleCount))) : Answers("Examples", trainer, Ask(trainer, chosen));
        }
        if (mistakes is not null) {
            yield return mistakes;
        }
    }

    private string ClassName(int index, string? output = null) {
        IReadOnlyList<string>? names = output is not null && OutputClasses is not null && OutputClasses.TryGetValue(output, out IReadOnlyList<string>? own) ? own : Classes;
        return names is not null && index < names.Count ? names[index] : $"{index}";
    }

    private Chart Confusion(int[,] counts, string? output) {
        int size = counts.GetLength(0);
        string[] names = [.. Enumerable.Range(0, size).Select(index => ClassName(index, output))];
        double[,] values = new double[size, size], shares = new double[size, size];
        for (int truth = 0; truth < size; truth++) {
            double total = Enumerable.Range(0, size).Sum(guess => counts[truth, guess]);
            for (int guess = 0; guess < size; guess++) {
                values[truth, guess] = counts[truth, guess];
                shares[truth, guess] = total > 0 ? counts[truth, guess] / total : 0;
            }
        }
        return Chart.HeatMap($"Confusion matrix{(output is null ? "" : $" of {output}")}: color shows the share of each true class", names, names, values, "true class", "answer of the model", shares);
    }

    private readonly record struct Answer(Tensor Image, int Truth, int Guess, double Chance, string? Output);

    private List<Answer> Ask(Trainer trainer, IReadOnlyList<int> chosen) {
        List<Answer> answers = [];
        foreach (int[] group in chosen.Chunk(50)) {
            Sample[] samples = [.. group.Select(index => Examples![index])];
            if (samples[0].Input.Rank is not 3 || samples[0].Input.Size(0) is not (1 or 3) || samples[0] is not MultiSample && samples[0].Target.Rank is not 0) {
                throw new InvalidOperationException("Examples must be images shaped [1 or 3, height, width] with one class number each.");
            }
            (Tensor scores, Tensor truths, string? output) = Scores(trainer, Collate.Stack(samples));
            Tensor chances = Activations.Softmax(scores, 1);
            float[] values = chances.ToArray(), real = truths.ToArray();
            int classes = chances.Size(1);
            for (int i = 0; i < samples.Length; i++) {
                ReadOnlySpan<float> own = values.AsSpan(i * classes, classes);
                int guess = 0;
                for (int option = 1; option < classes; option++) {
                    guess = own[option] > own[guess] ? option : guess;
                }
                answers.Add(new Answer(samples[i].Input, (int) real[i], guess, own[guess], output));
            }
        }
        return answers;
    }

    /// <summary>Runs the model. Of several outputs, the first one with one class number per sample is shown.</summary>
    private static (Tensor Scores, Tensor Truths, string? Output) Scores(Trainer trainer, Sample batch) {
        if (batch is not MultiSample named) {
            return (trainer.Predict(batch.Input), batch.Target, null);
        }
        IReadOnlyDictionary<string, Tensor> outputs = trainer.Predict(named.Inputs);
        foreach ((string name, Tensor truths) in named.Targets) {
            if (truths.Rank is 1 && outputs.TryGetValue(name, out Tensor? scores) && scores.Rank is 2) {
                return (scores, truths, name);
            }
        }
        throw new InvalidOperationException("The examples need a target with one class number each.");
    }

    private Chart Answers(string heading, Trainer trainer, List<Answer> answers) => Chart.Images(heading, [.. answers.Select(answer => answer.Image)],
        [.. answers.Select(answer => answer.Guess == answer.Truth ? $"{ClassName(answer.Guess, answer.Output)} {answer.Chance.ToString("P0", CultureInfo.InvariantCulture)}" : $"{ClassName(answer.Guess, answer.Output)}\nnot {ClassName(answer.Truth, answer.Output)}")],
        [.. answers.Select(answer => answer.Guess == answer.Truth)]);

    /// <summary>Boxes come as rows of five numbers. A mask is as large as its image.</summary>
    private bool HasBoxes => Examples![0] is { Target.Rank: 2 } sample and not MultiSample && sample.Target.Size(1) is DetectionDataset.ObjectSize && !sample.Input.Shape.AsSpan(1).SequenceEqual(sample.Target.Shape);

    private bool HasMasks => !HasBoxes && Examples![0] is { Target.Rank: 2 } and not MultiSample;

    private Chart BoxAnswers(Trainer trainer, IEnumerable<int> chosen) {
        List<Tensor> images = [];
        List<IReadOnlyList<(float[] Box, string Name, int Class)>> frames = [];
        foreach (Sample sample in chosen.Select(index => Examples![index])) {
            images.Add(sample.Input);
            frames.Add([.. DetectionOutput.Truths(sample.Target.Unsqueeze(0)).Select(truth => (truth.Box, $"really {ClassName(truth.Class)}", -1)),
                        .. DetectionOutput.Read(trainer.Predict(sample.Input.Unsqueeze(0)), LeastScore).Select(found => (found.Box, Label(found), found.Class))]);
        }
        return Chart.Frames("Examples: boxes of the model in color, real ones dashed", images, frames);
    }

    /// <summary>With a single class, its name would only take up space.</summary>
    private string Label(Detection found) => (Classes is { Count: 1 } ? "" : $"{ClassName(found.Class)} ") + found.Score.ToString("P0", CultureInfo.InvariantCulture);

    private readonly record struct MaskAnswer(Tensor Image, float[] Truth, float[] Guess, double Overlap);

    private IEnumerable<MaskAnswer> AskMasks(Trainer trainer, IEnumerable<int> chosen) {
        foreach (int index in chosen) {
            Sample sample = Examples![index];
            if (sample.Input.Rank is not 3 || sample.Input.Size(0) is not (1 or 3)) {
                throw new InvalidOperationException("Examples with masks must be images shaped [1 or 3, height, width].");
            }
            Tensor scores = trainer.Predict(sample.Input.Unsqueeze(0));
            if (scores.Size(1) is 1) {
                scores = Tensor.Cat(1, Tensor.Zeros(scores.Shape), scores);                 // one score per pixel: above 0 means yes
            }
            ConfusionMetric overlap = ConfusionMetric.MeanIou(scores.Size(1));
            overlap.Update(scores, sample.Target.Unsqueeze(0));
            yield return new MaskAnswer(sample.Input, sample.Target.ToArray(), scores.Argmax(1).ToArray(), overlap.Compute());
        }
    }

    private static Chart MaskAnswers(string heading, IEnumerable<MaskAnswer> answers) {
        List<Tensor> images = [];
        List<string> captions = [];
        foreach (MaskAnswer answer in answers) {
            images.AddRange([answer.Image, Paint(answer.Image, answer.Truth), Paint(answer.Image, answer.Guess)]);
            captions.AddRange(["photo", "truth", $"model, overlap {answer.Overlap.ToString("P0", CultureInfo.InvariantCulture)}"]);
        }
        return Chart.Images(heading, images, captions, perRow: 3);
    }

    /// <summary>Classes above the eighth share the last color.</summary>
    static Tensor Paint(Tensor image, float[] classes) => Chart.Paint(image, Tensor.FromArray(Array.ConvertAll(classes, index => Math.Min(index, Chart.AreaColorCount)), image.Size(1), image.Size(2)));

    /// <summary>Samples with names, whose targets are boxes and the number of the object in each pixel.</summary>
    private bool HasShapes => Examples![0] is MultiSample named && named.Targets.ContainsKey(DetectionOutput.Objects) && named.Targets.ContainsKey(DetectionOutput.Masks);

    /// <summary>Two pictures for each photo: the real objects, and those of the model. Each object has a color of its own.</summary>
    private Chart ShapeAnswers(Trainer trainer, IEnumerable<int> chosen) {
        List<Tensor> images = [];
        List<IReadOnlyList<(float[] Box, string Name, int Class)>> frames = [];
        foreach (MultiSample sample in chosen.Select(index => (MultiSample) Examples![index])) {
            Tensor masks = sample.Targets[DetectionOutput.Masks];
            IReadOnlyDictionary<string, Tensor> outputs = trainer.Predict(sample.Inputs.ToDictionary(entry => entry.Key, entry => entry.Value.Unsqueeze(0)));
            List<Detection> found = DetectionOutput.ReadMasks(outputs[DetectionOutput.Objects], outputs[DetectionOutput.Mixes], outputs[DetectionOutput.Shapes], masks.Size(0), masks.Size(1), LeastScore);
            float[] numbers = new float[masks.Size(0) * masks.Size(1)];
            foreach ((int index, Detection detection) in found.Index().Reverse()) {                     // the surest one is painted last
                float[] own = detection.Mask!.ToArray();
                for (int i = 0; i < own.Length; i++) {
                    numbers[i] = own[i] > 0 ? index + 1 : numbers[i];
                }
            }
            images.AddRange([Chart.Paint(sample.Input, masks), Chart.Paint(sample.Input, Tensor.FromArray(numbers, masks.Shape))]);
            frames.Add([.. DetectionOutput.Truths(sample.Targets[DetectionOutput.Objects].Unsqueeze(0)).Select(truth => (truth.Box, $"really {ClassName(truth.Class)}", -1))]);
            frames.Add([.. found.Select((detection, index) => (detection.Box, Label(detection), index))]);
        }
        return Chart.Frames("Examples: real objects, and those of the model with their chance", images, frames, perRow: 4);
    }

    private Chart? Mistakes(Trainer trainer) {
        if (HasBoxes || HasShapes) {
            return null;
        }
        if (HasMasks) {
            return MaskAnswers("Hardest images: photo, true mask, and mask of the model", AskMasks(trainer, Enumerable.Range(0, Math.Min(MostCheckedMasks, Examples!.Count))).OrderBy(answer => answer.Overlap).Take(MaskExampleCount));
        }
        List<Answer> wrong = [.. Ask(trainer, [.. Enumerable.Range(0, Math.Min(MostChecked, Examples!.Count))]).Where(answer => answer.Guess != answer.Truth).OrderByDescending(answer => answer.Chance).Take(ExampleCount)];
        return wrong.Count > 0 ? Answers("Most confident mistakes", trainer, wrong) : null;
    }
}
