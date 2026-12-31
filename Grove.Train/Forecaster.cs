using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train;

/// <summary>Settings of a <see cref="Forecaster"/>.</summary>
/// <remarks>Set <c>Season</c> to the length of the pattern that repeats: 7 for days with a weekly rhythm, 24 for hours, 12 for months. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Forecaster" /></example>
public sealed record ForecastOptions {
    /// <summary>Number of values to predict at once.</summary>
    public int Steps { get; init; } = 1;

    /// <summary>Values until a pattern repeats, such as 7 for daily values with a weekly pattern or 24 for hourly ones. 1 means no pattern.</summary>
    public int Season { get; init; } = 1;

    /// <summary>Number of past values that the network sees, or null for two seasons, but at least 8 and twice the steps.</summary>
    public int? InputLength { get; init; }

    /// <summary>Share of the real values that should lie between the low and the high forecast.</summary>
    public float Range { get; init; } = 0.8f;

    /// <summary>Units of the hidden layer. More find finer patterns and need more data.</summary>
    public int HiddenSize { get; init; } = 64;

    /// <summary>Passes over the training data.</summary>
    public int Epochs { get; init; } = 30;

    /// <summary>Number of past values that the network sees.</summary>
    internal int Past => InputLength ?? Math.Max(Math.Max(2 * Season, 2 * Steps), 8);
}

/// <summary>What is expected next. All parts are shaped [steps, columns].</summary>
/// <param name="Middle">Half of the real values should lie above and half below.</param>
/// <param name="Low">Lower end of the usual range.</param>
/// <param name="High">Upper end of the usual range.</param>
public sealed record Forecast(Tensor Middle, Tensor Low, Tensor High);

/// <summary>Errors on parts of the series that the model did not know when it was trained.</summary>
/// <param name="Error">Mean distance between forecast and real value.</param>
/// <param name="SeasonalError">The same for the simplest forecast, which repeats the last season. A useful model stays clearly below.</param>
/// <param name="InRange">Share of the real values between the low and the high forecast. It should be close to the wanted range.</param>
/// <param name="Forecasts">Start and forecast of each round.</param>
public sealed record BacktestResult(double Error, double SeasonalError, double InRange, IReadOnlyList<(int Start, Forecast Forecast)> Forecasts) {
    /// <inheritdoc/>
    public override string ToString() => string.Create(CultureInfo.InvariantCulture, $"mean error {Error:G4}, repeating the last season {SeasonalError:G4}, {InRange:P0} of the values in the range");
}

/// <summary>Continues series of numbers, such as sales per day. A small network learns how the next values differ from the last season.</summary>
/// <remarks>Use it for sales, visitors, temperatures and the like. Always run the backtest first: if repeating the last season is as good, do that. Holidays, prices and other things that are known in advance go into a second table. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Forecaster" /></example>
public sealed class Forecaster {
    const string Note = "forecaster";

    private readonly Module network;
    private readonly ForecastOptions options;
    private readonly float[] scales;
    private readonly ColumnScaler? knownScaler;

    private Forecaster(Module network, ForecastOptions options, float[] scales, ColumnScaler? knownScaler) {
        this.network = network;
        this.options = options;
        this.scales = scales;
        this.knownScaler = knownScaler;
    }

    /// <summary>Trains a network on a series.</summary>
    /// <param name="series">Values at equal distances in time, oldest first, [time] or [time, columns]. Columns are predicted together and can help each other.</param>
    /// <param name="options">Settings. Set at least the steps and the season.</param>
    /// <param name="known">Things that are known in advance, such as holidays (0 or 1) or prices, [time] or [time, columns], or null. The first row belongs to the first value of the series, and rows after its end are ignored. Only give what is really known before the day comes: planned prices, but not the measured weather.</param>
    /// <returns>The trained model.</returns>
    public static Forecaster Fit(Tensor series, ForecastOptions options, Tensor? known = null) {
        Check(options);
        series = Prepare(series);
        int past = options.Past, columns = series.Size(1);
        if (series.Size(0) < past + options.Steps + 1) {
            throw new ArgumentException($"The series has {series.Size(0)} values, but {past} past values and {options.Steps} steps need at least {past + options.Steps + 1}.", nameof(series));
        }
        known = known is null ? null : PrepareKnown(known, series.Size(0));
        float[] values = series.ToArray(), scales = new float[columns];
        for (int column = 0; column < columns; column++) {
            double total = 0;
            int count = series.Size(0) - options.Season;
            for (int time = options.Season; time < series.Size(0); time++) {
                total += Math.Abs(values[time * columns + column] - values[(time - options.Season) * columns + column]);
            }
            scales[column] = total > 0 ? (float) (total / count) : 1;                // the usual change from one season to the next
        }
        // The outputs also see the inputs directly, so simple relations need no hidden layer.
        Sequential network = new(new Concatenate(new Identity(), new Sequential(new Dense(options.HiddenSize, Activations.Gelu), new Dropout(0.1f))), new Dense(3 * options.Steps * columns));
        TensorDataset windows = Tables.Windows(series, past, options.Steps);
        Forecaster model = new(network, options, scales, known is null ? null : ColumnScaler.Standard(known));
        Tensor inputs = model.Inputs(windows.Inputs);
        if (known is not null) {
            TensorDataset knownWindows = Tables.Windows(known, past, options.Steps);
            inputs = model.WithKnown(inputs, Tensor.Cat(1, knownWindows.Inputs, knownWindows.Targets));
        }
        Tensor targets = (windows.Targets - model.LastSeason(windows.Inputs)) / model.Scale;
        network.Fit(new TensorDataset(inputs, targets.Reshape(targets.Size(0), -1)), new RangeLoss(options.Range), options.Epochs, optimizer: new AdamW(0.002f), quiet: true);
        return model;
    }

    /// <summary>Predicts the values that follow.</summary>
    /// <param name="history">The latest values, shaped like the training series. Only the last ones are used.</param>
    /// <param name="known">The things known in advance, if the model was trained with them. The first row belongs to the first value of the history, and the table reaches at least <c>Steps</c> rows further. Rows after that are ignored.</param>
    /// <returns>The forecast.</returns>
    public Forecast Predict(Tensor history, Tensor? known = null) {
        history = Prepare(history);
        int past = options.Past, time = history.Size(0), columns = scales.Length;
        if (history.Size(1) != columns || time < past) {
            throw new ArgumentException($"The model needs at least {past} past values of {columns} columns, but got [{string.Join(", ", history.Shape)}].", nameof(history));
        }
        Tensor window = history.Slice(0, time - past, time).Unsqueeze(0);
        Tensor inputs = Inputs(window);
        if (knownScaler is null != known is null) {
            throw new ArgumentException(known is null ? "The model was trained with things known in advance. Give them for the history and the steps to predict." : "The model was trained without things known in advance, so it cannot use them.", nameof(known));
        }
        if (known is not null) {
            known = PrepareKnown(known, time + options.Steps);
            if (known.Size(1) != knownScaler!.Offset.Size(0)) {
                throw new ArgumentException($"The model was trained with {knownScaler.Offset.Size(0)} columns known in advance, but got {known.Size(1)}.", nameof(known));
            }
            inputs = WithKnown(inputs, known.Slice(0, time - past, time + options.Steps).Unsqueeze(0));
        }
        Tensor output = network.Predict(inputs).Reshape(3, options.Steps, columns) * Scale + LastSeason(window);
        Tensor middle = output.Slice(0, 0, 1).Squeeze(0);
        return new Forecast(middle, output.Slice(0, 1, 2).Squeeze(0).Minimum(middle), output.Slice(0, 2, 3).Squeeze(0).Maximum(middle));
    }

    /// <summary>Tests how good forecasts would have been: trains on the start of the series, predicts what follows, and repeats this later in time. Nothing from the future is ever used, except what <paramref name="known"/> says about the predicted steps.</summary>
    /// <param name="series">Values shaped [time] or [time, columns].</param>
    /// <param name="options">Settings.</param>
    /// <param name="rounds">Number of trainings. The tested parts follow each other and end with the series.</param>
    /// <param name="known">Things that are known in advance, such as holidays (0 or 1) or prices, [time] or [time, columns], or null. The first row belongs to the first value of the series. With values that were only measured later, such as the weather, the errors look far too good.</param>
    /// <returns>The errors, next to those of repeating the last season.</returns>
    public static BacktestResult Backtest(Tensor series, ForecastOptions options, int rounds = 5, Tensor? known = null) {
        Check(options);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rounds);
        series = Prepare(series);
        int steps = options.Steps, first = series.Size(0) - rounds * steps;
        if (first < options.Past + steps + 1) {
            throw new ArgumentException($"The series is too short for {rounds} rounds of {steps} steps.", nameof(series));
        }
        known = known is null ? null : PrepareKnown(known, series.Size(0));
        double error = 0, seasonal = 0, inside = 0;
        List<(int, Forecast)> forecasts = [];
        for (int start = first; start < series.Size(0); start += steps) {
            Tensor before = series.Slice(0, 0, start), real = series.Slice(0, start, start + steps);
            Forecaster model = Fit(before, options, known);
            Forecast forecast = model.Predict(before, known);
            Tensor simple = model.LastSeason(before.Slice(0, start - options.Past, start).Unsqueeze(0)).Squeeze(0);
            error += (forecast.Middle - real).Abs().Mean().Item() / rounds;
            seasonal += (simple - real).Abs().Mean().Item() / rounds;
            inside += (real.Ge(forecast.Low) * forecast.High.Ge(real)).Mean().Item() / rounds;
            forecasts.Add((start, forecast));
        }
        return new BacktestResult(error, seasonal, inside, forecasts);
    }

    /// <summary>Writes the model to a file.</summary>
    /// <param name="path">File to create or replace.</param>
    public void Save(string path) {
        JsonObject note = new() {
            ["steps"] = options.Steps, ["season"] = options.Season, ["past"] = options.Past, ["range"] = options.Range, ["scales"] = Numbers(scales)
        };
        if (knownScaler is not null) {
            note["knownOffsets"] = Numbers(knownScaler.Offset.ToArray());
            note["knownScales"] = Numbers(knownScaler.Scale.ToArray());
        }
        ModelFile.Save(path, network, new Dictionary<string, string> { [Note] = note.ToJsonString() });

        static JsonArray Numbers(float[] values) => new([.. values.Select(value => JsonValue.Create(value))]);
    }

    /// <summary>Reads a file written by <see cref="Save"/>.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>The model.</returns>
    public static Forecaster Load(string path) {
        SavedModel saved = ModelFile.Open(path);
        if (!saved.Notes.TryGetValue(Note, out string? text)) {
            throw new InvalidDataException($"{path} holds no forecaster. Was it saved with Forecaster.Save?");
        }
        using JsonDocument json = JsonDocument.Parse(text);
        JsonElement root = json.RootElement;
        float[] Numbers(string name) => [.. root.GetProperty(name).EnumerateArray().Select(value => value.GetSingle())];
        ColumnScaler? knownScaler = null;                        // files without things known in advance have no such entries
        if (root.TryGetProperty("knownOffsets", out _)) {
            float[] offsets = Numbers("knownOffsets"), knownScales = Numbers("knownScales");
            knownScaler = new ColumnScaler(Tensor.FromArray(offsets, offsets.Length), Tensor.FromArray(knownScales, knownScales.Length));
        }
        return new Forecaster(saved.Model, new ForecastOptions {
            Steps = root.GetProperty("steps").GetInt32(), Season = root.GetProperty("season").GetInt32(), InputLength = root.GetProperty("past").GetInt32(), Range = root.GetProperty("range").GetSingle()
        }, Numbers("scales"), knownScaler);
    }

    private Tensor Scale => Tensor.FromArray(scales, scales.Length);

    /// <summary>Past values as differences from the mean of the last season, so the level of the series does not matter.</summary>
    private Tensor Inputs(Tensor windows) {
        Tensor level = windows.Slice(1, options.Past - options.Season, options.Past).Mean(1, keepDim: true);
        return ((windows - level) / Scale).Reshape(windows.Size(0), -1);
    }

    /// <summary>Adds what is known about the past and the steps to predict. The past part shows whether the last season was a usual one. Windows are [count, past + steps, columns].</summary>
    private Tensor WithKnown(Tensor inputs, Tensor windows) => Tensor.Cat(1, inputs, knownScaler!.Apply(windows).Reshape(windows.Size(0), -1));

    /// <summary>The last season, repeated as often as needed. Windows are [count, past, columns].</summary>
    private Tensor LastSeason(Tensor windows)
        => windows.IndexSelect(1, Tensor.FromArray([.. Enumerable.Range(0, options.Steps).Select(step => (float) (options.Past - options.Season + step % options.Season))], options.Steps));

    private static void Check(ForecastOptions options) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.Steps);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.Season);
        if (options.Range is <= 0 or >= 1) {
            throw new ArgumentOutOfRangeException(nameof(options), "The range must be between 0 and 1.");
        }
        if (options.Past < options.Season) {
            throw new ArgumentException($"The network must see at least one season ({options.Season} values), not {options.Past}.", nameof(options));
        }
    }

    private static Tensor Prepare(Tensor series) {
        if (series.ToArray().Any(value => !float.IsFinite(value))) {
            throw new ArgumentException("The series has missing or infinite values. Fill the gaps first.", nameof(series));
        }
        return series.Rank switch { 1 => series.Unsqueeze(1), 2 => series, _ => throw new ArgumentException("A series is shaped [time] or [time, columns].", nameof(series)) };
    }

    /// <summary>Checks the things known in advance and leaves out the rows that are not needed.</summary>
    private static Tensor PrepareKnown(Tensor known, int rows) {
        if (known.Rank is not (1 or 2)) {
            throw new ArgumentException("Things known in advance are shaped [time] or [time, columns].", nameof(known));
        }
        if (known.Size(0) < rows) {
            throw new ArgumentException($"The table of things known in advance has {known.Size(0)} rows, but needs at least {rows}.", nameof(known));
        }
        known = known.Slice(0, 0, rows);
        if (known.ToArray().Any(value => !float.IsFinite(value))) {
            throw new ArgumentException("The table of things known in advance has missing or infinite values. Fill the gaps first.", nameof(known));
        }
        return known.Rank is 1 ? known.Unsqueeze(1) : known;
    }

    /// <summary>The outputs hold the middle, the low end and the high end one after another.</summary>
    sealed class RangeLoss(float range) : Loss {
        public override Tensor Compute(Tensor prediction, Tensor target) {
            int size = target.Size(1);
            Tensor Part(int part, float quantile) => MetricLosses.Quantile(prediction.Slice(1, part * size, (part + 1) * size), target, quantile);
            return Part(0, 0.5f) + Part(1, (1 - range) / 2) + Part(2, (1 + range) / 2);
        }
    }
}
