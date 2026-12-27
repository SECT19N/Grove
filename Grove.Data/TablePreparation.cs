using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using Grove.Core;

namespace Grove.Data;

/// <summary>What a table column holds.</summary>
public enum ColumnKind {
    /// <summary>Numbers with a point as decimal sign.</summary>
    Number,

    /// <summary>Dates, with or without a time.</summary>
    Date,

    /// <summary>A limited number of different texts.</summary>
    Category,

    /// <summary>Not used.</summary>
    Ignored
}

/// <summary>Choices for <see cref="TablePreparation"/>. The defaults suit most files.</summary>
public sealed record TableOptions {
    /// <summary>Texts that stand for a missing value. Upper and lower case do not matter.</summary>
    public IReadOnlyList<string> MissingTexts { get; init; } = ["", "NA", "N/A", "NaN", "null", "?", "-"];

    /// <summary>Kinds of columns, for those where the automatic choice is wrong.</summary>
    public IReadOnlyDictionary<string, ColumnKind> Kinds { get; init; } = new Dictionary<string, ColumnKind>();

    /// <summary>Date formats to try, such as "dd/MM/yyyy". Day and month cannot always be told apart, so such a format has to be named here.</summary>
    public IReadOnlyList<string> DateFormats { get; init; } = [];

    /// <summary>A text column with more different values than this is left out.</summary>
    public int MostCategories { get; init; } = 50;

    /// <summary>Categories that appear less often than this in the training data are joined to "other".</summary>
    public int RareBelow { get; init; } = 2;

    /// <summary>True to predict a number, false to predict a class, and null to decide by the values of the target.</summary>
    public bool? IsRegression { get; init; }
}

/// <summary>What was learned about one column.</summary>
/// <param name="Name">Column name.</param>
/// <param name="Kind">How it is used.</param>
/// <param name="Reason">Why it is left out, or empty.</param>
/// <param name="Format">Format of its dates, or null.</param>
/// <param name="Start">First date in the training data, or null.</param>
/// <param name="HasTime">The dates have a time of day.</param>
/// <param name="HadMissing">Values were missing in the training data, so a separate input tells where.</param>
/// <param name="Categories">Texts that get an input of their own.</param>
/// <param name="HasOther">One more input stands for all rare texts.</param>
public sealed record ColumnPlan(string Name, ColumnKind Kind, string Reason = "", string? Format = null, DateTime? Start = null, bool HasTime = false, bool HadMissing = false,
                                IReadOnlyList<string>? Categories = null, bool HasOther = false);

/// <summary>Turns raw tables into numbers for a model. It finds out what each column holds, fills gaps, and takes dates apart. Fit it on training rows only, then use it for all rows.</summary>
/// <remarks>
/// <para>Networks need numbers without gaps, and real tables are not like that. Fit it on the training rows only, and use the same preparation for every later row. <c>TableModel</c> keeps the two together.</para>
/// <para>Numbers and dates are filled with the median and brought to the same size. Each category gets an input of its own, and a category that was never seen gives zeros. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="TablePreparation" /></example>
public sealed class TablePreparation {
    const string Missing = "(missing)", Other = "(other)";
    static readonly string[] UsualDates = ["yyyy-MM-dd", "yyyy/MM/dd", "dd.MM.yyyy", "yyyy-MM-dd HH:mm", "yyyy-MM-dd HH:mm:ss", "yyyy-MM-ddTHH:mm:ss", "yyyy-MM-ddTHH:mm:ssZ", "yyyy-MM-ddTHH:mm:ss.FFFFFFFK", "dd.MM.yyyy HH:mm"];
    static readonly JsonSerializerOptions Json = new() { TypeInfoResolver = JsonSettings.Resolver, Converters = { new JsonStringEnumConverter() } };
    private readonly State state;
    private readonly HashSet<string> missingTexts;
    private readonly CategoryEncoder? classes;

    private TablePreparation(State state) {
        this.state = state;
        missingTexts = new HashSet<string>(state.MissingTexts, StringComparer.OrdinalIgnoreCase);
        classes = state.Classes is null ? null : new CategoryEncoder(state.Classes);
        FeatureNames = [.. state.Columns.SelectMany(NamesOf)];
        if (state.Medians.Length != FeatureNames.Length || state.Offsets.Length != FeatureNames.Length || state.Scales.Length != FeatureNames.Length) {
            throw new InvalidDataException("The description of the table is damaged.");
        }
    }

    /// <summary>Everything that has to be saved.</summary>
    private sealed record State(string[] MissingTexts, ColumnPlan[] Columns, float[] Medians, float[] Offsets, float[] Scales, string? Target, string[]? Classes, float TargetOffset, float TargetScale);

    /// <summary>What was decided about each column, without the target.</summary>
    public IReadOnlyList<ColumnPlan> Columns => state.Columns;

    /// <summary>Name of each model input, such as "color = red" or "bought: weekday (sine)".</summary>
    public string[] FeatureNames { get; }

    /// <summary>Column to predict, or null.</summary>
    public string? Target => state.Target;

    /// <summary>The classes in the order of the model outputs, or null when a number is predicted.</summary>
    public IReadOnlyList<string>? Classes => state.Classes;

    /// <summary>Number of outputs the model needs.</summary>
    public int OutputCount => state.Classes?.Length ?? 1;

    /// <summary>Studies the training rows.</summary>
    /// <param name="training">Training rows. Test rows must not be among them.</param>
    /// <param name="target">Column to predict, or null to prepare inputs only.</param>
    /// <param name="options">Choices, or null for the usual ones.</param>
    /// <returns>The preparation.</returns>
    public static TablePreparation Fit(CsvTable training, string? target, TableOptions? options = null) {
        options ??= new TableOptions();
        if (training.RowCount is 0) {
            throw new ArgumentException("The table has no rows.", nameof(training));
        }
        foreach (string named in options.Kinds.Keys.Concat(target is null ? [] : [target])) {
            training.Column(named);                                  // explains which columns there are
        }
        HashSet<string> missing = new(options.MissingTexts, StringComparer.OrdinalIgnoreCase);
        ColumnPlan[] columns = [.. training.Columns.Where(column => column != target).Select(column => Plan(column, Clean(training.Column(column), missing), options))];
        (string[]? classes, float offset, float scale) = target is null ? (null, 0, 1) : PlanTarget(target, Clean(training.Column(target), missing), options);

        // A first version without scaling gives the plain numbers, from which medians and sizes are learned.
        int count = columns.Sum(column => NamesOf(column).Count());
        State state = new([.. options.MissingTexts], columns, new float[count], new float[count], [.. Enumerable.Repeat(1f, count)], target, classes, offset, scale);
        if (count is 0) {
            throw new ArgumentException($"No column can be used. {string.Join(" ", columns.Select(column => $"{column.Name}: {column.Reason}."))}", nameof(training));
        }
        Tensor plain = new TablePreparation(state).Plain(training);
        Tensor medians = Tables.MedianWithoutMissing(plain);
        ColumnScaler scaler = ColumnScaler.Standard(Tables.FillMissing(plain, medians));
        bool[] isScaled = [.. columns.SelectMany(column => NamesOf(column).Select((_, index) => index < MeasuresOf(column)))];
        return new TablePreparation(state with {
            Medians = medians.ToArray(),
            Offsets = [.. scaler.Offset.ToArray().Select((value, i) => isScaled[i] ? value : 0)],
            Scales = [.. scaler.Scale.ToArray().Select((value, i) => isScaled[i] ? value : 1)]
        });
    }

    /// <summary>Turns rows into model inputs.</summary>
    /// <param name="table">Any rows with the same columns. The order of the columns does not matter, and the target may be missing.</param>
    /// <returns>Tensor shaped [rows, features], without gaps.</returns>
    public Tensor Inputs(CsvTable table) {
        int count = FeatureNames.Length;
        Tensor filled = Tables.FillMissing(Plain(table), Tensor.FromArray([.. state.Medians], count));
        return new ColumnScaler(Tensor.FromArray([.. state.Offsets], count), Tensor.FromArray([.. state.Scales], count)).Apply(filled);
    }

    /// <summary>Turns rows into samples with inputs and targets. Rows without a target are left out.</summary>
    /// <param name="table">Rows with the target column.</param>
    /// <returns>Samples with class ids, or with numbers that are scaled like the inputs. <see cref="Numbers"/> goes back.</returns>
    public TensorDataset Samples(CsvTable table) {
        string target = Target ?? throw new InvalidOperationException("The preparation was made without a target column.");
        string?[] answers = Clean(table.Column(target), missingTexts);
        int[] known = [.. Enumerable.Range(0, answers.Length).Where(row => answers[row] is not null)];
        CsvTable complete = known.Length == table.RowCount ? table : table.Rows(known);
        string[] texts = [.. known.Select(row => answers[row]!)];
        Tensor targets = classes is not null ? classes.ToIds(texts) : Tensor.FromArray([.. texts.Select(text => (ToNumber(text, target) - state.TargetOffset) / state.TargetScale)], known.Length, 1);
        return new TensorDataset(Inputs(complete), targets);
    }

    /// <summary>Turns model outputs back into numbers in the units of the table.</summary>
    /// <param name="outputs">Outputs of a model that predicts numbers, [rows, 1].</param>
    /// <returns>One number per row.</returns>
    public float[] Numbers(Tensor outputs) => classes is null ? [.. outputs.ToArray().Select(value => value * state.TargetScale + state.TargetOffset)]
        : throw new InvalidOperationException("The target is a class, not a number.");

    /// <summary>Turns model outputs into the text that would stand in the target column.</summary>
    /// <param name="outputs">Scores per class, [rows, classes], or numbers, [rows, 1].</param>
    /// <returns>One text per row.</returns>
    public string[] Answers(Tensor outputs) => classes is null ? [.. Numbers(outputs).Select(value => value.ToString(CultureInfo.InvariantCulture))]
        : [.. outputs.Argmax(1).ToArray().Select(id => classes.Categories[(int) id])];

    /// <summary>Writes everything that was learned as text. It fits into the notes of a model file.</summary>
    /// <returns>The JSON text.</returns>
    public string ToJson() => JsonSerializer.Serialize(state, Json);

    /// <summary>Reads what <see cref="ToJson"/> wrote.</summary>
    /// <param name="json">The JSON text.</param>
    /// <returns>The same preparation.</returns>
    public static TablePreparation FromJson(string json) {
        try {
            return new TablePreparation(JsonSerializer.Deserialize<State>(json, new JsonSerializerOptions(Json) { RespectNullableAnnotations = true, RespectRequiredConstructorParameters = true }) ?? throw new JsonException("It is empty."));
        } catch (JsonException error) {
            throw new InvalidDataException($"The description of the table is damaged: {error.Message}", error);
        }
    }

    /// <summary>One line per column, for checking the choices.</summary>
    /// <returns>The text.</returns>
    public override string ToString() => string.Join("\n", state.Columns.Select(column => $"{column.Name}: " + column.Kind switch {
        ColumnKind.Number => "number",
        ColumnKind.Date => $"date ({column.Format})",
        ColumnKind.Category => $"category with {column.Categories!.Count} values{(column.HasOther ? " and others" : "")}",
        _ => $"left out, {column.Reason}"
    } + (column.HadMissing ? ", with gaps" : "")).Append(Target is null ? "" : $"{Target}: to predict, {(classes is null ? "a number" : $"one of {classes.Categories.Length} classes")}").Where(line => line.Length > 0));

    static string?[] Clean(string[] values, HashSet<string> missing) => Array.ConvertAll(values, value => value.Trim() is string text && !missing.Contains(text) ? text : null);

    static ColumnPlan Plan(string name, string?[] values, TableOptions options) {
        string[] known = [.. values.OfType<string>()];
        bool gaps = known.Length < values.Length;
        ColumnKind? wanted = options.Kinds.TryGetValue(name, out ColumnKind chosen) ? chosen : null;
        if (wanted is ColumnKind.Ignored) {
            return Leave("as wished");
        }
        if (known.Length is 0) {
            return Leave("it is empty");
        }
        int distinct = known.Distinct(StringComparer.Ordinal).Count();
        if (wanted is null && distinct is 1 && !gaps) {
            return Leave("it always has the same value");
        }
        int numbers = known.Count(IsNumber);
        if (wanted is ColumnKind.Number || (wanted is null && numbers == known.Length)) {
            return numbers == known.Length ? new ColumnPlan(name, ColumnKind.Number, HadMissing: gaps)
                : throw new ArgumentException($"Column {name} holds '{known.First(text => !IsNumber(text))}', which is not a number. Add it to MissingTexts if it stands for a missing value.");
        }
        if (wanted is null or ColumnKind.Date) {
            string? format = options.DateFormats.Concat(UsualDates).FirstOrDefault(format => Array.TrueForAll(known, text => ToDate(text, format) is not null));
            if (format is not null) {
                DateTime[] dates = Array.ConvertAll(known, text => ToDate(text, format)!.Value);
                return new ColumnPlan(name, ColumnKind.Date, Format: format, Start: dates.Min().Date, HasTime: Array.Exists(dates, date => date.TimeOfDay != TimeSpan.Zero), HadMissing: gaps);
            }
            if (wanted is ColumnKind.Date) {
                throw new ArgumentException($"The dates in column {name}, such as '{known[0]}', do not all have the same known format. Name it in DateFormats.");
            }
        }
        if (wanted is null) {
            if (Array.TrueForAll(known, text => ToDate(text, "d/M/yyyy") is not null || ToDate(text, "M/d/yyyy") is not null)) {
                return Leave("these are dates, but it is not clear what is the day and what the month. Name the format in DateFormats");
            }
            if (numbers > 0.9 * known.Length) {
                return Leave($"most values are numbers, but not '{known.First(text => !IsNumber(text))}'. Add it to MissingTexts if it stands for a missing value");
            }
            if (distinct > options.MostCategories || (distinct > 10 && distinct > known.Length / 2)) {
                return Leave($"it has {distinct} different texts");
            }
        }
        (string Text, int Count)[] counts = [.. known.CountBy(text => text, StringComparer.Ordinal).Select(entry => (entry.Key, entry.Value))];
        string[] frequent = [.. counts.Where(entry => entry.Count >= options.RareBelow).Select(entry => entry.Text).Order(StringComparer.Ordinal)];
        return new ColumnPlan(name, ColumnKind.Category, HadMissing: gaps, Categories: frequent, HasOther: frequent.Length < counts.Length);

        ColumnPlan Leave(string reason) => new(name, ColumnKind.Ignored, reason);
    }

    static (string[]? Classes, float Offset, float Scale) PlanTarget(string name, string?[] values, TableOptions options) {
        string[] known = [.. values.OfType<string>()];
        string[] distinct = [.. known.Distinct(StringComparer.Ordinal)];
        if (distinct.Length < 2) {
            throw new ArgumentException($"The target {name} has {distinct.Length} different values. There is nothing to learn.");
        }
        const int MostNumberedClasses = 20;
        bool areNumbers = Array.TrueForAll(known, IsNumber);
        // Numbered classes are few whole numbers close to each other, such as 0 to 9. Prices such as 10, 20 and 50 are not.
        bool IsNumbering(float[] own) => own.Length <= MostNumberedClasses && Array.TrueForAll(own, value => value % 1 is 0) && own.Max() - own.Min() < 2 * own.Length;
        bool isRegression = options.IsRegression ?? (areNumbers && !IsNumbering(Array.ConvertAll(distinct, text => ToNumber(text, name))));
        if (!isRegression) {
            return ([.. distinct.Order(StringComparer.Ordinal)], 0, 1);
        }
        double[] numbers = [.. known.Select(text => (double) ToNumber(text, name))];
        double mean = numbers.Average(), deviation = Math.Sqrt(numbers.Average(value => (value - mean) * (value - mean)));
        return (null, (float) mean, deviation > 0 ? (float) deviation : 1);
    }

    /// <summary>Number of inputs that hold measured values. The rest only say yes or no and are not scaled.</summary>
    static int MeasuresOf(ColumnPlan column) => column.Kind switch { ColumnKind.Number => 1, ColumnKind.Date => column.HasTime ? 9 : 7, _ => 0 };

    static IEnumerable<string> NamesOf(ColumnPlan column) {
        IEnumerable<string> names = column.Kind switch {
            ColumnKind.Number => [column.Name],
            ColumnKind.Date => ((string[]) ["days", "year", "month (sine)", "month (cosine)", "day", "weekday (sine)", "weekday (cosine)", .. column.HasTime ? (string[]) ["hour (sine)", "hour (cosine)"] : []]).Select(part => $"{column.Name}: {part}"),
            ColumnKind.Category => [.. column.Categories!.Select(text => $"{column.Name} = {text}"), .. column.HasOther ? (string[]) [$"{column.Name} = {Other}"] : []],
            _ => []
        };
        return column.HadMissing && column.Kind is not ColumnKind.Ignored ? names.Append($"{column.Name} = {Missing}") : names;
    }

    /// <summary>The numbers before filling and scaling, with NaN in the gaps.</summary>
    private Tensor Plain(CsvTable table) {
        int width = FeatureNames.Length, rows = table.RowCount, first = 0;
        float[] result = new float[rows * width];
        foreach (ColumnPlan column in state.Columns.Where(column => column.Kind is not ColumnKind.Ignored)) {
            string?[] values = Clean(table.Column(column.Name), missingTexts);
            int count = NamesOf(column).Count(), measures = MeasuresOf(column);
            Dictionary<string, int> places = (column.Categories ?? []).Index().ToDictionary(entry => entry.Item, entry => entry.Index, StringComparer.Ordinal);
            for (int row = 0; row < rows; row++) {
                Span<float> own = result.AsSpan(row * width + first, count);
                if (values[row] is not string text) {
                    own[..measures].Fill(float.NaN);
                    if (column.HadMissing) {
                        own[^1] = 1;
                    }
                } else if (column.Kind is ColumnKind.Number) {
                    own[0] = ToNumber(text, column.Name);
                } else if (column.Kind is ColumnKind.Date) {
                    WriteDate(ToDate(text, column.Format!) ?? throw new InvalidDataException($"'{text}' in column {column.Name} is not a date like {column.Format}."), column, own);
                } else if (places.TryGetValue(text, out int place)) {
                    own[place] = 1;
                } else if (column.HasOther) {
                    own[places.Count] = 1;
                }
            }
            first += count;
        }
        return Tensor.FromArray(result, rows, width);
    }

    /// <summary>Months, weekdays and hours become points on a circle, so that December is next to January.</summary>
    static void WriteDate(DateTime date, ColumnPlan column, Span<float> target) {
        target[0] = (float) (date - column.Start!.Value).TotalDays;
        target[1] = date.Year;
        Circle((date.Month - 1) / 12.0, target[2..]);
        target[4] = date.Day;
        Circle((int) date.DayOfWeek / 7.0, target[5..]);
        if (column.HasTime) {
            Circle(date.TimeOfDay.TotalDays, target[7..]);
        }

        static void Circle(double share, Span<float> target) => (target[0], target[1]) = ((float) Math.Sin(2 * Math.PI * share), (float) Math.Cos(2 * Math.PI * share));
    }

    static bool IsNumber(string text) => float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) && float.IsFinite(value);

    static float ToNumber(string text, string column) => IsNumber(text) ? float.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture) : throw new InvalidDataException($"'{text}' in column {column} is not a number.");

    static DateTime? ToDate(string text, string format)
        => DateTime.TryParseExact(text, format, CultureInfo.InvariantCulture, DateTimeStyles.AdjustToUniversal | DateTimeStyles.AssumeUniversal, out DateTime date) ? date : null;
}
