using System.Diagnostics;
using System.Globalization;
using Grove.Data;

namespace Grove.Train;

/// <summary>One choice of settings, such as a learning rate and a layer size.</summary>
public sealed class SearchSettings {
    private readonly (string Name, object Value)[] values;

    /// <summary>Creates the settings.</summary>
    /// <param name="values">Names and values.</param>
    public SearchSettings(params (string Name, object Value)[] values) => this.values = values;

    /// <summary>All names and values.</summary>
    public IReadOnlyList<(string Name, object Value)> Values => values;

    /// <summary>Reads a value.</summary>
    /// <typeparam name="T">Wanted type. Numbers are converted.</typeparam>
    /// <param name="name">Name of the setting.</param>
    /// <returns>The value.</returns>
    public T Get<T>(string name) {
        foreach ((string own, object value) in values) {
            if (own == name) {
                return value is T fitting ? fitting : (T) Convert.ChangeType(value, typeof(T), CultureInfo.InvariantCulture);
            }
        }
        throw new ArgumentException($"There is no setting '{name}'. Settings: {string.Join(", ", values.Select(entry => entry.Name))}.", nameof(name));
    }

    /// <inheritdoc/>
    public override string ToString() => string.Join(", ", values.Select(entry => string.Create(CultureInfo.InvariantCulture, $"{entry.Name} {entry.Value}")));
}

/// <summary>The settings to choose from.</summary>
/// <remarks>Use <c>logarithmic: true</c> for values such as learning rates, where 0.001 and 0.01 are as far apart as 0.01 and 0.1. <c>Random</c> usually finds more than <c>Grid</c> in the same time. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="SettingsSearch" /></example>
public sealed class SearchSpace {
    private readonly List<(string Name, Func<Random, object> Draw, Func<int, object[]> Steps)> parts = [];

    /// <summary>Adds a setting with a few fixed options.</summary>
    /// <typeparam name="T">Type of the options.</typeparam>
    /// <param name="name">Name of the setting.</param>
    /// <param name="options">The options.</param>
    /// <returns>The same space, to chain calls.</returns>
    public SearchSpace Choice<T>(string name, params T[] options) where T : notnull {
        if (options.Length is 0) {
            throw new ArgumentException("Give at least one option.", nameof(options));
        }
        return Add(name, random => options[random.Next(options.Length)], _ => [.. options.Select(option => (object) option)]);
    }

    /// <summary>Adds a number from a range. It is rounded to three digits.</summary>
    /// <param name="name">Name of the setting.</param>
    /// <param name="low">Smallest value.</param>
    /// <param name="high">Largest value.</param>
    /// <param name="logarithmic">Try small values as often as large ones: 0.001 to 0.01 gets as many tries as 0.01 to 0.1. Right for learning rates.</param>
    /// <returns>The same space, to chain calls.</returns>
    public SearchSpace Range(string name, double low, double high, bool logarithmic = false) {
        if (!(high > low) || (logarithmic && low <= 0)) {
            throw new ArgumentException("The range must rise, and a logarithmic one must start above 0.", nameof(low));
        }
        double At(double place) => Math.Clamp(Rounded(logarithmic ? low * Math.Pow(high / low, place) : low + (high - low) * place), low, high);
        return Add(name, random => At(random.NextDouble()), count => [.. Places(count).Select(place => (object) At(place))]);
    }

    /// <summary>Adds a whole number from a range, both ends included.</summary>
    /// <param name="name">Name of the setting.</param>
    /// <param name="low">Smallest value.</param>
    /// <param name="high">Largest value.</param>
    /// <param name="logarithmic">Try small values as often as large ones. Right for layer sizes.</param>
    /// <returns>The same space, to chain calls.</returns>
    public SearchSpace Whole(string name, int low, int high, bool logarithmic = false) {
        if (high <= low || (logarithmic && low <= 0)) {
            throw new ArgumentException("The range must rise, and a logarithmic one must start above 0.", nameof(low));
        }
        int At(double place) => Math.Clamp((int) Math.Floor(logarithmic ? low * Math.Pow((high + 1.0) / low, place) : low + (high + 1.0 - low) * place), low, high);
        return Add(name, random => At(random.NextDouble()), count => [.. Places(count).Select(At).Distinct().Select(value => (object) value)]);
    }

    /// <summary>Random combinations. For the same number of runs this usually finds more than a grid, because every run tries a new value of every setting.</summary>
    /// <param name="count">Number of combinations. There are fewer if the space does not have that many.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>Different combinations.</returns>
    public List<SearchSettings> Random(int count, Random random) {
        const int Patience = 100;
        List<SearchSettings> found = [];
        HashSet<string> seen = [];
        for (int misses = 0; found.Count < count && misses < Patience;) {
            SearchSettings settings = new([.. parts.Select(part => (part.Name, part.Draw(random)))]);
            if (seen.Add(settings.ToString())) {
                found.Add(settings);
                misses = 0;
            } else {
                misses++;
            }
        }
        return found;
    }

    /// <summary>All combinations. Their number grows fast with every setting.</summary>
    /// <param name="steps">Values to take from each range, evenly spread. Fixed options are all used.</param>
    /// <returns>The combinations.</returns>
    public List<SearchSettings> Grid(int steps = 3) {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 2);
        IEnumerable<(string Name, object Value)[]> combinations = [[]];
        foreach ((string name, _, Func<int, object[]> values) in parts) {
            combinations = combinations.SelectMany(_ => values(steps), (start, value) => ((string Name, object Value)[]) [.. start, (name, value)]);
        }
        return [.. combinations.Select(values => new SearchSettings(values))];
    }

    private SearchSpace Add(string name, Func<Random, object> draw, Func<int, object[]> steps) {
        if (parts.Exists(part => part.Name == name)) {
            throw new ArgumentException($"There already is a setting '{name}'.", nameof(name));
        }
        parts.Add((name, draw, steps));
        return this;
    }

    static IEnumerable<double> Places(int count) => Enumerable.Range(0, count).Select(i => i / (count - 1.0));

    static double Rounded(double value) => double.Parse(value.ToString("G3", CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
}

/// <summary>What to run for one choice of settings.</summary>
/// <param name="Trainer">Trainer with a new model.</param>
/// <param name="Training">Batches to learn from.</param>
/// <param name="Validation">Batches for judging, or null to judge by the training loss.</param>
public sealed record SearchRun(Trainer Trainer, DataLoader Training, DataLoader? Validation = null);

/// <summary>Result of one run of a search.</summary>
/// <param name="Settings">The settings.</param>
/// <param name="Epochs">What happened in each epoch.</param>
/// <param name="Value">Best value of any epoch, or NaN if the run failed.</param>
/// <param name="StoppedEarly">True if it was ended because it was weaker than most others.</param>
/// <param name="Problem">Why it failed, or null.</param>
/// <param name="Duration">Time spent.</param>
public sealed record SearchTrial(SearchSettings Settings, IReadOnlyList<EpochResult> Epochs, double Value, bool StoppedEarly, string? Problem, TimeSpan Duration);

/// <summary>Results of a search.</summary>
/// <param name="Trials">All runs in the order in which they ran.</param>
/// <param name="Metric">Name of the score they were judged by, or null for the loss.</param>
/// <param name="HigherIsBetter">True for scores such as accuracy.</param>
public sealed record SearchResult(IReadOnlyList<SearchTrial> Trials, string? Metric, bool HigherIsBetter) {
    /// <summary>Runs that worked, best first.</summary>
    public IReadOnlyList<SearchTrial> Ranking => [.. Trials.Where(trial => !double.IsNaN(trial.Value)).OrderBy(trial => HigherIsBetter ? -trial.Value : trial.Value)];

    /// <summary>The best run. Its value is a little too good, because it was chosen for being the best. Measure the final model on test data.</summary>
    public SearchTrial Best => Ranking is [SearchTrial best, ..] ? best : throw new InvalidOperationException($"No run worked. The first problem: {Trials.FirstOrDefault()?.Problem ?? "there were no runs."}");
}

/// <summary>Tries many settings and compares the results.</summary>
/// <remarks>Use it when the model works and you want the last percent. Better data usually helps more. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="SettingsSearch" /></example>
public static class SettingsSearch {
    /// <summary>Other runs that are needed before a run can be called weak.</summary>
    const int FewestRivals = 3;

    /// <summary>Runs one training after the other. A run ends early if its best value so far is worse than that of half of the others at the same epoch.</summary>
    /// <param name="candidates">What to try, from <see cref="SearchSpace.Random"/> or <see cref="SearchSpace.Grid"/>.</param>
    /// <param name="create">Builds a new model, trainer and loaders for some settings. Call Tensor.Seed inside to start every model from the same random numbers.</param>
    /// <param name="metric">Name of the score to compare, or null for the validation loss.</param>
    /// <param name="higherIsBetter">True for scores such as accuracy.</param>
    /// <param name="stopAfter">Epochs that every run gets before it can be ended, or null to finish every run.</param>
    /// <param name="log">Gets one line per run, or null.</param>
    /// <param name="cancellation">Stops the search with an exception.</param>
    /// <returns>All results. The models are not kept: train again with the best settings.</returns>
    public static SearchResult Run(IEnumerable<SearchSettings> candidates, Func<SearchSettings, SearchRun> create, string? metric = null, bool higherIsBetter = false, int? stopAfter = 1,
                                   TextWriter? log = null, CancellationToken cancellation = default) {
        List<SearchTrial> trials = [];
        foreach (SearchSettings settings in candidates) {
            cancellation.ThrowIfCancellationRequested();
            Stopwatch clock = Stopwatch.StartNew();
            (Trainer trainer, DataLoader training, DataLoader? validation) = create(settings);
            Judge judge = new(trials, metric, higherIsBetter, stopAfter);
            string? problem = null;
            trainer.Supervisor = judge;
            try {
                trainer.Fit(training, validation, cancellation);
            } catch (InvalidOperationException error) when (trainer.HasDiverged) {
                problem = error.Message;                         // settings that do not work are a result too
            } finally {
                trainer.Supervisor = null;
            }
            double value = problem is null ? BestOf(judge.Epochs, judge.Epochs.Count, metric, higherIsBetter) : double.NaN;
            trials.Add(new SearchTrial(settings, judge.Epochs, value, judge.HasStopped, problem, clock.Elapsed));
            log?.WriteLine(string.Create(CultureInfo.InvariantCulture, $"run {trials.Count}: {settings}: {(problem is null ? $"{metric ?? "loss"} {value.ToString("F4", CultureInfo.InvariantCulture)}" : "failed")}{(judge.HasStopped ? $", stopped after epoch {judge.Epochs.Count}" : "")}  {clock.Elapsed.TotalSeconds:F1} s"));
        }
        return new SearchResult(trials, metric, higherIsBetter);
    }

    static double BestOf(IReadOnlyList<EpochResult> epochs, int count, string? metric, bool higherIsBetter) {
        double[] values = [.. epochs.Take(count).Select(epoch => epoch.Value(metric)).Where(value => !double.IsNaN(value))];
        return values.Length is 0 ? double.NaN : higherIsBetter ? values.Max() : values.Min();
    }

    /// <summary>Follows one run and ends it if it is weak.</summary>
    private sealed class Judge(IReadOnlyList<SearchTrial> others, string? metric, bool higherIsBetter, int? stopAfter) : Callback {
        public List<EpochResult> Epochs { get; } = [];

        public bool HasStopped { get; private set; }

        public override void OnEpochEnd(Trainer trainer, EpochResult result) {
            Epochs.Add(result);
            if (stopAfter is not int first || Epochs.Count < first || trainer.StopRequested || result.Epoch >= trainer.Options.Epochs) {
                return;
            }
            // A run that was stopped before this epoch counts with the best value it had. Leaving it out would raise the bar with every stop.
            double[] rivals = [.. others.Where(trial => trial.Problem is null).Select(trial => BestOf(trial.Epochs, Epochs.Count, metric, higherIsBetter)).Order()];
            if (rivals.Length < FewestRivals) {
                return;
            }
            double middle = (rivals[(rivals.Length - 1) / 2] + rivals[rivals.Length / 2]) / 2, own = BestOf(Epochs, Epochs.Count, metric, higherIsBetter);
            if (double.IsNaN(own) || (higherIsBetter ? own < middle : own > middle)) {
                HasStopped = true;
                trainer.StopRequested = true;
            }
        }
    }
}
