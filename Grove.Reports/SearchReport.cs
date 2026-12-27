using System.Globalization;
using System.Text;
using Grove.Train;

namespace Grove.Reports;

/// <summary>Shows the results of a <see cref="SettingsSearch"/> on one page.</summary>
/// <remarks>Use it after a <c>SettingsSearch</c>, to see which settings matter. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="SettingsSearch" /></example>
public static class SearchReport {
    /// <summary>Writes the page.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="result">Results of the search.</param>
    /// <param name="title">Title of the page.</param>
    public static void Write(string path, SearchResult result, string title = "Settings search") {
        const int MostLines = 8;
        IReadOnlyList<SearchTrial> ranking = result.Ranking;
        string what = result.Metric ?? "loss";
        int stopped = result.Trials.Count(trial => trial.StoppedEarly), failed = result.Trials.Count(trial => trial.Problem is not null);
        StringBuilder page = new($"<p class='status'>{result.Trials.Count} runs, {stopped} stopped early, {failed} failed, {Chart.Number(Math.Round(result.Trials.Sum(trial => trial.Duration.TotalSeconds)))} s in total</p>");
        if (ranking.Count > 0) {
            page.Append("<div class='charts'>");
            page.Append(ReportPage.Figure(Chart.Lines(ranking.Count > MostLines ? $"{what}: the best {MostLines} runs" : what, "epoch", [.. ranking.Take(MostLines).Select(trial
                => new Series($"run {Number(result, trial)}", [.. trial.Epochs.Select(epoch => (double) epoch.Epoch)], [.. trial.Epochs.Select(epoch => epoch.Value(result.Metric))]))])));
            foreach (string name in ranking[0].Settings.Values.Select(entry => entry.Name)) {
                page.Append(ReportPage.Figure(OfSetting(name, what, ranking, result.HigherIsBetter)));
            }
            page.Append("</div>");
        }
        string[] names = result.Trials.Count is 0 ? [] : [.. result.Trials[0].Settings.Values.Select(entry => entry.Name)];
        page.Append(ReportPage.Section("Runs, best first", [["run", $"best {what}", "epochs", "time", "", .. names], .. ranking.Concat(result.Trials.Where(trial => double.IsNaN(trial.Value))).Select(trial => (string[]) [
            $"{Number(result, trial)}", double.IsNaN(trial.Value) ? "" : Chart.Number(trial.Value), $"{trial.Epochs.Count}", $"{Chart.Number(Math.Round(trial.Duration.TotalSeconds, 1))} s",
            trial.Problem ?? (trial.StoppedEarly ? "stopped early" : ""), .. trial.Settings.Values.Select(entry => Text(entry.Value))])]));
        ReportPage.Write(path, title, page.ToString(), refresh: false, data: null);
    }

    static string Text(object value) => Convert.ToString(value, CultureInfo.InvariantCulture) ?? "";

    static int Number(SearchResult result, SearchTrial trial) => 1 + result.Trials.Index().First(entry => ReferenceEquals(entry.Item, trial)).Index;

    /// <summary>Value of each run over one setting. Runs that ended early are drawn apart, because they had less time.</summary>
    static Chart OfSetting(string name, string what, IReadOnlyList<SearchTrial> trials, bool higherIsBetter) {
        const int FewValues = 5;
        object[] values = [.. trials.Select(trial => trial.Settings.Get<object>(name))], different = [.. values.Distinct().Order()];
        if (different.Length <= FewValues || !Array.TrueForAll(values, value => value is int or long or float or double)) {
            return Chart.Bars($"Best {what} for each {name}", [.. different.Select(Text)],
                              [.. different.Select(value => trials.Where(trial => trial.Settings.Get<object>(name).Equals(value)).Select(trial => trial.Value)).Select(own => higherIsBetter ? own.Max() : own.Min())]);
        }
        double[] numbers = Array.ConvertAll(values, value => Convert.ToDouble(value, CultureInfo.InvariantCulture));
        bool wide = numbers.Min() > 0 && numbers.Max() / numbers.Min() > 50;
        Series Of(string label, bool stoppedEarly) {
            (SearchTrial Trial, double X)[] own = [.. trials.Select((trial, i) => (trial, wide ? Math.Log10(numbers[i]) : numbers[i])).Where(entry => entry.trial.StoppedEarly == stoppedEarly)];
            return new Series(label, [.. own.Select(entry => entry.X)], [.. own.Select(entry => entry.Trial.Value)]);
        }
        return Chart.Scatter($"Best {what} over {name}", wide ? $"log10 of {name}" : name, what, [.. new[] { Of("finished", false), Of("stopped early", true) }.Where(series => series.X.Count > 0)]);
    }
}
