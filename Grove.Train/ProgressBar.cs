using System.Globalization;

namespace Grove.Train;

/// <summary>Where the current epoch stands after a batch.</summary>
/// <param name="Trainer">The running trainer.</param>
/// <param name="Epoch">Number of the epoch, from 1.</param>
/// <param name="EpochCount">Epochs in the whole run.</param>
/// <param name="IsValidation">True while the validation data is checked.</param>
/// <param name="Batch">Finished batches of this pass.</param>
/// <param name="BatchCount">All batches of this pass.</param>
/// <param name="Loss">Mean loss of this pass so far.</param>
/// <param name="Elapsed">Time since the pass started.</param>
public readonly record struct BatchProgress(Trainer Trainer, int Epoch, int EpochCount, bool IsValidation, int Batch, int BatchCount, double Loss, TimeSpan Elapsed);

/// <summary>Ready-made parts for the line of a <see cref="ProgressBar"/>. Any function that turns the progress into text works too, and empty text is left out.</summary>
public static class Show {
    /// <summary>Mean loss so far.</summary>
    /// <param name="progress">Where the epoch stands.</param>
    /// <returns>The text.</returns>
    public static string Loss(BatchProgress progress) => Format($"loss {progress.Loss:F4}");

    /// <summary>Learning rate of the last update.</summary>
    /// <param name="progress">Where the epoch stands.</param>
    /// <returns>The text.</returns>
    public static string LearningRate(BatchProgress progress) => Format($"rate {progress.Trainer.Optimizer.LearningRate:G3}");

    /// <summary>Joint size of all gradients before clipping. Sudden jumps hint at a learning rate that is too high. Empty without <see cref="TrainingOptions.ClipNorm"/>.</summary>
    /// <param name="progress">Where the epoch stands.</param>
    /// <returns>The text.</returns>
    public static string GradientNorm(BatchProgress progress) => progress.Trainer.GradientNorm is float norm ? Format($"gradient {norm:G3}") : "";

    /// <summary>Mean time per batch.</summary>
    /// <param name="progress">Where the epoch stands.</param>
    /// <returns>The text.</returns>
    public static string Speed(BatchProgress progress) {
        double milliseconds = progress.Elapsed.TotalMilliseconds / Math.Max(1, progress.Batch);
        return milliseconds < 1000 ? Format($"{milliseconds:F1} ms/step") : Format($"{milliseconds / 1000:F1} s/step");
    }

    /// <summary>Expected time until this pass is done.</summary>
    /// <param name="progress">Where the epoch stands.</param>
    /// <returns>The text.</returns>
    public static string TimeLeft(BatchProgress progress)
        => Duration(progress.Elapsed / Math.Max(1, progress.Batch) * (progress.BatchCount - progress.Batch)) + " left";

    /// <summary>Memory used by the program.</summary>
    /// <param name="progress">Where the epoch stands.</param>
    /// <returns>The text.</returns>
    public static string Memory(BatchProgress progress) => Format($"{Environment.WorkingSet / 1048576.0:F0} MB");

    /// <summary>A metric over the batches of this pass so far.</summary>
    /// <param name="metric">Name of one of the metrics in <see cref="TrainingOptions.Metrics"/>.</param>
    /// <returns>A part for the line.</returns>
    public static Func<BatchProgress, string> Score(string metric) => progress => Format($"{metric} {progress.Trainer.CurrentScore(metric):F4}");

    /// <summary>The usual line after an epoch: losses, scores, learning rate and time. Scores of the training data follow in brackets.</summary>
    /// <param name="result">What happened in the epoch.</param>
    /// <returns>The text.</returns>
    public static string Epoch(EpochResult result) {
        string validation = result.ValidationLoss is double loss ? Format($"  validation {loss:F4}") : "";
        string scores = string.Concat(result.Metrics.Select(entry => Format($"  {entry.Key} {entry.Value:F4}")
            + (result.ValidationLoss is not null && result.TrainingMetrics.TryGetValue(entry.Key, out double training) ? Format($" (training {training:F4})") : "")));
        return Format($"epoch {result.Epoch}  loss {result.TrainingLoss:F4}{validation}{scores}  rate {result.LearningRate:G3}  {Duration(result.Duration)}");
    }

    static string Duration(TimeSpan time) => time.TotalSeconds < 60 ? Format($"{time.TotalSeconds:F1} s")
        : time.TotalHours < 1 ? Format($"{(int) time.TotalMinutes} min {time.Seconds} s")
        : Format($"{(int) time.TotalHours} h {time.Minutes} min");

    static string Format(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);
}

/// <summary>Shows a bar that moves with every batch, and leaves one line per epoch. When the output goes to a file, only those lines are written.</summary>
/// <remarks>Choose what it shows with <c>Parts</c>. For output that goes into a file, <see cref="PrintProgress"/> is enough. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Trainer" /></example>
public sealed class ProgressBar : Callback {
    const int BarWidth = 24;

    /// <summary>Drawing more often would cost time and only flicker.</summary>
    static readonly TimeSpan Pause = TimeSpan.FromMilliseconds(100);

    private readonly TextWriter output;
    private readonly bool isLive;
    private readonly int? width;
    private readonly (char Done, char Open) marks;
    private long lastDrawn;
    private int shownLength;

    /// <summary>Creates the callback for the console.</summary>
    public ProgressBar() : this(Console.Out, !Console.IsOutputRedirected, null) { }

    /// <summary>Creates the callback for any output.</summary>
    /// <param name="output">Where to print.</param>
    /// <param name="isLive">Draw the bar. Needs a terminal that can go back to the start of a line.</param>
    /// <param name="width">Characters per line, or null to ask the console.</param>
    public ProgressBar(TextWriter output, bool isLive, int? width = null) {
        this.output = output;
        this.isLive = isLive;
        this.width = width;
        // Old consoles cannot print the line characters and would show question marks.
        marks = output.Encoding.GetString(output.Encoding.GetBytes("━─")) is "━─" ? ('━', '─') : ('#', '-');
    }

    /// <summary>What to show next to the bar, from left to right. See <see cref="Show"/>.</summary>
    public IReadOnlyList<Func<BatchProgress, string>> Parts { get; init; } = [Show.Loss, Show.Speed, Show.TimeLeft];

    /// <summary>Text of the line that stays after each epoch.</summary>
    public Func<EpochResult, string> EpochLine { get; init; } = Show.Epoch;

    /// <inheritdoc/>
    public override void OnBatch(BatchProgress progress) {
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (!isLive || (progress.Batch < progress.BatchCount && lastDrawn is not 0 && System.Diagnostics.Stopwatch.GetElapsedTime(lastDrawn, now) < Pause)) {
            return;
        }
        lastDrawn = now;
        int done = (int) ((long) BarWidth * progress.Batch / progress.BatchCount);
        string count = progress.BatchCount.ToString(CultureInfo.InvariantCulture);
        string head = $"epoch {progress.Epoch}/{progress.EpochCount}  {new string(marks.Done, done)}{new string(marks.Open, BarWidth - done)}  "
            + $"{progress.Batch.ToString(CultureInfo.InvariantCulture).PadLeft(count.Length)}/{count}{(progress.IsValidation ? "  validating" : "")}";
        Draw(string.Join("  ", Parts.Select(part => part(progress)).Where(text => text.Length > 0).Prepend(head)));
    }

    /// <inheritdoc/>
    public override void OnEpochEnd(Trainer trainer, EpochResult result) {
        Draw("");
        output.WriteLine(EpochLine(result));
    }

    /// <inheritdoc/>
    public override void OnEnd(Trainer trainer) => Draw("");        // after an error the bar would stick to the message

    /// <summary>Replaces the current line.</summary>
    private void Draw(string text) {
        if (text.Length is 0 && shownLength is 0) {
            return;
        }
        int limit = Math.Max(10, (width ?? ConsoleWidth()) - 1);         // a full line would jump to the next one
        text = text.Length > limit ? text[..limit] : text;
        output.Write('\r' + text.PadRight(Math.Min(limit, shownLength)) + (text.Length is 0 ? "\r" : ""));
        output.Flush();
        shownLength = text.Length;
    }

    private static int ConsoleWidth() {
        try {
            return Console.WindowWidth > 0 ? Console.WindowWidth : 80;
        } catch (IOException) {
            return 80;
        }
    }
}
