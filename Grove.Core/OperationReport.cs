using System.Globalization;
using System.Text;

namespace Grove.Core;

/// <summary>Runs of an operation on the processor for one reason.</summary>
/// <param name="Reason">Why no graphics chip did it: "no kernel", "too small" or "numbers not on the chip". Empty if none was in use.</param>
/// <param name="Count">Number of runs.</param>
/// <param name="Time">Their time.</param>
public sealed record ProcessorRuns(string Reason, int Count, TimeSpan Time);

/// <summary>One kind of operation in a report.</summary>
/// <param name="Name">What was calculated, mostly with the names of ONNX.</param>
/// <param name="IsGradient">True for the backward pass.</param>
/// <param name="ChipCount">Runs on the graphics chip.</param>
/// <param name="ChipTime">Time the chip needed for them.</param>
/// <param name="ProcessorCount">Runs on the processor.</param>
/// <param name="ProcessorTime">Time the processor needed, also for its part in runs on the chip. Without waiting and copying.</param>
/// <param name="WaitingTime">Time in which the processor waited for the chip or copied numbers, because this operation asked for them.</param>
/// <param name="BytesToChip">Bytes copied to the chip.</param>
/// <param name="BytesFromChip">Bytes copied back.</param>
/// <param name="ProcessorRuns">The runs on the processor by reason, the slowest first.</param>
public sealed record OperationRow(string Name, bool IsGradient, int ChipCount, TimeSpan ChipTime, int ProcessorCount, TimeSpan ProcessorTime, TimeSpan WaitingTime,
    long BytesToChip, long BytesFromChip, IReadOnlyList<ProcessorRuns> ProcessorRuns) {
    /// <summary>Bytes of new arrays in the memory of the processor. The garbage collector has to free them again, so many of them cost time.</summary>
    public long BytesCreated { get; init; }
}

/// <summary>The time of one program on the graphics chip. An operation may need several.</summary>
/// <param name="Name">Name in the source code of the kernels.</param>
/// <param name="Count">Number of runs.</param>
/// <param name="Time">Their time on the chip.</param>
public sealed record KernelRow(string Name, int Count, TimeSpan Time);

/// <summary>Shows which operations take the time, and with a graphics chip also what ran there, what did not and why.</summary>
/// <remarks>Use it when a network is slower than expected. Run the code once before, because the first run also prepares things. More in the <see href="https://sect19n.github.io/Grove/guides/graphics-chip.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="OperationReport" /></example>
public sealed class OperationReport {
    private OperationReport(OperationMeter meter) {
        Total = meter.Total;
        Chip = meter.Devices.Any() ? string.Join(", ", meter.Devices) : null;
        Starting = meter.Work[(int) DeviceWork.Start];
        Compiling = meter.Work[(int) DeviceWork.Compile];
        Waiting = meter.Work[(int) DeviceWork.Wait];
        Copying = meter.Work[(int) DeviceWork.Copy];
        Operations = [.. meter.Operations.Select(entry => {
            OperationCosts costs = entry.Value;
            ProcessorRuns[] runs = [.. costs.Reasons.Select(reason => new ProcessorRuns(reason.Key, reason.Value.Count, reason.Value.Time)).OrderByDescending(reason => reason.Time)];
            return new OperationRow(entry.Key.Name, entry.Key.IsGradient, costs.DeviceCount, costs.DeviceTime, runs.Sum(run => run.Count), costs.ProcessorTime, costs.Waiting,
                costs.BytesToDevice, costs.BytesFromDevice, runs) { BytesCreated = costs.BytesCreated };
        }).OrderByDescending(row => row.ChipTime + row.ProcessorTime + row.WaitingTime)];
        Kernels = [.. meter.Kernels.Select(entry => new KernelRow(entry.Key, entry.Value.Count, entry.Value.Time)).OrderByDescending(row => row.Time)];
        Calculating = Sum(Operations.Select(row => row.ProcessorTime));
        ChipBusy = Sum(Kernels.Select(row => row.Time));
        BytesCreated = Operations.Sum(row => row.BytesCreated);
    }

    /// <summary>Time from start to end.</summary>
    public TimeSpan Total { get; }

    /// <summary>Time in which the processor worked on operations.</summary>
    public TimeSpan Calculating { get; }

    /// <summary>Time the processor needed to hand work to the chip.</summary>
    public TimeSpan Starting { get; }

    /// <summary>Time to translate the kernels for the chip. Only needed when one is used for the first time.</summary>
    public TimeSpan Compiling { get; }

    /// <summary>Time in which the processor waited for the chip.</summary>
    public TimeSpan Waiting { get; }

    /// <summary>Time to copy numbers to the chip and back.</summary>
    public TimeSpan Copying { get; }

    /// <summary>The rest: reading data, your own code, and whatever else is not an operation on tensors.</summary>
    public TimeSpan EverythingElse => Total - Calculating - Starting - Compiling - Waiting - Copying;

    /// <summary>Time in which the chip calculated. It works while the processor goes on, so this overlaps with the other times.</summary>
    public TimeSpan ChipBusy { get; }

    /// <summary>Bytes of new arrays that all operations created in the memory of the processor. They are not in use at the same time.</summary>
    public long BytesCreated { get; }

    /// <summary>Name of the graphics chip, or null if none was used.</summary>
    public string? Chip { get; }

    /// <summary>One row per kind of operation, the slowest first. The backward pass has rows of its own.</summary>
    public IReadOnlyList<OperationRow> Operations { get; }

    /// <summary>One row per program on the chip, the slowest first.</summary>
    public IReadOnlyList<KernelRow> Kernels { get; }

    /// <summary>Runs something and reports where the time went. Only operations on this thread are listed.</summary>
    /// <param name="run">What to run, such as a training step or a prediction.</param>
    /// <returns>The report. Print it to see it as a table.</returns>
    public static OperationReport Of(Action run) => new(OperationMeter.Of(run));

    /// <summary>The report as a table. All times are in milliseconds.</summary>
    /// <returns>Several lines of text.</returns>
    public override string ToString() {
        StringBuilder text = new();
        text.Append(CultureInfo.InvariantCulture, $"Total {Number(Total)} ms: processor calculating {Number(Calculating)}");
        if (Chip is not null) {
            text.Append(CultureInfo.InvariantCulture, $", starting the chip {Number(Starting)}, waiting for the chip {Number(Waiting)}, copying {Number(Copying)}");
            if (Compiling > TimeSpan.Zero) {
                text.Append(CultureInfo.InvariantCulture, $", compiling kernels {Number(Compiling)}");
            }
        }
        text.AppendLine(CultureInfo.InvariantCulture, $", everything else {Number(EverythingElse)}. New arrays: {Megabytes(BytesCreated)} MB");
        if (Chip is not null) {
            text.AppendLine(CultureInfo.InvariantCulture, $"{Chip} was busy for {Number(ChipBusy)} ms ({ChipBusy / Total:P0})");
        }
        List<string[]> table = [Chip is null ? ["Operation", "Runs", "ms", "MB created"] : ["Operation", "Chip runs", "ms", "Processor runs", "ms", "MB created", "Waiting ms", "MB to chip", "MB back", "Why on the processor"]];
        foreach (OperationRow row in Operations) {
            string name = row.IsGradient ? $"{row.Name} (gradient)" : row.Name;
            table.Add(Chip is null
                ? [name, Whole(row.ProcessorCount), Number(row.ProcessorTime), Megabytes(row.BytesCreated)]
                : [name, Whole(row.ChipCount), Number(row.ChipTime), Whole(row.ProcessorCount), Number(row.ProcessorTime), Megabytes(row.BytesCreated), Number(row.WaitingTime), Megabytes(row.BytesToChip), Megabytes(row.BytesFromChip), Why(row)]);
        }
        AddTable(text, table, Chip is null ? 4 : 9);
        if (Kernels.Count > 0) {
            AddTable(text, [["Kernel", "Runs", "ms"], .. Kernels.Select(row => new[] { row.Name, Whole(row.Count), Number(row.Time) })], 3);
        }
        return text.ToString().TrimEnd();
    }

    private static string Why(OperationRow row) => row.ProcessorRuns.Count is 1 ? row.ProcessorRuns[0].Reason
        : string.Join(", ", row.ProcessorRuns.Select(run => $"{(run.Reason is "" ? "no chip in use" : run.Reason)} {run.Count}x {Number(run.Time)} ms"));

    /// <summary>Adds lines whose columns are as wide as needed. Names stand on the left, numbers on the right, and columns after them on the left again.</summary>
    private static void AddTable(StringBuilder text, List<string[]> table, int numbersEnd) {
        text.AppendLine();
        int[] widths = [.. table[0].Select((_, column) => table.Max(line => line[column].Length))];
        foreach (string[] line in table) {
            text.AppendLine(string.Join("  ", line.Select((cell, column) => column > 0 && column < numbersEnd ? cell.PadLeft(widths[column]) : cell.PadRight(widths[column]))).TrimEnd());
        }
    }

    private static TimeSpan Sum(IEnumerable<TimeSpan> times) => times.Aggregate(TimeSpan.Zero, (sum, time) => sum + time);

    private static string Whole(int number) => number is 0 ? "-" : number.ToString(CultureInfo.InvariantCulture);

    private static string Number(TimeSpan time) => time.TotalMilliseconds.ToString(time.TotalMilliseconds < 100 ? "F1" : "F0", CultureInfo.InvariantCulture);

    private static string Megabytes(long bytes) => bytes is 0 ? "-" : (bytes / 1e6).ToString("F1", CultureInfo.InvariantCulture);
}
