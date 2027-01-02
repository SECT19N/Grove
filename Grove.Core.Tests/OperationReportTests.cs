namespace Grove.Core.Tests;

public class OperationReportTests {
    private static OperationRow Row(OperationReport report, string name, bool isGradient = false) => Assert.Single(report.Operations, row => row.Name == name && row.IsGradient == isGradient);

    [Fact]
    public void CountsOperationsAndTheirGradients() {
        Tensor input = Tensor.Randn(6, 5).TrackGradient(), weights = Tensor.Randn(5, 4).TrackGradient();
        OperationReport report = OperationReport.Of(() => input.MatMul(weights).Tanh().Slice(1, 0, 2).Sum().Backward());
        Assert.Equal(1, Row(report, "MatMul").ProcessorCount);
        Assert.Equal(2, Row(report, "MatMul", isGradient: true).ProcessorCount);
        Assert.Equal(1, Row(report, "Tanh").ProcessorCount);
        Assert.Equal(1, Row(report, "Slice").ProcessorCount);
        Assert.Equal(1, Row(report, "Slice", isGradient: true).ProcessorCount);
        Assert.DoesNotContain(report.Operations, row => row.Name is "" || row.ChipCount > 0 || row.BytesToChip > 0);
        Assert.Null(report.Chip);
        Assert.Empty(report.Kernels);
    }

    [Fact]
    public void PartsAddUpToTheTotal() {
        Tensor values = Tensor.Randn(200, 200);
        OperationReport report = OperationReport.Of(() => {
            for (int i = 0; i < 20; i++) {
                values.MatMul(values).Exp();
            }
            Thread.Sleep(50);
        });
        Assert.Equal(report.Total, report.Calculating + report.EverythingElse);
        Assert.Equal(report.Calculating, report.Operations.Aggregate(TimeSpan.Zero, (sum, row) => sum + row.ProcessorTime));
        Assert.True(report.Calculating > TimeSpan.Zero);
        Assert.True(report.EverythingElse >= TimeSpan.FromMilliseconds(40), $"The pause must not count as an operation, but the rest is {report.EverythingElse}.");
        Assert.Equal(TimeSpan.Zero, report.Waiting + report.Copying + report.Starting + report.Compiling + report.ChipBusy);
    }

    [Fact]
    public void StepsInsideStepsAreNotCountedTwice() {
        OperationMeter meter = OperationMeter.Of(() => {
            using (OperationMeter.Step("Outer", 1)) {
                using (OperationMeter.Step("Inner", 1)) {
                    Thread.Sleep(60);
                }
            }
        });
        Assert.True(meter.Operations[("Inner", false)].ProcessorTime >= TimeSpan.FromMilliseconds(50));
        Assert.True(meter.Operations[("Outer", false)].ProcessorTime < TimeSpan.FromMilliseconds(30));
    }

    [Fact]
    public void CountsTheBytesOfNewArrays() {
        Tensor values = Tensor.Randn(300, 1000);
        const long Size = 300 * 1000 * sizeof(float);
        OperationReport report = OperationReport.Of(() => {
            _ = new byte[10_000_000];                    // not an operation
            values.Exp();
            values.Exp().Reshape(1000, 300);
        });
        Assert.InRange(Row(report, "Exp").BytesCreated, 2 * Size, 2 * Size + 20_000);
        Assert.Equal(report.BytesCreated, report.Operations.Sum(row => row.BytesCreated));
        OperationMeter meter = OperationMeter.Of(() => {
            using (OperationMeter.Step("Outer", 1)) {
                using (OperationMeter.Step("Inner", 1)) {
                    _ = new byte[1_000_000];
                }
            }
        });
        Assert.InRange(meter.Operations[("Inner", false)].BytesCreated, 1_000_000, 1_010_000);
        Assert.InRange(meter.Operations[("Outer", false)].BytesCreated, 0, 10_000);
    }

    [Fact]
    public void AnErrorEndsTheReport() {
        Assert.Throws<ArgumentException>(() => OperationReport.Of(() => Tensor.Ones(2, 3).MatMul(Tensor.Ones(2, 3))));
        Assert.Null(OperationMeter.Current);
        Assert.Equal(1, Row(OperationReport.Of(() => Tensor.Ones(3).Exp()), "Exp").ProcessorCount);
    }

    [Fact]
    public void RefusesAReportInsideAReport() {
        Assert.Throws<InvalidOperationException>(() => OperationReport.Of(() => OperationReport.Of(() => { })));
        Assert.Null(OperationMeter.Current);
    }

    [Fact]
    public void ResultsAreTheSame() {
        Tensor input = Tensor.Randn(8, 3, 12, 12), weights = Tensor.Randn(4, 3, 3, 3);
        (float[] Loss, float[] Gradient) Run() {
            Tensor tracked = weights.TrackGradient();
            Tensor loss = Tensor.SlidingMax(Tensor.Convolve(input, tracked, padding: 1).Clamp(0, 5), 2, 2).Sum(1).Square().Mean();
            loss.Backward();
            return (loss.ToArray(), tracked.Grad!.ToArray());
        }
        (float[] Loss, float[] Gradient) expected = Run(), actual = default;
        OperationReport.Of(() => actual = Run());
        Assert.Equal(expected.Loss, actual.Loss);
        Assert.Equal(expected.Gradient, actual.Gradient);
    }

    [Fact]
    public void PrintsATable() {
        string[] lines = OperationReport.Of(() => Tensor.Ones(10).Exp()).ToString().Split(Environment.NewLine);
        Assert.StartsWith("Total ", lines[0]);
        Assert.Contains("everything else", lines[0]);
        Assert.EndsWith(" MB", lines[0]);
        Assert.Equal(["Operation", "Runs", "ms", "MB", "created"], lines[2].Split(' ', StringSplitOptions.RemoveEmptyEntries));
        Assert.Equal(["Exp", "1"], lines[3].Split(' ', StringSplitOptions.RemoveEmptyEntries)[..2]);
        Assert.Equal(4, lines.Length);
    }
}
