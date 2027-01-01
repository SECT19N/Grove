using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Backends.OpenCl.Tests;

public class ReportTests {
    private static OperationRow Row(OperationReport report, string name, bool isGradient = false) => Assert.Single(report.Operations, row => row.Name == name && row.IsGradient == isGradient);

    private static void AddsUp(OperationReport report) {
        Assert.Equal(OpenCl.Default.Name, report.Chip);
        Assert.Equal(report.Total, report.Calculating + report.Starting + report.Compiling + report.Waiting + report.Copying + report.EverythingElse);
        Assert.True(report.EverythingElse >= TimeSpan.Zero);
        Assert.InRange(report.ChipBusy, TimeSpan.FromTicks(1), report.Total);
        double kernels = report.Kernels.Sum(row => row.Time.TotalMilliseconds), operations = report.Operations.Sum(row => row.ChipTime.TotalMilliseconds);
        Assert.Equal(kernels, operations, 0.01);
    }

    [GraphicsFact]
    public void ShowsTrainingAndPrediction() {
        Sequential model = new(new Conv2D(32, 3, padding: 1), new BatchNorm(), new Relu(), new Conv2D(64, 3, padding: 1), new BatchNorm(), new Relu(), new MaxPool2D(2), new GlobalAvgPool(), new Dense(4));
        Tensor photos = Tensor.Randn(8, 3, 64, 64);
        AdamW optimizer = new();
        using IDisposable use = Device.Use(OpenCl.Default);
        model.Build(photos);
        OperationReport training = OperationReport.Of(() => {
            model.Forward(photos).Square().Mean().Backward();
            optimizer.Step(model.Parameters());
        });
        AddsUp(training);
        Assert.True(Row(training, "Conv").ChipCount > 0);
        Assert.True(Row(training, "Conv", isGradient: true).ChipCount > 0);
        Assert.True(Row(training, "BatchNormalization", isGradient: true).BytesFromChip > 0);
        Assert.Contains(training.Kernels, row => row.Name is "convolve" && row.Count > 0);

        OperationReport prediction = OperationReport.Of(() => model.Predict(photos).ToArray());
        AddsUp(prediction);
        Assert.DoesNotContain(prediction.Operations, row => row.IsGradient);
        Assert.Contains("was busy for", prediction.ToString());
    }

    [GraphicsFact]
    public void SaysWhyTheProcessorDidIt() {
        Tensor onProcessor = Tensor.Rand(100, 100), small = Tensor.Rand(10);
        using IDisposable use = Device.Use(OpenCl.Default);
        Tensor onChip = Tensor.Rand(256, 256).MatMul(Tensor.Rand(256, 256));
        OperationReport report = OperationReport.Of(() => {
            (onChip + 1f).Sqrt();
            small.Exp();
            onProcessor.Tanh();
            onChip.CumSum(0);
        });
        Assert.Equal((1, 0), (Row(report, "Add").ChipCount, Row(report, "Add").ProcessorCount));
        Assert.Equal("too small", Assert.Single(Row(report, "Exp").ProcessorRuns).Reason);
        Assert.Equal("numbers not on the chip", Assert.Single(Row(report, "Tanh").ProcessorRuns).Reason);
        Assert.Equal("no kernel", Assert.Single(Row(report, "CumSum").ProcessorRuns).Reason);
        Assert.Equal(4 * 256 * 256, Row(report, "CumSum").BytesFromChip);
        Assert.Equal(0, Row(report, "Add").BytesToChip);                    // a single number goes along with the kernel
    }

    [GraphicsFact]
    public void AMissingKernelIsNotCalledSmall() {
        // 4,000 numbers are few, but this is a lot of work, and the filters are too wide for the kernel.
        Tensor sound = Tensor.Rand(1, 1, 1, 4000), filters = Tensor.Rand(512, 1, 1, 33);
        using IDisposable use = Device.Use(OpenCl.Default);
        OperationReport report = OperationReport.Of(() => Tensor.Convolve(sound, filters));
        Assert.Equal("no kernel", Assert.Single(Row(report, "Conv").ProcessorRuns).Reason);
    }

    [GraphicsFact]
    public void CopiesOutsideOfOperationsAreListed() {
        Tensor left = Tensor.Rand(256, 256), right = Tensor.Rand(256, 256);
        using IDisposable use = Device.Use(OpenCl.Default);
        OperationReport report = OperationReport.Of(() => left.MatMul(right).ToArray());
        Assert.Equal(2 * 4 * 256 * 256, Row(report, "MatMul").BytesToChip);
        Assert.Equal(4 * 256 * 256, Row(report, "Outside of operations").BytesFromChip);
    }

    [GraphicsFact]
    public void TheChipCanBeChosenInsideTheReport() {
        Tensor left = Tensor.Rand(256, 256), right = Tensor.Rand(256, 256);
        OperationReport report = OperationReport.Of(() => {
            using IDisposable use = Device.Use(OpenCl.Default);
            left.MatMul(right).ToArray();
        });
        Assert.Equal(1, Row(report, "MatMul").ChipCount);
        AddsUp(report);
    }

    [GraphicsFact]
    public void EverythingWorksAfterwardsAlsoAfterAnError() {
        Tensor left = Tensor.Rand(256, 256), right = Tensor.Rand(256, 256);
        using IDisposable use = Device.Use(OpenCl.Default);
        float[] before = left.MatMul(right).ToArray(), inside = [];
        OperationReport.Of(() => inside = left.MatMul(right).ToArray());
        Assert.Throws<FormatException>(() => OperationReport.Of(() => {
            left.MatMul(right);
            throw new FormatException();
        }));
        Assert.Equal(before, inside);
        Assert.Equal(before, left.MatMul(right).ToArray());
    }

    [GraphicsFact]
    public void SeveralThreadsCanReportAtOnce() {
        Tensor left = Tensor.Rand(256, 256), right = Tensor.Rand(256, 256);
        OperationReport[] reports = new OperationReport[4];
        Thread[] threads = [.. Enumerable.Range(0, reports.Length).Select(i => new Thread(() => {
            using IDisposable use = Device.Use(OpenCl.Default);
            reports[i] = OperationReport.Of(() => {
                for (int run = 0; run <= i; run++) {
                    left.MatMul(right).ToArray();
                }
            });
        }))];
        Array.ForEach(threads, thread => thread.Start());
        Array.ForEach(threads, thread => thread.Join());
        for (int i = 0; i < reports.Length; i++) {
            Assert.Equal(i + 1, Row(reports[i], "MatMul").ChipCount);
            Assert.Equal(i + 1, Assert.Single(reports[i].Kernels, row => row.Name is "multiply").Count);
        }
    }
}
