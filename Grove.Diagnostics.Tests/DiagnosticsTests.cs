using Grove.Nn;

namespace Grove.Diagnostics.Tests;

/// <summary>Tests for model reports.</summary>
public class DiagnosticsTests {
    /// <summary>Shapes and counts of nested chains.</summary>
    [Fact]
    public void Summary() {
        Module frozen = new Dense(3);
        frozen.Freeze();
        Module model = new Sequential(new Sequential(new Conv2D(4, 3), new Relu()), new GlobalAvgPool(), frozen);
        ModelSummary summary = ModelSummary.Create(model, Tensor.Randn(2, 1, 8, 8));
        Assert.Equal(["0.0", "0.1", "1", "2"], summary.Layers.Select(layer => layer.Name));
        Assert.Equal([2, 4, 6, 6], summary.Layers[0].OutputShape);
        Assert.Equal(40, summary.Layers[0].Parameters);
        Assert.Equal((40 + 15, 40), (summary.ParameterCount, summary.TrainableCount));
        Assert.Null(summary.FirstBroken);
        Assert.Contains("Conv2D", summary.ToString());
        Assert.True(model.IsTraining);
    }

    /// <summary>Parts of other modules are listed below them, down to the wanted level.</summary>
    [Fact]
    public void SummaryOfNestedModules() {
        Module model = new Sequential(new ResidualBlock(4), new GlobalAvgPool());
        Tensor sample = Tensor.Randn(1, 4, 8, 8);
        Assert.Equal(["0", "1"], model.Summary(sample, depth: 0).Layers.Select(layer => layer.Name));
        ModelSummary summary = model.Summary(sample);
        LayerRow[] parts = [.. summary.Layers.Where(layer => layer.Depth is 1)];
        Assert.NotEmpty(parts);
        Assert.All(parts, part => Assert.StartsWith("0.", part.Name));
        Assert.Equal(summary.Layers[0].Parameters, parts.Sum(part => part.Parameters));
        Assert.Contains("\n  0.", summary.ToString());
        Assert.All(parts, part => Assert.Equal([1, 4, 8, 8], part.OutputShape));
        Assert.True(summary.Layers[0].Time >= parts.Aggregate(TimeSpan.Zero, (sum, part) => sum + part.Time));
    }

    /// <summary>The broken part is named, not the module around it, and nobody watches afterwards.</summary>
    [Fact]
    public void FindsBrokenPart() {
        Module model = new Residual(new Sequential(new Dense(2), new Lambda(input => (input - input - 1f).Log()), new Relu()));
        Assert.Equal("0.1", model.Summary(Tensor.Randn(2, 2), depth: 2).FirstBroken?.Name);
        Assert.Equal("", model.Summary(Tensor.Randn(2, 2), depth: 0).FirstBroken?.Name);
    }

    /// <summary>The first layer that produces undefined numbers is named.</summary>
    [Fact]
    public void FindsBrokenLayer() {
        Module model = new Sequential(new Dense(3), new Lambda(input => (input - input - 1f).Log()), new Relu());
        Assert.Equal("1", ModelSummary.Create(model, Tensor.Randn(2, 2)).FirstBroken?.Name);
    }

    /// <summary>Dead units show up as zero gradients.</summary>
    [Fact]
    public void Gradients() {
        Module model = new Sequential(new Dense(3), new Lambda(input => Activations.Relu(input - 1000f)), new Dense(1));
        model.Forward(Tensor.Randn(4, 2)).Sum().Backward();
        List<GradientRow> report = GradientReport.Create(model);
        Assert.Equal(1, report.First(row => row.Name is "0.weights").ZeroShare);
        Assert.Equal(0, report.First(row => row.Name is "2.bias").ZeroShare);
        Check.Close(4, report.First(row => row.Name is "2.bias").GradientSize);
        Assert.All(report, row => Assert.True(row.IsFinite));
    }
}
