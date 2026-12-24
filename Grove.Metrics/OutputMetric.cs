using Grove.Core;

namespace Grove.Metrics;

/// <summary>Scores one output of a model that has several.</summary>
public sealed class OutputMetric : Metric {
    private readonly Metric metric;

    /// <summary>Creates the metric.</summary>
    /// <param name="output">Name of the output and of its target.</param>
    /// <param name="metric">How to score it.</param>
    public OutputMetric(string output, Metric metric) {
        Output = output;
        this.metric = metric;
    }

    /// <summary>Name of the output.</summary>
    public string Output { get; }

    /// <inheritdoc/>
    public override string Name => $"{Output} {metric.Name}";

    /// <inheritdoc/>
    public override void Reset() => metric.Reset();

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) => metric.Update(prediction, target);

    /// <inheritdoc/>
    public override double Compute() => metric.Compute();
}
