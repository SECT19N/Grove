using Grove.Core;

namespace Grove.Metrics;

/// <summary>Scores one output of a model that has several.</summary>
public sealed class OutputMetric : NamedMetric {
    /// <summary>Creates the metric.</summary>
    /// <param name="output">Name of the output and of its target.</param>
    /// <param name="metric">How to score it.</param>
    public OutputMetric(string output, Metric metric) {
        Output = output;
        Inner = metric;
    }

    /// <summary>Name of the output.</summary>
    public string Output { get; }

    /// <summary>The metric that scores the output.</summary>
    public Metric Inner { get; }

    /// <inheritdoc/>
    public override string Name => $"{Output} {Inner.Name}";

    /// <inheritdoc/>
    public override void Reset() => Inner.Reset();

    /// <inheritdoc/>
    public override void Update(IReadOnlyDictionary<string, Tensor> predictions, IReadOnlyDictionary<string, Tensor> targets) {
        if (!predictions.TryGetValue(Output, out Tensor? prediction) || !targets.TryGetValue(Output, out Tensor? target)) {
            throw new ArgumentException($"The metric '{Name}' needs a model output and a target called '{Output}'.");
        }
        Update(prediction, target);
    }

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) => Inner.Update(prediction, target);

    /// <inheritdoc/>
    public override double Compute() => Inner.Compute();
}
