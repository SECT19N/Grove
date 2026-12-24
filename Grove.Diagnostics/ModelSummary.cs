using System.Diagnostics;
using System.Text;
using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

/// <summary>One layer of a summary.</summary>
/// <param name="Name">Position in the model, as in the names of its weights.</param>
/// <param name="Type">Kind of layer.</param>
/// <param name="OutputShape">Shape of its output.</param>
/// <param name="Parameters">Number of weights.</param>
/// <param name="Time">Duration of the run.</param>
/// <param name="IsFinite">False if the output holds infinite or undefined numbers.</param>
public sealed record LayerRow(string Name, string Type, int[] OutputShape, long Parameters, TimeSpan Time, bool IsFinite);

/// <summary>Shows what is inside a model: shapes, weights and time per layer.</summary>
public sealed class ModelSummary {
    private ModelSummary(LayerRow[] layers, long parameters, long trainable) {
        Layers = layers;
        ParameterCount = parameters;
        TrainableCount = trainable;
    }

    /// <summary>All layers in order. Chains of layers are listed one by one, and other modules as one row.</summary>
    public IReadOnlyList<LayerRow> Layers { get; }

    /// <summary>Number of all weights.</summary>
    public long ParameterCount { get; }

    /// <summary>Number of weights that training may change.</summary>
    public long TrainableCount { get; }

    /// <summary>First layer whose output is infinite or undefined, or null if all is well.</summary>
    public LayerRow? FirstBroken => Layers.FirstOrDefault(layer => !layer.IsFinite);

    /// <summary>Runs a model in evaluation mode and looks at each layer.</summary>
    /// <param name="model">Model to look at.</param>
    /// <param name="sampleInput">Any input of the right shape.</param>
    /// <returns>The summary.</returns>
    public static ModelSummary Create(Module model, Tensor sampleInput) {
        model.Build(sampleInput);                                // creates missing weights and warms up the code for fair times
        bool wasTraining = model.IsTraining;
        model.SetTraining(false);
        List<LayerRow> rows = [];
        try {
            using IDisposable pause = Autograd.NoGrad();
            Visit(model, "", sampleInput, rows);
        } finally {
            model.SetTraining(wasTraining);
        }
        return new ModelSummary([.. rows], Count(model.Parameters()), Count(model.Parameters().Where(parameter => parameter.IsTrainable)));
    }

    /// <inheritdoc/>
    public override string ToString() {
        string[][] cells = [["Layer", "Type", "Output", "Weights", "ms"], .. Layers.Select(layer => (string[]) [
            layer.Name, layer.Type, $"[{string.Join(", ", layer.OutputShape)}]", $"{layer.Parameters:N0}", $"{layer.Time.TotalMilliseconds:F2}"])];
        int[] widths = [.. Enumerable.Range(0, 5).Select(column => cells.Max(row => row[column].Length))];
        StringBuilder text = new();
        foreach (string[] row in cells) {
            text.AppendLine($"{row[0].PadRight(widths[0])}  {row[1].PadRight(widths[1])}  {row[2].PadRight(widths[2])}  {row[3].PadLeft(widths[3])}  {row[4].PadLeft(widths[4])}");
        }
        return text.Append($"{ParameterCount:N0} weights, {TrainableCount:N0} trainable, {ParameterCount * 4 / 1048576.0:F1} MB").ToString();
    }

    private static Tensor Visit(Module module, string name, Tensor input, List<LayerRow> rows) {
        if (module is Sequential) {
            foreach ((string childName, Module child) in module.Children) {
                input = Visit(child, name.Length is 0 ? childName : $"{name}.{childName}", input, rows);
            }
            return input;
        }
        Stopwatch clock = Stopwatch.StartNew();
        Tensor output = module.Forward(input);
        clock.Stop();
        rows.Add(new LayerRow(name, module.GetType().Name, output.Shape, Count(module.Parameters()), clock.Elapsed, Numbers.AreFinite(output)));
        return output;
    }

    private static long Count(IEnumerable<Parameter> parameters) => parameters.Sum(parameter => parameter.Value.Shape.Aggregate(1L, (product, size) => product * size));
}

/// <summary>State of one weight tensor and its gradient.</summary>
/// <param name="Name">Name of the weight.</param>
/// <param name="WeightSize">Root mean square of the weights.</param>
/// <param name="GradientSize">Root mean square of the gradient. Values near 0 mean that the layer hardly learns.</param>
/// <param name="ZeroShare">Part of the gradient that is exactly 0. Close to 1 hints at dead units.</param>
/// <param name="IsFinite">False if the weights or the gradient hold infinite or undefined numbers.</param>
public sealed record GradientRow(string Name, float WeightSize, float GradientSize, float ZeroShare, bool IsFinite);

/// <summary>Helps to find out why a model does not learn. Call it between Backward and the update.</summary>
public static class GradientReport {
    /// <summary>Measures all weights that have a gradient.</summary>
    /// <param name="model">Model after a backward pass.</param>
    /// <returns>One row per weight tensor.</returns>
    public static List<GradientRow> Create(Module model) => [.. model.NamedParameters().Where(entry => entry.Value.Grad is not null).Select(entry => {
        Tensor weights = entry.Value.Value.Detach(), gradient = entry.Value.Grad;
        return new GradientRow(entry.Name, Size(weights), Size(gradient), gradient.Eq(0f).Mean().Item(), Numbers.AreFinite(weights) && Numbers.AreFinite(gradient));
    })];

    static float Size(Tensor values) => values.Square().Mean().Sqrt().Item();
}

/// <summary>Checks on plain numbers.</summary>
static class Numbers {
    /// <summary>True if no value is infinite or undefined.</summary>
    public static bool AreFinite(Tensor values) => Array.TrueForAll(values.ToArray(), float.IsFinite);
}
