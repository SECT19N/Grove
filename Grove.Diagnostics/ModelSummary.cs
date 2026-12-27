using System.Globalization;
using System.Text;
using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

/// <summary>One layer of a summary.</summary>
/// <param name="Name">Position in the model, as in the names of its weights.</param>
/// <param name="Type">Kind of layer.</param>
/// <param name="OutputShape">Shape of its output. Empty if the model never ran this layer on its own.</param>
/// <param name="Parameters">Number of weights.</param>
/// <param name="Time">Duration of its runs, including the parts inside it.</param>
/// <param name="IsFinite">False if the output holds infinite or undefined numbers.</param>
public sealed record LayerRow(string Name, string Type, int[] OutputShape, long Parameters, TimeSpan Time, bool IsFinite) {
    /// <summary>0 for a layer of the main chain. Above 0 for a part inside such a layer.</summary>
    public int Depth { get; init; }
}

/// <summary>Shows what is inside a model: shapes, weights and time per layer.</summary>
/// <remarks>Look at it before the first training: it shows wrong shapes and layers that are larger than intended. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="ModelSummary" /></example>
public sealed class ModelSummary {
    private ModelSummary(LayerRow[] layers, LayerRow? firstBroken, long parameters, long trainable) {
        Layers = layers;
        FirstBroken = firstBroken;
        ParameterCount = parameters;
        TrainableCount = trainable;
    }

    /// <summary>All layers in order. Chains of layers are listed one by one. Other modules have one row, followed by their parts.</summary>
    public IReadOnlyList<LayerRow> Layers { get; }

    /// <summary>Number of all weights.</summary>
    public long ParameterCount { get; }

    /// <summary>Memory used by the weights, in bytes. Packed weights need less.</summary>
    public long ByteCount { get; private init; }

    /// <summary>Number of weights that training may change.</summary>
    public long TrainableCount { get; }

    /// <summary>First layer whose output is infinite or undefined, or null if all is well.</summary>
    public LayerRow? FirstBroken { get; }

    /// <summary>Runs a model in evaluation mode and looks at each layer.</summary>
    /// <param name="model">Model to look at.</param>
    /// <param name="sampleInput">Any input of the right shape.</param>
    /// <param name="depth">Levels of parts to list inside modules that are not simple chains. 0 lists none.</param>
    /// <returns>The summary.</returns>
    public static ModelSummary Create(Module model, Tensor sampleInput, int depth = 1) => Create(model, () => model.Build(sampleInput), () => model.Forward(sampleInput), depth);

    /// <summary>Runs a model with named inputs in evaluation mode and looks at each layer.</summary>
    /// <param name="model">Model to look at.</param>
    /// <param name="sampleInputs">Any inputs of the right shapes, by name.</param>
    /// <param name="depth">Levels of parts to list inside modules that are not simple chains. 0 lists none.</param>
    /// <returns>The summary.</returns>
    public static ModelSummary Create(MultiModule model, IReadOnlyDictionary<string, Tensor> sampleInputs, int depth = 1) => Create(model, () => model.Build(sampleInputs), () => model.Forward(sampleInputs), depth);

    private static ModelSummary Create(Module model, Action build, Action run, int depth) {
        build();                                                 // creates missing weights and warms up the code for fair times
        bool wasTraining = model.IsTraining;
        model.SetTraining(false);
        Dictionary<string, (int[] Shape, TimeSpan Time, bool IsFinite)> calls = [];
        List<string> broken = [];                                // in the order in which they finished
        try {
            using IDisposable pause = Autograd.NoGrad();
            using IDisposable watch = model.Watch(call => {
                bool isFinite = Numbers.AreFinite(call.Output);
                if (!isFinite) {
                    broken.Add(call.Name);
                }
                (_, TimeSpan time, bool wasFinite) = calls.GetValueOrDefault(call.Name, ([], TimeSpan.Zero, true));
                calls[call.Name] = (call.Output.Shape, time + call.Time, wasFinite && isFinite);
            });
            run();
        } finally {
            model.SetTraining(wasTraining);
        }
        List<LayerRow> rows = [];
        List(model, "", 0);
        LayerRow? firstBroken = broken.Select(name => rows.Find(row => row.Name == name)).FirstOrDefault(row => row is not null);
        return new ModelSummary([.. rows], firstBroken, Count(model.Parameters()), Count(model.Parameters().Where(parameter => parameter.IsTrainable))) { ByteCount = model.Parameters().Sum(parameter => parameter.ByteCount) };

        void List(Module module, string name, int level) {
            bool isChain = module is Sequential && level is 0;
            if (!isChain) {
                (int[] shape, TimeSpan time, bool isFinite) = calls.GetValueOrDefault(name, ([], TimeSpan.Zero, true));
                rows.Add(new LayerRow(name, module.GetType().Name, shape, Count(module.Parameters()), time, isFinite) { Depth = level });
            }
            if (isChain || level < depth) {
                foreach ((string childName, Module child) in module.Children) {
                    List(child, name.Length is 0 ? childName : $"{name}.{childName}", isChain ? 0 : level + 1);
                }
            }
        }
    }

    /// <inheritdoc/>
    public override string ToString() {
        string[][] cells = [["Layer", "Type", "Output", "Weights", "ms"], .. Layers.Select(layer => (string[]) [
            new string(' ', 2 * layer.Depth) + (layer.Name.Length is 0 ? "model" : layer.Name), layer.Type, layer.OutputShape.Length > 0 ? $"[{string.Join(", ", layer.OutputShape)}]" : "",
            layer.Parameters.ToString("N0", CultureInfo.InvariantCulture), layer.OutputShape.Length > 0 ? layer.Time.TotalMilliseconds.ToString("F2", CultureInfo.InvariantCulture) : ""])];
        int[] widths = [.. Enumerable.Range(0, 5).Select(column => cells.Max(row => row[column].Length))];
        StringBuilder text = new();
        foreach (string[] row in cells) {
            text.AppendLine($"{row[0].PadRight(widths[0])}  {row[1].PadRight(widths[1])}  {row[2].PadRight(widths[2])}  {row[3].PadLeft(widths[3])}  {row[4].PadLeft(widths[4])}");
        }
        return text.Append(string.Create(CultureInfo.InvariantCulture, $"{ParameterCount:N0} weights, {TrainableCount:N0} trainable, {ByteCount / 1048576.0:F1} MB")).ToString();
    }

    private static long Count(IEnumerable<Parameter> parameters) => parameters.Sum(parameter => parameter.Shape.Aggregate(1L, (product, size) => product * size));
}

/// <summary>Short forms on models.</summary>
public static class ModuleReports {
    /// <summary>Lists the layers with their shapes, weights and times. Print the result to see the table.</summary>
    /// <param name="model">Model to look at.</param>
    /// <param name="sampleInput">Any input of the right shape.</param>
    /// <param name="depth">Levels of parts to list inside modules that are not simple chains.</param>
    /// <returns>The summary.</returns>
    public static ModelSummary Summary(this Module model, Tensor sampleInput, int depth = 1) => ModelSummary.Create(model, sampleInput, depth);

    /// <summary>Lists the layers of a model with named inputs. The table shows the first output of the model itself.</summary>
    /// <param name="model">Model to look at.</param>
    /// <param name="sampleInputs">Any inputs of the right shapes, by name.</param>
    /// <param name="depth">Levels of parts to list inside modules that are not simple chains.</param>
    /// <returns>The summary.</returns>
    public static ModelSummary Summary(this MultiModule model, IReadOnlyDictionary<string, Tensor> sampleInputs, int depth = 1) => ModelSummary.Create(model, sampleInputs, depth);
}

/// <summary>State of one weight tensor and its gradient.</summary>
/// <param name="Name">Name of the weight.</param>
/// <param name="WeightSize">Root mean square of the weights.</param>
/// <param name="GradientSize">Root mean square of the gradient. Values near 0 mean that the layer hardly learns.</param>
/// <param name="ZeroShare">Part of the gradient that is exactly 0. Close to 1 hints at dead units.</param>
/// <param name="IsFinite">False if the weights or the gradient hold infinite or undefined numbers.</param>
public sealed record GradientRow(string Name, float WeightSize, float GradientSize, float ZeroShare, bool IsFinite);

/// <summary>Helps to find out why a model does not learn. Call it between Backward and the update.</summary>
/// <remarks>Use it if the loss does not move or becomes NaN. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="GradientReport" /></example>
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
