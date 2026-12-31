using Grove.Core;
using Grove.Nn;

namespace Grove.IO;

/// <summary>An input or output of an <see cref="OnnxModel"/>.</summary>
/// <param name="Name">Its name.</param>
/// <param name="Shape">Its sizes. Null stands for one that can vary. Empty if the file does not say.</param>
/// <param name="IsWhole">Whether it holds whole numbers, such as token ids.</param>
public sealed record OnnxSlot(string Name, IReadOnlyList<int?> Shape, bool IsWhole);

/// <summary>A network from an ONNX file. It runs step by step as the file says.</summary>
/// <remarks>
/// <para>Use it to run or train networks from PyTorch and other programs in Grove. <see cref="Onnx.Load"/> makes one.</para>
/// <para>Its weights can be trained like any others. Dropout and changing averages of batch norm are not part of it: it always calculates as for predictions. Save it with <see cref="Onnx"/>, not with <see cref="ModelFile"/>. More in the <see href="https://sect19n.github.io/Grove/guides/other-programs.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="OnnxLoad" /></example>
public sealed class OnnxModel : MultiModule {
    private readonly OnnxNetwork network;
    private readonly string[] outputNames;

    internal OnnxModel(OnnxReader file, string source) {
        OnnxGraph graph = file.Graph;
        if (graph.Inputs.Count is 0) {
            throw new NotSupportedException($"{source} has no inputs, so it always gives the same.");
        }
        List<string> problems = [];
        HashSet<string> averages = [.. graph.AllSteps.Where(step => step.Kind is "BatchNormalization").SelectMany(step => step.Inputs[3..5])];
        HashSet<string> scales = [.. graph.AllSteps.Where(step => step.Kind is "QuantizeLinear" or "DequantizeLinear").Select(step => step.Inputs[1])];
        network = new OnnxNetwork(graph, new OnnxBuilder(file.OperationSet, problems, averages, scales, (name, value) => AddParameter(name, value), AddBuffer));
        if (problems.Count > 0) {
            throw new NotSupportedException($"{source} has steps that Grove cannot do yet: {string.Join(", ", problems.Distinct().Order(StringComparer.Ordinal))}.");
        }
        Inputs = [.. graph.Inputs.Select(Describe)];
        Outputs = [.. graph.Outputs.Select(Describe)];
        outputNames = [.. graph.Outputs.Select(output => output.Name)];
        SetTraining(false);

        static OnnxSlot Describe(OnnxDescription slot) => new(slot.Name, slot.Shape ?? [], slot.Kind is not OnnxKind.Real);
    }

    /// <summary>Largest number of rounds of a loop in the network. A loop that is not finished by then ends with an error, so that a wrong file or input cannot keep the program busy forever.</summary>
    public int LoopLimit { get; set; } = 10_000;

    /// <summary>Whether the network has conditions or loops, so that its steps depend on the input.</summary>
    internal bool HasInnerNetworks => network.HasInner;

    /// <summary>What the network needs.</summary>
    public IReadOnlyList<OnnxSlot> Inputs { get; }

    /// <summary>What the network gives.</summary>
    public IReadOnlyList<OnnxSlot> Outputs { get; }

    /// <summary>Turns a network with one input into a usual module, for example to train it or to use it inside another network.</summary>
    /// <param name="output">Name of the output to use, or null for the first one.</param>
    /// <returns>A module with the same weights.</returns>
    public Module AsModule(string? output = null) => Inputs.Count is 1 ? new OnnxSingle(this, Inputs[0].Name, output is null ? outputNames[0] : outputNames.Contains(output) ? output : throw new ArgumentException($"There is no output '{output}'. There is: {string.Join(", ", outputNames)}.", nameof(output)))
        : throw new InvalidOperationException($"The network has {Inputs.Count} inputs, so it needs a dictionary: {string.Join(", ", Inputs.Select(input => input.Name))}.");

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
        if (inputs.Keys.FirstOrDefault(name => Inputs.All(input => input.Name != name)) is string unknown) {
            throw new ArgumentException($"The network has no input '{unknown}'. It has: {string.Join(", ", Inputs.Select(input => input.Name))}.", nameof(inputs));
        }
        OnnxValue[] given = [.. network.Inputs.Select(slot => new OnnxValue(inputs.TryGetValue(slot.Name, out Tensor? input) ? input : throw new ArgumentException($"The input '{slot.Name}' is missing.", nameof(inputs)), slot.Kind) { Type = slot.Type })];
        return outputNames.Zip(network.Run(given, null, LoopLimit)).ToDictionary(output => output.First, output => output.Second.Tensor);
    }
}

/// <summary>An <see cref="OnnxModel"/> with one input and one output.</summary>
sealed class OnnxSingle : Module {
    private readonly OnnxModel network;
    private readonly string input, output;

    public OnnxSingle(OnnxModel network, string input, string output) {
        (this.network, this.input, this.output) = (AddChild(network, "network"), input, output);
        SetTraining(false);
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor sample) => network.Forward(new Dictionary<string, Tensor> { [input] = sample })[output];
}
