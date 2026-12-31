using Grove.Core;
using Grove.Nn;
using Buffer = Grove.Core.Buffer;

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
    private readonly List<(OnnxStep Step, OnnxOperation Run)> steps = [];
    private readonly Dictionary<string, OnnxValue> fixedValues = [];
    private readonly Dictionary<string, Parameter> weights = [];
    private readonly Dictionary<string, Buffer> averages = [];
    private readonly Dictionary<string, (OnnxKind Kind, int Type)> inputKinds;
    private readonly string[] outputNames;
    private readonly string[][] finished;

    internal OnnxModel(OnnxReader file, string source) {
        if (file.Inputs.Count is 0) {
            throw new NotSupportedException($"{source} has no inputs, so it always gives the same.");
        }
        List<string> problems = [];
        foreach (OnnxStep step in file.Steps) {
            string name = step.Domain is "" ? step.Kind : $"{step.Domain}.{step.Kind}";
            try {
                steps.Add((step, OnnxOperations.Find(step, file.OperationSet) ?? throw new NotSupportedException(name)));
            } catch (NotSupportedException error) {
                problems.Add(error.Message == name ? name : $"{name} with {error.Message}");
            }
        }
        if (problems.Count > 0) {
            throw new NotSupportedException($"{source} has steps that Grove cannot do yet: {string.Join(", ", problems.Distinct().Order(StringComparer.Ordinal))}.");
        }
        // The averages of batch norm are not learned by gradients.
        HashSet<string> averageNames = [.. file.Steps.Where(step => step.Kind is "BatchNormalization").SelectMany(step => step.Inputs[3..5])];
        // Neither are the steps between rounded numbers.
        HashSet<string> scaleNames = [.. file.Steps.Where(step => step.Kind is "QuantizeLinear" or "DequantizeLinear").Select(step => step.Inputs[1])];
        foreach (OnnxConstant constant in file.Constants) {
            if (constant.Reals is not float[] reals) {
                fixedValues[constant.Name] = constant.ToValue();
            } else if (averageNames.Contains(constant.Name)) {
                averages[constant.Name] = AddBuffer(constant.Name, Tensor.FromArray(reals, constant.Shape));
            } else if (reals.Length > 1 && !scaleNames.Contains(constant.Name)) {
                weights[constant.Name] = AddParameter(constant.Name, Tensor.FromArray(reals, constant.Shape));
            } else {
                fixedValues[constant.Name] = new OnnxValue(Tensor.FromArray(reals, constant.Shape));         // single numbers belong to the calculation, such as the 0.5 in GELU
            }
        }
        foreach (OnnxValue value in fixedValues.Values) {
            value.IsFixed = true;
        }
        Inputs = [.. file.Inputs.Select(Describe)];
        Outputs = [.. file.Outputs.Select(Describe)];
        inputKinds = file.Inputs.ToDictionary(input => input.Name, input => (input.Kind, input.Type));
        outputNames = [.. file.Outputs.Select(output => output.Name)];
        finished = FindFinished();
        SetTraining(false);

        static OnnxSlot Describe(OnnxDescription slot) => new(slot.Name, slot.Shape ?? [], slot.Kind is not OnnxKind.Real);
    }

    /// <summary>What the network needs.</summary>
    public IReadOnlyList<OnnxSlot> Inputs { get; }

    /// <summary>What the network gives.</summary>
    public IReadOnlyList<OnnxSlot> Outputs { get; }

    /// <summary>Turns a network with one input into a usual module, for example to train it or to use it inside another network.</summary>
    /// <param name="output">Name of the output to use, or null for the first one.</param>
    /// <returns>A module with the same weights.</returns>
    public Module AsModule(string? output = null) => Inputs.Count is 1 ? new OnnxSingle(this, Inputs[0].Name, output is null ? outputNames[0] : outputNames.Contains(output) ? output : throw new ArgumentException($"There is no output '{output}'. There is: {string.Join(", ", outputNames)}.", nameof(output)))
        : throw new InvalidOperationException($"The network has {Inputs.Count} inputs, so it needs a dictionary: {string.Join(", ", Inputs.Select(input => input.Name))}.");

    /// <summary>For each step, the values that no later step needs, so that large networks do not keep everything in memory.</summary>
    private string[][] FindFinished() {
        HashSet<string> needed = [.. outputNames];
        string[][] result = new string[steps.Count][];
        for (int i = steps.Count - 1; i >= 0; i--) {
            result[i] = [.. steps[i].Step.Inputs.Concat(steps[i].Step.Outputs).Where(name => name.Length > 0 && needed.Add(name))];
        }
        return result;
    }

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
        if (inputs.Keys.FirstOrDefault(name => !inputKinds.ContainsKey(name)) is string unknown) {
            throw new ArgumentException($"The network has no input '{unknown}'. It has: {string.Join(", ", inputKinds.Keys)}.", nameof(inputs));
        }
        Dictionary<string, OnnxValue> values = new(fixedValues);
        foreach ((string name, (OnnxKind kind, int type)) in inputKinds) {
            values[name] = new OnnxValue(inputs.TryGetValue(name, out Tensor? input) ? input : throw new ArgumentException($"The input '{name}' is missing.", nameof(inputs)), kind) { Type = type };
        }
        foreach ((string name, Parameter weight) in weights) {
            values[name] = new OnnxValue(weight.Value);
        }
        foreach ((string name, Buffer average) in averages) {
            values[name] = new OnnxValue(average.Value);
        }
        foreach ((int i, (OnnxStep step, OnnxOperation run)) in steps.Index()) {
            OnnxValue[] results;
            try {
                results = run([.. step.Inputs.Select(name => name.Length is 0 ? null : values.TryGetValue(name, out OnnxValue? value) ? value : throw new InvalidDataException($"nothing gives the value '{name}'"))]);
            } catch (Exception error) when (error is ArgumentException or InvalidOperationException or NotSupportedException or InvalidDataException or IndexOutOfRangeException or OverflowException) {
                throw new InvalidOperationException($"The step {step.Kind} that gives '{step.Outputs.FirstOrDefault()}' does not work with these inputs: {error.Message}", error);
            }
            foreach ((string name, OnnxValue result) in step.Outputs.Zip(results)) {
                values[name] = result;
            }
            Array.ForEach(finished[i], name => values.Remove(name));
        }
        return outputNames.ToDictionary(name => name, name => values.TryGetValue(name, out OnnxValue? value) ? value.Tensor : throw new InvalidDataException($"No step gives the output '{name}'."));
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
