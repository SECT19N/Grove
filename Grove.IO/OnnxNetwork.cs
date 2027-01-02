using Grove.Core;
using Buffer = Grove.Core.Buffer;

namespace Grove.IO;

/// <summary>The values that a network can use while it runs: its own, and those of the network around it.</summary>
/// <param name="outside">Values of the network around it, or null for the outermost one.</param>
/// <param name="loopLimit">Largest number of rounds of a loop.</param>
sealed class OnnxScope(OnnxScope? outside, int loopLimit) {
    /// <summary>Its own values by name.</summary>
    public Dictionary<string, OnnxValue> Values { get; } = [];

    /// <summary>Largest number of rounds of a loop.</summary>
    public int LoopLimit => loopLimit;

    /// <summary>Finds a value here or further outside.</summary>
    public OnnxValue? Find(string name) => Values.TryGetValue(name, out OnnxValue? value) ? value : outside?.Find(name);
}

/// <summary>What a file needs to become an <see cref="OnnxModel"/>, also for the networks inside its steps.</summary>
/// <param name="Version">Version of the operations.</param>
/// <param name="Problems">Collects what Grove cannot do.</param>
/// <param name="Averages">Names of the averages of batch norm. They are not learned by gradients.</param>
/// <param name="Scales">Names of the steps between rounded numbers, and of tables for positions. They are not learned either.</param>
/// <param name="AddWeight">Registers a weight.</param>
/// <param name="AddAverage">Registers a value that is saved but not trained.</param>
sealed record OnnxBuilder(int Version, List<string> Problems, HashSet<string> Averages, HashSet<string> Scales, Func<string, Tensor, Parameter> AddWeight, Func<string, Tensor, Buffer> AddAverage);

/// <summary>The steps of a network from a file. It can stand inside a step of another one, as in <c>If</c> and <c>Loop</c>, and then sees the values around it.</summary>
sealed class OnnxNetwork {
    /// <summary>A step, with what it calculates or, for conditions and loops, the networks inside.</summary>
    readonly record struct Entry(OnnxStep Step, OnnxOperation? Run, OnnxNetwork[] Inner);

    private readonly List<Entry> entries = [];
    private readonly Dictionary<string, OnnxValue> fixedValues = [];
    private readonly Dictionary<string, Parameter> weights = [];
    private readonly Dictionary<string, Buffer> averages = [];
    private readonly OnnxGraph graph;
    private readonly string[] outputNames;
    private readonly string[][] finished;

    /// <summary>Prepares the steps.</summary>
    /// <param name="graph">What the file says.</param>
    /// <param name="builder">What all networks of the file share.</param>
    /// <param name="prefix">Stands in front of the names of the weights, because two inner networks may use the same names.</param>
    public OnnxNetwork(OnnxGraph graph, OnnxBuilder builder, string prefix = "") {
        this.graph = graph;
        foreach (OnnxStep step in graph.Steps) {
            string name = step.Domain is "" ? step.Kind : $"{step.Domain}.{step.Kind}";
            try {
                if (OnnxFlow.Networks(step, builder.Version) is string[] settings) {
                    string start = step.Outputs.FirstOrDefault(output => output.Length > 0) ?? step.Kind;
                    entries.Add(new Entry(step, null, [.. settings.Select(setting => new OnnxNetwork((OnnxGraph) step.Settings[setting], builder, $"{prefix}{start}.{setting}."))]));
                } else {
                    entries.Add(new Entry(step, OnnxOperations.Find(step, builder.Version) ?? throw new NotSupportedException(name), []));
                }
            } catch (NotSupportedException error) {
                builder.Problems.Add(error.Message == name ? name : $"{name} with {error.Message}");
            }
        }
        foreach (OnnxConstant constant in graph.Constants) {
            if (constant.Reals is not float[] reals) {
                fixedValues[constant.Name] = constant.ToValue();
            } else if (builder.Averages.Contains(constant.Name)) {
                averages[constant.Name] = builder.AddAverage(prefix + constant.Name, Tensor.FromArray(reals, constant.Shape));
            } else if (reals.Length > 1 && !builder.Scales.Contains(constant.Name)) {
                weights[constant.Name] = builder.AddWeight(prefix + constant.Name, Tensor.FromArray(reals, constant.Shape));
            } else {
                fixedValues[constant.Name] = new OnnxValue(Tensor.FromArray(reals, constant.Shape));         // single numbers belong to the calculation, such as the 0.5 in GELU
            }
        }
        foreach (OnnxValue value in fixedValues.Values) {
            value.IsFixed = true;
        }
        outputNames = [.. graph.Outputs.Select(output => output.Name)];
        HashSet<string> known = [.. graph.Inputs.Select(input => input.Name), .. graph.Constants.Select(constant => constant.Name), .. graph.Steps.SelectMany(step => step.Outputs)];
        Outside = [.. entries.SelectMany(Uses).Concat(outputNames).Where(name => name.Length > 0 && !known.Contains(name)).Distinct()];
        finished = FindFinished();
        graph.Constants.Clear();                                    // the values have them now, and weights that are packed must not stay here a second time
    }

    /// <summary>Its inputs, in the order of the file.</summary>
    public IReadOnlyList<OnnxDescription> Inputs => graph.Inputs;

    /// <summary>Its outputs, in the order of the file.</summary>
    public IReadOnlyList<OnnxDescription> Outputs => graph.Outputs;

    /// <summary>Names of the values that it takes from the network around it.</summary>
    public IReadOnlyList<string> Outside { get; }

    /// <summary>Whether a step has networks inside.</summary>
    public bool HasInner => entries.Any(entry => entry.Inner.Length > 0);

    /// <summary>What a step needs: its inputs, and what the networks inside take from here.</summary>
    static IEnumerable<string> Uses(Entry entry) => entry.Step.Inputs.Concat(entry.Inner.SelectMany(inner => inner.Outside));

    /// <summary>For each step, the values that no later step needs, so that large networks do not keep everything in memory.</summary>
    private string[][] FindFinished() {
        HashSet<string> needed = [.. outputNames];
        string[][] result = new string[entries.Count][];
        for (int i = entries.Count - 1; i >= 0; i--) {
            result[i] = [.. Uses(entries[i]).Concat(entries[i].Step.Outputs).Where(name => name.Length > 0 && needed.Add(name))];
        }
        return result;
    }

    /// <summary>Runs all steps.</summary>
    /// <param name="inputs">Its inputs, in the order of the file.</param>
    /// <param name="outside">Values of the network around it, or null.</param>
    /// <param name="loopLimit">Largest number of rounds of a loop.</param>
    /// <returns>Its outputs, in the order of the file.</returns>
    public OnnxValue[] Run(IReadOnlyList<OnnxValue> inputs, OnnxScope? outside, int loopLimit) {
        if (inputs.Count != graph.Inputs.Count) {
            throw new InvalidDataException($"the network inside takes {graph.Inputs.Count} values and gets {inputs.Count}");
        }
        OnnxScope scope = new(outside, loopLimit);
        Dictionary<string, OnnxValue> values = scope.Values;
        foreach ((string name, OnnxValue value) in fixedValues) {
            values[name] = value;
        }
        foreach ((int i, OnnxValue input) in inputs.Index()) {
            values[graph.Inputs[i].Name] = input;
        }
        foreach ((string name, Parameter weight) in weights) {
            values[name] = new OnnxValue(weight.Value);
        }
        foreach ((string name, Buffer average) in averages) {
            values[name] = new OnnxValue(average.Value);
        }
        foreach ((int i, (OnnxStep step, OnnxOperation? run, OnnxNetwork[] inner)) in entries.Index()) {
            OnnxValue[] results;
            try {
                OnnxValue?[] given = [.. step.Inputs.Select(name => name.Length is 0 ? null : scope.Find(name) ?? throw new InvalidDataException($"nothing gives the value '{name}'"))];
                results = run?.Invoke(given) ?? OnnxFlow.Run(step, inner, given, scope);
            } catch (Exception error) when (error is ArgumentException or InvalidOperationException or NotSupportedException or InvalidDataException or IndexOutOfRangeException or OverflowException) {
                throw new InvalidOperationException($"The step {step.Kind} that gives '{step.Outputs.FirstOrDefault()}' does not work with these inputs: {error.Message}", error);
            }
            foreach ((string name, OnnxValue result) in step.Outputs.Zip(results)) {
                values[name] = result;
            }
            Array.ForEach(finished[i], name => values.Remove(name));
        }
        return [.. outputNames.Select(name => scope.Find(name) ?? throw new InvalidDataException($"No step gives the output '{name}'."))];
    }
}

/// <summary>Steps that have networks inside: conditions and loops.</summary>
static class OnnxFlow {
    /// <summary>Names of the settings that hold the networks of a step, or null if it is a usual step.</summary>
    public static string[]? Networks(OnnxStep step, int version) {
        if (step.Domain is not "" || step.Kind is not ("If" or "Loop" or "Scan")) {
            return null;
        }
        if (step.Kind is "Scan" && version < 9) {
            throw new NotSupportedException("the meaning it had before version 9");
        }
        string[] settings = step.Kind is "If" ? ["then_branch", "else_branch"] : ["body"];
        return Array.TrueForAll(settings, setting => step.Settings.GetValueOrDefault(setting) is OnnxGraph) ? settings : throw new NotSupportedException("no network inside");
    }

    /// <summary>Runs such a step.</summary>
    public static OnnxValue[] Run(OnnxStep step, OnnxNetwork[] inner, OnnxValue?[] inputs, OnnxScope scope) => step.Kind switch {
        "If" => inner[inputs[0]!.Single is not 0 ? 0 : 1].Run([], scope, scope.LoopLimit), "Loop" => Loop(inner[0], inputs, scope), _ => Scan(step, inner[0], inputs, scope)
    };

    /// <summary>Runs a network again and again. It hands values from one round to the next, and can collect others.</summary>
    static OnnxValue[] Loop(OnnxNetwork body, OnnxValue?[] inputs, OnnxScope scope) {
        long rounds = inputs.ElementAtOrDefault(0)?.Numbers.Single() ?? long.MaxValue;
        bool goesOn = inputs.ElementAtOrDefault(1) is not OnnxValue first || first.Single is not 0;
        OnnxValue[] state = [.. inputs.Skip(2).Select(value => value!)];
        List<OnnxValue>[] collected = Collections(body, state.Length + 1);
        for (long round = 0; round < rounds && goesOn; round++) {
            if (round == scope.LoopLimit) {
                throw new InvalidOperationException($"it was not finished after {round} rounds. If it needs more, set {nameof(OnnxModel.LoopLimit)}.");
            }
            OnnxValue[] results = body.Run([new OnnxValue([round], []), new OnnxValue([1], [], OnnxKind.Truth), .. state], scope, scope.LoopLimit);
            goesOn = results[0].Single is not 0;
            state = results[1..(state.Length + 1)];
            Collect(collected, results);
        }
        return [.. state, .. collected.Index().Select(own => Stack(own.Item, 0, body.Outputs[state.Length + 1 + own.Index]))];
    }

    /// <summary>Goes through one or several values part by part, and hands others from one round to the next.</summary>
    static OnnxValue[] Scan(OnnxStep step, OnnxNetwork body, OnnxValue?[] inputs, OnnxScope scope) {
        int parts = step.Whole("num_scan_inputs", 1), count = inputs.Length - parts;
        OnnxValue[] state = [.. inputs[..count].Select(value => value!)], sources = [.. inputs[count..].Select(value => value!)];
        List<OnnxValue>[] collected = Collections(body, count);
        int[] axes = [.. sources.Select((source, i) => Axis(step.Wholes("scan_input_axes")?[i] ?? 0, source.Rank))];
        bool[] turned = [.. sources.Select((_, i) => step.Wholes("scan_input_directions")?[i] is 1)];
        int rounds = sources[0].Shape[axes[0]];
        if (sources.Index().Any(source => source.Item.Shape[axes[source.Index]] != rounds)) {
            throw new ArgumentException("The values to go through do not have the same length.");
        }
        for (int round = 0; round < rounds; round++) {
            OnnxValue[] results = body.Run([.. state, .. sources.Select((source, i) => {
                int[] shape = source.Shape;
                return source.Pick(axes[i], [turned[i] ? rounds - 1 - round : round]).Reshape([.. shape[..axes[i]], .. shape[(axes[i] + 1)..]]);
            })], scope, scope.LoopLimit);
            state = results[..count];
            Collect(collected, results);
        }
        return [.. state, .. collected.Select((all, i) => {
            if (step.Wholes("scan_output_directions")?[i] is 1) {
                all.Reverse();
            }
            return Stack(all, step.Wholes("scan_output_axes")?[i] ?? 0, body.Outputs[count + i]);
        })];
    }

    static int Axis(int axis, int rank) => axis < 0 ? axis + rank : axis;

    static List<OnnxValue>[] Collections(OnnxNetwork body, int before)
        => body.Outputs.Count >= before ? [.. body.Outputs.Skip(before).Select(_ => new List<OnnxValue>())] : throw new InvalidDataException("the network inside gives too few values");

    /// <summary>The collected values are the last ones of each round.</summary>
    static void Collect(List<OnnxValue>[] collected, OnnxValue[] results) {
        for (int i = 0; i < collected.Length; i++) {
            collected[i].Add(results[results.Length - collected.Length + i]);
        }
    }

    /// <summary>Puts the values of all rounds together along a new dimension. Without rounds, only the file can tell the other sizes.</summary>
    static OnnxValue Stack(List<OnnxValue> rounds, int axis, OnnxDescription description) {
        if (rounds.Count is 0) {
            int[] own = [.. (description.Shape ?? []).Select(size => size ?? 0)];
            axis = Axis(axis, own.Length + 1);
            int[] shape = [.. own[..axis], 0, .. own[axis..]];
            return description.Kind is OnnxKind.Real ? new OnnxValue(Tensor.Zeros(shape)) : new OnnxValue([], shape, description.Kind) { Type = description.Type };
        }
        int[] part = rounds[0].Shape;
        axis = Axis(axis, part.Length + 1);
        if (rounds.Exists(value => !value.Shape.AsSpan().SequenceEqual(part))) {
            throw new ArgumentException("The collected values do not have the same shape in every round.");
        }
        return OnnxOperations.Join([.. rounds.Select(value => value.Reshape([.. part[..axis], 1, .. part[axis..]]))], axis);
    }
}
