using System.Runtime.InteropServices;
using System.Text;
using Grove.Core;
using Grove.Nn;

namespace Grove.IO;

/// <summary>What <see cref="Onnx"/> wrote.</summary>
/// <param name="Operations">Number of steps in the file.</param>
/// <param name="AnyBatchSize">True if the file works for any number of samples at once. Otherwise it only takes as many as the example had.</param>
/// <param name="Reason">Why the batch size is fixed, or empty.</param>
public sealed record OnnxFile(int Operations, bool AnyBatchSize, string Reason = "");

/// <summary>Saves networks in the ONNX format, so that other programs can run them, such as ONNX Runtime and OpenVINO, and loads networks that other programs saved.</summary>
/// <remarks>
/// <para>Use it to run a finished network where Grove is not available, or faster than Grove can, and to bring a network from PyTorch and others to Grove.</para>
/// <para>The network runs twice with an example, and every calculation with the input is written down. So this also works for networks of your own, but decisions that depend on the values of the input are not part of the file. More in the <see href="https://sect19n.github.io/Grove/guides/other-programs.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="Onnx" /></example>
public static class Onnx {
    /// <summary>Version of the ONNX operations used here.</summary>
    const int OperationSet = 17;

    const int FormatVersion = 8;

    /// <summary>The first version with numbers of 4 bits.</summary>
    const int FormatVersionForHalves = 10;

    /// <summary>Name for the operations of ONNX Runtime, which are not part of the standard.</summary>
    const string RuntimeDomain = "com.microsoft";

    /// <summary>Loads a network from an ONNX file. Unlike a file of <see cref="ModelFile"/>, it needs no matching classes.</summary>
    /// <param name="path">File to read. If its weights are in a second file, that must be in the same folder.</param>
    /// <returns>The network, with the names of the file for its inputs, outputs and weights.</returns>
    /// <exception cref="NotSupportedException">The file has steps that Grove cannot do. All of them are named.</exception>
    /// <exception cref="InvalidDataException">The file is damaged, or it is something else.</exception>
    public static OnnxModel Load(string path) => new(OnnxReader.Read(path), path);

    /// <summary>Saves a network with one input and one output, called "input" and "output".</summary>
    /// <param name="path">File to write.</param>
    /// <param name="model">A trained network. It is saved as it is used for predictions.</param>
    /// <param name="sample">An example input with a batch dimension. All its other sizes stay fixed in the file.</param>
    /// <param name="wholeNumbers">True if the input holds token or category numbers. The file then takes 64-bit integers.</param>
    /// <returns>What was written.</returns>
    public static OnnxFile Save(string path, Module model, Tensor sample, bool wholeNumbers = false)
        => Save(path, model, new Dictionary<string, Tensor> { ["input"] = sample }, wholeNumbers ? ["input"] : [], inputs => new Dictionary<string, Tensor> { ["output"] = model.Forward(inputs["input"]) });

    /// <summary>Saves a network with several named inputs and outputs. They keep their names.</summary>
    /// <param name="path">File to write.</param>
    /// <param name="model">A trained network.</param>
    /// <param name="samples">An example for each input, all with the same batch size.</param>
    /// <param name="wholeNumbers">Names of the inputs that hold token or category numbers, or null for none.</param>
    /// <returns>What was written.</returns>
    public static OnnxFile Save(string path, MultiModule model, IReadOnlyDictionary<string, Tensor> samples, IReadOnlyCollection<string>? wholeNumbers = null)
        => Save(path, model, samples, wholeNumbers ?? [], model.Forward);

    static OnnxFile Save(string path, Module model, IReadOnlyDictionary<string, Tensor> samples, IReadOnlyCollection<string> wholeNumbers, Func<IReadOnlyDictionary<string, Tensor>, IReadOnlyDictionary<string, Tensor>> run) {
        if (samples.Values.Any(sample => sample.Rank is 0 || sample.Size(0) is 0 || sample.Size(0) != samples.Values.First().Size(0))) {
            throw new ArgumentException("Every example needs a batch dimension at the front, all of the same size and not empty.", nameof(samples));
        }
        if (model.Parameters().Any(parameter => parameter.Packed is not (null or { Type: NumberType.Int4 }))) {
            throw new NotSupportedException("The network has weights in a small number type other than Int4. Call Quantize(NumberType.Float32) or Quantize(NumberType.Int4) first.");
        }
        if (All(model).Any(module => module is OnnxModel { HasInnerNetworks: true })) {
            throw new NotSupportedException("The network came from a file with conditions or loops. Only the way that the example takes could be saved, which would be wrong for other inputs.");
        }
        List<(Module Module, bool Mode)> modes = [.. All(model).Select(module => (module, module.IsTraining))];
        model.SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            run(samples);                                       // creates weights that do not exist yet
            Trace first = Trace.Of(samples, run);
            // A second run with other numbers and one more sample shows what depends on the input.
            Graph graph = new(first, Trace.Of(Changed(samples, 1), run), model, wholeNumbers);
            string reason = "";
            if (!graph.TryBuild(out string problem)) {
                reason = problem;
                graph = new Graph(first, Trace.Of(Changed(samples, 0), run), model, wholeNumbers);
                if (!graph.TryBuild(out problem)) {
                    throw new NotSupportedException($"This network cannot be saved as ONNX: {problem}");
                }
            }
            graph.Write(path);
            return new OnnxFile(graph.Operations, graph.AnyBatchSize, reason);
        } finally {
            // Setting a mode also sets it for everything inside, so the outer modules go first.
            foreach ((Module module, bool mode) in modes) {
                module.SetTraining(mode);
            }
        }
    }

    /// <summary>A module and everything inside, outer ones first.</summary>
    static IEnumerable<Module> All(Module module) => [module, .. module.Children.SelectMany(child => All(child.Value))];

    /// <summary>Makes other inputs: the same numbers in another order, so that token numbers stay valid. Other numbers are also halved, which exposes more networks that decide by the size of a value.</summary>
    static Dictionary<string, Tensor> Changed(IReadOnlyDictionary<string, Tensor> samples, int moreSamples) {
        Dictionary<string, Tensor> changed = [];
        foreach ((string name, Tensor sample) in samples) {
            float[] values = sample.ToArray();
            if (Array.TrueForAll(values, value => value == values[0])) {
                values = [.. values.Select((_, i) => (float) (i % 2))];
            } else {
                int moved = Enumerable.Range(1, values.Length - 1).First(shift => Enumerable.Range(0, values.Length).Any(i => values[i] != values[(i + shift) % values.Length]));
                values = [.. values.Select((_, i) => values[(values.Length - 1 - i + moved) % values.Length])];
                if (values.AsSpan().SequenceEqual(sample.ToArray())) {
                    values = [.. values[1..], values[0]];
                }
            }
            if (!Array.TrueForAll(values, float.IsInteger)) {
                values = Array.ConvertAll(values, value => value / 2);
            }
            int row = values.Length / sample.Size(0);
            changed[name] = Tensor.FromArray([.. values, .. values[..(row * moreSamples)]], [sample.Size(0) + moreSamples, .. sample.Shape[1..]]);
        }
        return changed;
    }

    /// <summary>One run of the network.</summary>
    sealed record Trace(IReadOnlyDictionary<string, Tensor> Inputs, IReadOnlyDictionary<string, Tensor> Outputs, List<TracedOperation> Operations) {
        public int Batch => Inputs.Values.First().Size(0);

        public static Trace Of(IReadOnlyDictionary<string, Tensor> inputs, Func<IReadOnlyDictionary<string, Tensor>, IReadOnlyDictionary<string, Tensor>> run) {
            // New objects, so that nothing kept from an earlier run is taken for an input.
            Dictionary<string, Tensor> own = inputs.ToDictionary(entry => entry.Key, entry => entry.Value.Detach());
            IReadOnlyDictionary<string, Tensor> outputs = null!;
            List<TracedOperation> operations = OperationTrace.Of(() => outputs = run(own));
            return new Trace(own, outputs, operations);
        }
    }

    /// <summary>Turns two runs of a network into the steps of a file.</summary>
    sealed class Graph {
        private readonly Trace first, second;
        private readonly IReadOnlyCollection<string> wholeNumbers;
        private readonly Dictionary<Tensor, string> names = new(ReferenceEqualityComparer.Instance), constants = new(ReferenceEqualityComparer.Instance);
        private readonly HashSet<Tensor> secondNames = new(ReferenceEqualityComparer.Instance);
        private readonly Dictionary<Tensor, string> weightNames = new(ReferenceEqualityComparer.Instance);
        private readonly Dictionary<PackedWeights, string> packedNames = new(ReferenceEqualityComparer.Instance);
        private readonly Dictionary<PackedWeights, (string Codes, string Scales)> blockNames = new(ReferenceEqualityComparer.Instance), tableNames = new(ReferenceEqualityComparer.Instance);
        private readonly Dictionary<string, string> lists = [];
        private readonly HashSet<string> usedNames = [];
        private readonly List<Message> nodes = [], stored = [];
        private int count;
        private bool usesRuntime;

        public Graph(Trace first, Trace second, Module model, IReadOnlyCollection<string> wholeNumbers) {
            (this.first, this.second, this.wholeNumbers) = (first, second, wholeNumbers);
            foreach ((string name, Parameter weight) in model.NamedParameters()) {
                if (weight.Packed is PackedWeights packed) {
                    packedNames.TryAdd(packed, name);
                } else {
                    weightNames.TryAdd(weight.Value, name);
                }
            }
        }

        public bool AnyBatchSize => first.Batch != second.Batch;

        public int Operations => nodes.Count;

        /// <summary>Compares both runs and creates the steps.</summary>
        /// <param name="problem">What does not work.</param>
        /// <returns>False if the network cannot be saved this way.</returns>
        public bool TryBuild(out string problem) {
            problem = "";
            usedNames.UnionWith(first.Inputs.Keys);
            usedNames.UnionWith(first.Outputs.Keys);
            foreach ((string name, Tensor input) in first.Inputs) {
                names[input] = wholeNumbers.Contains(name) ? Node("Cast", [name], ("to", 1)) : name;
                secondNames.Add(second.Inputs[name]);
            }
            // Only steps that depend on the input belong into the file. Everything else is a fixed number by now.
            List<TracedOperation> own = [.. first.Operations.Where(operation => Follow(operation, names.ContainsKey, result => names[result] = ""))];
            List<TracedOperation> other = [.. second.Operations.Where(operation => Follow(operation, secondNames.Contains, result => secondNames.Add(result)))];
            if (!own.Select(operation => operation.Name).SequenceEqual(other.Select(operation => operation.Name))) {
                problem = "its steps depend on the values or on the number of the inputs.";
                return false;
            }
            try {
                foreach ((TracedOperation operation, TracedOperation twin) in own.Zip(other)) {
                    names[operation.Result] = Write(operation, twin);
                }
                foreach ((string name, Tensor output) in first.Outputs) {
                    if (!names.TryGetValue(output, out string? source)) {
                        problem = $"the output '{name}' does not depend on the input, or it comes from an operation that is not supported.";
                        return false;
                    }
                    nodes.Add(NodeMessage("Identity", [source], name, []));
                }
            } catch (NotSupportedException error) {
                problem = error.Message;
                return false;
            }
            return true;

            static bool Follow(TracedOperation operation, Func<Tensor, bool> isKnown, Action<Tensor> learn) {
                if (!operation.Inputs.Any(isKnown)) {
                    return false;
                }
                learn(operation.Result);
                return true;
            }
        }

        public void Write(string path) {
            Message graph = new();
            nodes.ForEach(node => graph.Add(1, node));
            graph.Add(2, "Grove");
            stored.ForEach(tensor => graph.Add(5, tensor));
            foreach ((string name, Tensor input) in first.Inputs) {
                graph.Add(11, Description(name, input, second.Inputs[name], wholeNumbers.Contains(name) ? 7 : 1));
            }
            foreach ((string name, Tensor output) in first.Outputs) {
                graph.Add(12, Description(name, output, second.Outputs[name], 1));
            }
            Message model = new();
            model.Add(1, usesRuntime ? FormatVersionForHalves : FormatVersion);
            model.Add(2, "Grove");
            model.Add(7, graph);
            model.Add(8, new Message().Add(1, "").Add(2, OperationSet));
            if (usesRuntime) {
                model.Add(8, new Message().Add(1, RuntimeDomain).Add(2, 1));
            }
            if (model.Length > int.MaxValue) {
                throw new NotSupportedException("The network is larger than 2 GB, which one ONNX file cannot hold.");
            }
            string part = path + ".part";
            using (FileStream file = File.Create(part)) {
                model.CopyTo(file);
            }
            File.Move(part, path, overwrite: true);
        }

        /// <summary>Name, type and shape of an input or output.</summary>
        private Message Description(string name, Tensor tensor, Tensor twin, int type) {
            Message shape = new();
            for (int dim = 0; dim < tensor.Rank; dim++) {
                shape.Add(1, tensor.Size(dim) == twin.Size(dim) ? new Message().Add(1, tensor.Size(dim)) : new Message().Add(2, tensor.Size(dim) == first.Batch ? "batch" : $"{name}_{dim}"));
            }
            return new Message().Add(1, name).Add(2, new Message().Add(1, new Message().Add(1, type).Add(2, shape)));
        }

        /// <summary>Writes one step, or several if ONNX has no single one for it.</summary>
        private string Write(TracedOperation operation, TracedOperation twin) {
            int[] numbers = operation.Numbers, others = twin.Numbers;
            string Input(int index) => NameOf(operation.Inputs[index], twin.Inputs[index], operation.Name);
            bool isFlat = operation.Inputs[0].Rank is 3;
            if (operation.Name is not ("Reshape" or "Expand") && !numbers.AsSpan().SequenceEqual(others)) {
                throw new NotSupportedException($"the settings of '{operation.Name}' depend on the input.");
            }
            switch (operation.Name) {
                case "Add" or "Sub" or "Mul" or "Div" or "Max" or "Min" or "Pow" or "MatMul":
                    return Node(operation.Name, [Input(0), Input(1)]);
                case "Exp" or "Log" or "Sqrt" or "Abs" or "Sign" or "Sin" or "Cos" or "Tan" or "Tanh" or "Sigmoid" or "Erf" or "Floor" or "Ceil" or "Round" or "Softplus" or "Identity":
                    return Node(operation.Name, [Input(0)]);
                case "Log1p":
                    return Node("Log", [Node("Add", [Input(0), Number(1)])]);
                case "Expm1":
                    return Node("Sub", [Node("Exp", [Input(0)]), Number(1)]);
                case "Clip": {
                    float low = operation.Inputs[1].Item(), high = operation.Inputs[2].Item();
                    return low is 0 && float.IsPositiveInfinity(high) ? Node("Relu", [Input(0)])
                        : Node("Clip", [Input(0), float.IsNegativeInfinity(low) ? "" : Number(low), .. float.IsPositiveInfinity(high) ? Array.Empty<string>() : [Number(high)]]);
                }
                case "Greater" or "GreaterOrEqual" or "Equal":
                    return Node("Cast", [Node(operation.Name, [Input(0), Input(1)])], ("to", 1));
                case "Where":
                    return Node("Where", [Node("Cast", [Input(0)], ("to", 9)), Input(1), Input(2)]);
                case "ReduceSum":
                    return Node("ReduceSum", [Input(0), List(numbers[0])], ("keepdims", numbers[1]));
                case "Softmax" or "LogSoftmax":
                    return Node(operation.Name, [Input(0)], ("axis", -1));
                case "SumAll":
                    return Node("ReduceSum", [Input(0)], ("keepdims", 0));
                case "ReduceMax" or "ReduceMin" or "ReduceProd":
                    return Node(operation.Name, [Input(0)], ("axes", new[] { numbers[0] }), ("keepdims", numbers[1]));
                case "ArgMax" or "ArgMin":
                    return Node("Cast", [Node(operation.Name, [Input(0)], ("axis", numbers[0]), ("keepdims", numbers[1]))], ("to", 1));
                case "SortOrder": {
                    // ONNX sorts by taking the largest or smallest of all values. Its second result says where they were.
                    int size = operation.Inputs[0].Size(numbers[0]);
                    if (size != twin.Inputs[0].Size(numbers[0])) {
                        throw new NotSupportedException("sorting along the number of samples is not supported.");
                    }
                    string sorted = Unique("sorted"), places = Unique("places");
                    nodes.Add(NodeMessage("TopK", [Input(0), List(size)], sorted, [("axis", numbers[0]), ("largest", numbers[1])], places));
                    return Node("Cast", [places], ("to", 1));
                }
                case "Reshape":
                    return Node("Reshape", [Input(0), Sizes(numbers, others)]);
                case "Expand":
                    return Node("Expand", [Input(0), Sizes(numbers, others)]);
                case "Transpose":
                    return Node("Transpose", [Input(0)], ("perm", numbers));
                case "Slice":
                    return Node("Slice", [Input(0), List(numbers[1]), List(numbers[2]), List(numbers[0])]);
                case "Concat":
                    // Empty parts, such as a padding of 0, are allowed here but not everywhere.
                    return Node("Concat", [.. Enumerable.Range(0, operation.Inputs.Length).Where(index => operation.Inputs[index].Size(numbers[0]) > 0).Select(Input)], ("axis", numbers[0]));
                case "Gather" or "GatherElements":
                    return Node(operation.Name, [Input(0), names.ContainsKey(operation.Inputs[1]) ? Node("Cast", [Input(1)], ("to", 7)) : Indices(operation.Inputs[1], twin.Inputs[1])], ("axis", numbers[0]));
                case "CumSum":
                    return Node("CumSum", [Input(0), List(numbers[0])]);
                case "MultiplyRows":
                    return Node("MatMul", [Input(0), names.ContainsKey(operation.Inputs[1]) ? Node("Transpose", [Input(1)], ("perm", new[] { 1, 0 })) : Turned(operation.Inputs[1], twin.Inputs[1])]);
                case "MultiplyPacked" or "LookupPacked" when operation.Weights is not { Type: NumberType.Int4 } || operation.Weights != twin.Weights:
                    throw new NotSupportedException("weights in a small number type other than Int4.");
                case "MultiplyPacked":
                    return MultiplyBlocks(Input(0), operation.Weights!);
                case "LookupPacked":
                    return GatherBlocks(Node("Cast", [Input(0)], ("to", 7)), operation.Weights!);
                case "Conv" or "ConvTranspose":
                    return Node(operation.Name, [Input(0), Input(1)], ("strides", PerSide(0, 1)), ("pads", PerSide(2, 2)), ("dilations", PerSide(4, 1)), ("group", numbers[6]));
                case "MaxPool":
                    return Node("MaxPool", [Input(0)], ("kernel_shape", PerSide(0, 1)), ("strides", PerSide(2, 1)), ("pads", PerSide(4, 2)), ("dilations", PerSide(6, 1)));
                default:
                    throw new NotSupportedException($"the operation '{operation.Name}' is not supported.");
            }

            // The numbers for height and width, or only that for the width.
            int[] PerSide(int place, int times) => [.. Enumerable.Repeat(isFlat ? new[] { numbers[place + 1] } : [numbers[place], numbers[place + 1]], times).SelectMany(sides => sides)];
        }

        const int Block = 32;

        /// <summary>A product with 4-bit weights. ONNX Runtime wants the blocks along the inputs. Where Grove has them along the outputs, the weights are rounded again.</summary>
        private string MultiplyBlocks(string input, PackedWeights weights) {
            int outputs = weights.OutputsLast ? weights.Shape[1] : weights.Shape[0], inputs = weights.OutputsLast ? weights.Shape[0] : weights.Shape[1], blocks = (inputs + Block - 1) / Block;
            if (!blockNames.TryGetValue(weights, out (string Codes, string Scales) names)) {
                PackedWeights turned = weights.OutputsLast ? PackedWeights.Pack(weights.Unpack().T, NumberType.Int4) : weights;
                byte[] rows = turned.ToBytes(), filled = new byte[outputs * blocks * Block / 2];
                int length = (inputs + 1) / 2;
                for (int row = 0; row < outputs; row++) {
                    rows.AsSpan(row * length, length).CopyTo(filled.AsSpan(row * blocks * Block / 2));
                }
                string name = packedNames.GetValueOrDefault(weights) ?? "weights";
                blockNames[weights] = names = (Store($"{name}.codes", [outputs, blocks, Block / 2], filled, OnnxReader.UnsignedByte), Store($"{name}.scales", [outputs, blocks], turned.Scales));
            }
            // Without accuracy_level, ONNX Runtime does not round the inputs to 8 bits, which would change the results of language models visibly.
            return RuntimeNode("MatMulNBits", [input, names.Codes, names.Scales], ("K", inputs), ("N", outputs), ("bits", 4), ("block_size", Block));
        }

        /// <summary>Takes rows of 4-bit weights, such as the vectors of tokens. Here the blocks are the same as in Grove.</summary>
        private string GatherBlocks(string index, PackedWeights weights) {
            int rows = weights.Shape[0], columns = weights.Shape[1], length = (columns + 1) / 2, blocks = (columns + Block - 1) / Block;
            if (!tableNames.TryGetValue(weights, out (string Codes, string Scales) names)) {
                byte[] codes = weights.ToBytes();
                if (columns % 2 is not 0) {
                    // In the file, a row can begin in the middle of a byte.
                    byte[] source = codes;
                    codes = new byte[(rows * columns + 1) / 2];
                    for (int i = 0; i < rows * columns; i++) {
                        codes[i / 2] |= (byte) ((source[i / columns * length + i % columns / 2] >> 4 * (i % columns % 2) & 15) << 4 * (i % 2));
                    }
                }
                string name = packedNames.GetValueOrDefault(weights) ?? "table";
                tableNames[weights] = names = (Store($"{name}.table", [rows, columns], codes, OnnxReader.UnsignedHalf), Store($"{name}.tableScales", [rows, blocks], weights.Scales));
            }
            string zeros = Once($"table zeros {rows} {blocks}", () => {
                byte[] eights = new byte[(rows * blocks + 1) / 2];
                Array.Fill(eights, (byte) 0x88);
                return Store("zeros", [rows, blocks], eights, OnnxReader.UnsignedHalf);
            });
            return RuntimeNode("GatherBlockQuantized", [names.Codes, index, names.Scales, zeros], ("bits", 4), ("block_size", Block), ("gather_axis", 0), ("quantize_axis", 1));
        }

        private string RuntimeNode(string kind, string[] inputs, params ReadOnlySpan<(string Name, object Value)> settings) {
            usesRuntime = true;
            string output = Unique($"{kind}_{++count}");
            nodes.Add(NodeMessage(kind, inputs, output, settings).Add(7, RuntimeDomain));
            return output;
        }

        /// <summary>Name of a value: a result of an earlier step, or a fixed tensor.</summary>
        private string NameOf(Tensor tensor, Tensor twin, string user) {
            if (names.TryGetValue(tensor, out string? name)) {
                return secondNames.Contains(twin) ? name : throw Unclear(user);
            }
            if (constants.TryGetValue(tensor, out name)) {
                return name;
            }
            if (secondNames.Contains(twin)) {
                throw Unclear(user);
            }
            float[] values = tensor.Data, others = twin.Data;
            if (tensor.Shape.AsSpan().SequenceEqual(twin.Shape)) {
                if (!values.AsSpan().SequenceEqual(others) && !values.Zip(others).All(pair => pair.First.Equals(pair.Second))) {
                    throw Unclear(user);
                }
                return constants[tensor] = Store(weightNames.GetValueOrDefault(tensor) ?? "constant", tensor.Shape, values);
            }
            // The same row for each sample, such as a class token: one row is stored and repeated.
            int row = tensor.Rank is 0 || tensor.Size(0) is 0 ? 0 : values.Length / tensor.Size(0);
            if (row is 0 || !tensor.Shape[1..].AsSpan().SequenceEqual(twin.Shape[1..]) || !IsRepeated(values) || !IsRepeated(others) || !values.AsSpan(0, row).SequenceEqual(others.AsSpan(0, row))) {
                throw Unclear(user);
            }
            string single = Store("constant", [1, .. tensor.Shape[1..]], values[..row]);
            return constants[tensor] = Node("Expand", [single, Sizes(tensor.Shape, twin.Shape)]);

            bool IsRepeated(float[] own) => Enumerable.Range(0, own.Length / row).All(i => own.AsSpan(i * row, row).SequenceEqual(own.AsSpan(0, row)));
        }

        static NotSupportedException Unclear(string user)
            => new($"'{user}' uses numbers that change with the input in a way that cannot be written down. Often an operation in the network reads values with ToArray or Item.");

        private string Turned(Tensor weights, Tensor twin) {
            if (!weights.Data.AsSpan().SequenceEqual(twin.Data)) {
                throw Unclear("MatMul");
            }
            // The table for reading tokens is often also the one for writing them, so it is stored only once.
            return constants.TryGetValue(weights, out string? name) || weightNames.ContainsKey(weights) && (name = NameOf(weights, twin, "MatMul")) is not null
                ? Once($"turned {name}", () => Node("Transpose", [name], ("perm", new[] { 1, 0 }))) : NameOf(weights.T, twin.T, "MatMul");
        }

        private string Indices(Tensor index, Tensor twin) {
            if (!index.Shape.AsSpan().SequenceEqual(twin.Shape) || !index.Data.AsSpan().SequenceEqual(twin.Data)) {
                throw Unclear("Gather");
            }
            long[] values = Array.ConvertAll(index.Data, value => (long) value);
            return Once($"{string.Join(',', index.Shape)}|{string.Join(',', values)}", () => Store("indices", index.Shape, values));
        }

        private string Number(float value) => Once($"number {BitConverter.SingleToInt32Bits(value)}", () => Store("number", [], [value]));

        private string List(params long[] values) => Once($"list {string.Join(',', values)}", () => Store("sizes", [values.Length], values));

        /// <summary>A list of sizes. Those that grow with the batch are calculated from the input.</summary>
        private string Sizes(int[] sizes, int[] others) {
            if (sizes.AsSpan().SequenceEqual(others)) {
                return List([.. sizes.Select(size => (long) size)]);
            }
            if (sizes.Length != others.Length) {
                throw new NotSupportedException("the number of dimensions depends on the input.");
            }
            string batch = Once("batch", () => Node("Slice", [Node("Shape", [first.Inputs.Keys.First()]), List(0), List(1), List(0)]));
            return Once($"grown {string.Join(',', sizes)}|{string.Join(',', others)}", () => Node("Concat", [.. sizes.Zip(others, (size, other) => size == other ? List(size)
                : size % first.Batch is 0 && size / first.Batch * second.Batch == other ? size == first.Batch ? batch : Node("Mul", [batch, List(size / first.Batch)])
                : throw new NotSupportedException("a size depends on the number of samples in an unusual way."))], ("axis", 0)));
        }

        private string Once(string key, Func<string> create) => lists.TryGetValue(key, out string? name) ? name : lists[key] = create();

        private string Store<TNumber>(string name, int[] shape, TNumber[] values, int? type = null) where TNumber : unmanaged {
            string unique = Unique(name);
            Message tensor = new();
            foreach (int size in shape) {
                tensor.Add(1, size);
            }
            stored.Add(tensor.Add(2, type ?? (typeof(TNumber) == typeof(float) ? 1 : 7)).Add(8, unique).Add(9, MemoryMarshal.AsBytes<TNumber>(values).ToArray()));
            return unique;
        }

        private string Unique(string name) {
            string unique = name;
            while (!usedNames.Add(unique)) {
                unique = $"{name}_{++count}";
            }
            return unique;
        }

        private string Node(string kind, string[] inputs, params ReadOnlySpan<(string Name, object Value)> settings) {
            string output = Unique($"{kind}_{++count}");
            nodes.Add(NodeMessage(kind, inputs, output, settings));
            return output;
        }

        static Message NodeMessage(string kind, string[] inputs, string output, ReadOnlySpan<(string Name, object Value)> settings, string? secondOutput = null) {
            const int WholeNumber = 2, WholeNumbers = 7;
            Message node = new();
            foreach (string input in inputs) {
                node.Add(1, input);
            }
            node.Add(2, output);
            if (secondOutput is not null) {
                node.Add(2, secondOutput);
            }
            node.Add(3, output).Add(4, kind);
            foreach ((string name, object value) in settings) {
                Message setting = new Message().Add(1, name);
                if (value is int[] several) {
                    foreach (int number in several) {
                        setting.Add(8, number);
                    }
                    setting.Add(20, WholeNumbers);
                } else {
                    setting.Add(3, (int) value).Add(20, WholeNumber);
                }
                node.Add(5, setting);
            }
            return node;
        }
    }

    /// <summary>A message in the format of Protocol Buffers: numbered fields, each a whole number or some bytes. Large bytes are not copied.</summary>
    sealed class Message {
        private readonly List<ReadOnlyMemory<byte>> parts = [];

        /// <summary>Number of bytes.</summary>
        public long Length { get; private set; }

        /// <summary>Adds a whole number.</summary>
        public Message Add(int field, long value) => Append(Number((ulong) field << 3)).Append(Number((ulong) value));

        /// <summary>Adds a text.</summary>
        public Message Add(int field, string text) => Add(field, Encoding.UTF8.GetBytes(text));

        /// <summary>Adds bytes.</summary>
        public Message Add(int field, byte[] bytes) => Append(Number((ulong) field << 3 | 2)).Append(Number((ulong) bytes.Length)).Append(bytes);

        /// <summary>Adds a message inside this one.</summary>
        public Message Add(int field, Message inner) {
            Append(Number((ulong) field << 3 | 2)).Append(Number((ulong) inner.Length));
            parts.AddRange(inner.parts);
            Length += inner.Length;
            return this;
        }

        /// <summary>Writes all bytes.</summary>
        public void CopyTo(Stream target) {
            foreach (ReadOnlyMemory<byte> part in parts) {
                target.Write(part.Span);
            }
        }

        private Message Append(byte[] bytes) {
            parts.Add(bytes);
            Length += bytes.Length;
            return this;
        }

        /// <summary>Seven bits in each byte, the lowest first. The highest bit says that more follow.</summary>
        static byte[] Number(ulong value) {
            List<byte> bytes = [];
            for (; value > 127; value >>= 7) {
                bytes.Add((byte) (value & 127 | 128));
            }
            return [.. bytes, (byte) value];
        }
    }
}
