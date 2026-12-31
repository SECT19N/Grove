using Grove.Nn;
using Grove.Optim;
using static Grove.IO.Tests.OnnxFiles;
using static Grove.IO.Tests.OnnxNumbers;

namespace Grove.IO.Tests;

/// <summary>Tests for loading ONNX files with steps that Grove never writes. The files are made by hand, and the expected numbers follow from the definition of each step.</summary>
public sealed class OnnxLoadTests : IDisposable {
    private readonly string folder = Directory.CreateTempSubdirectory("grove-onnx").FullName;

    private string FilePath => Path.Combine(folder, "network.onnx");

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, true);

    private OnnxModel Load(byte[] content) {
        File.WriteAllBytes(FilePath, content);
        return Onnx.Load(FilePath);
    }

    /// <summary>Runs one step twice: with its inputs from outside, and with stored ones, where whole numbers stay whole numbers.</summary>
    private void Expect(double[] expected, int[] shape, int version, string kind, OnnxNumbers?[] inputs, params (string, object)[] settings) {
        foreach (bool stores in new[] { false, true }) {
            Dictionary<string, Tensor> given = stores ? new() { ["z"] = Tensor.Zeros(1) }
                : inputs.Index().Where(input => input.Item is not null).ToDictionary(input => ((char) ('a' + input.Index)).ToString(), input => Tensor.FromArray(Array.ConvertAll(input.Item!.Numbers, number => (float) number), input.Item.Shape));
            Tensor result = Load(Single(version, kind, inputs, stores, 1, settings)).Forward(given)["out0"];
            Assert.Equal(shape, result.Shape);
            Check.Close(Array.ConvertAll(expected, number => (float) number), result, 1e-5);
        }
    }

    /// <summary>Shapes: parts taken backwards, sizes left open, and joined whole numbers.</summary>
    [Fact]
    public void Shapes() {
        OnnxNumbers table = Real([2, 3], 1, 2, 3, 4, 5, 6), whole = new(7, [2, 3], [1, 2, 3, 4, 5, 6]);
        foreach (OnnxNumbers value in new[] { table, whole }) {
            Expect([3, 2, 1, 6, 5, 4], [2, 3], 17, "Slice", [value, Whole(-1), Whole(-100), Whole(1), Whole(-1)]);
            Expect([2, 3], [1, 2], 9, "Slice", [value], ("starts", new[] { 0, 1 }), ("ends", new[] { 1, int.MaxValue }));
            Expect([1, 4, 2, 5, 3, 6], [3, 2], 17, "Transpose", [value]);
            Expect([1, 2, 3, 4, 5, 6], [2, 1, 3], 17, "Reshape", [value, Whole(0, 1, -1)]);
            Expect([3, 1, 6, 4], [2, 2], 17, "Gather", [value, Whole(-1, 0)], ("axis", 1));
            Expect([1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6], [2, 6], 17, "Tile", [value, Whole(1, 2)]);
            Expect([1, 2, 3, 1, 4, 5, 6, 4], [2, 4], 17, "Concat", [value, new OnnxNumbers(value.Type, [2, 1], [1, 4])], ("axis", -1));
            Expect([1, 2, 3, 4, 5, 6], [1, 2, 3, 1], 11, "Unsqueeze", [value], ("axes", new[] { 0, 3 }));
        }
        Expect([2, 3], [2], 17, "Shape", [table]);
        Expect([5, 3, 1], [3], 17, "Range", [new(7, [], [5]), new(7, [], [0]), new(7, [], [-2])]);
        Expect([0, 1, 2, 0], [4], 17, "Pad", [Real([2], 1, 2), Whole(1, 1)]);
        Expect([2, 1, 2, 1], [4], 17, "Pad", [Real([2], 1, 2), Whole(1, 1)], ("mode", "reflect"));
        Expect([0, 9, 0, 8, 0], [5], 17, "ScatterND", [Real([5], 0, 0, 7, 7, 0), new(7, [3, 1], [1, 3, 2]), Real([3], 9, 8, 0)]);
        Expect([1, 3], [2], 17, "GatherND", [Real([2, 2], 1, 2, 3, 4), new(7, [2, 2], [0, 0, 1, 0])]);
    }

    /// <summary>Whole numbers are cut towards zero, remainders follow the sign of the second number, and numbers that a float cannot hold stay exact.</summary>
    [Fact]
    public void WholeNumbers() {
        Expect([-3, 2, 3], [3], 17, "Div", [Whole(-7, 7, 9), Whole(2, 3, 3)]);
        Expect([1, 1, 0], [3], 17, "Mod", [Whole(-7, 7, 9), Whole(2, 3, 3)]);
        Expect([-1, 1, 0], [3], 17, "Mod", [Whole(-7, 7, 9), Whole(2, 3, 3)], ("fmod", 1));
        Expect([-1, 2, 0], [3], 17, "Cast", [Real([3], -1.7, 2.9, 0.4)], ("to", 7));
        Expect([1, 0, 1], [3], 17, "Cast", [Real([3], -1.7, 0, 0.4)], ("to", 9));
        Expect([1, 9, 3], [3], 17, "Where", [new(9, [3], [1, 0, 1]), Whole(1, 2, 3), Whole(9)]);
        OnnxModel large = Load(Model(17, [Step("Sub", ["a", "b"], ["out0"])], [("z", Real([1], 0))], ["out0"], Constant("a", Whole(16777217)), Constant("b", Whole(16777216))));
        Assert.Equal(1, large.Forward(new Dictionary<string, Tensor> { ["z"] = Tensor.Zeros(1) })["out0"].Item());
    }

    /// <summary>Sums, positions of the largest, running sums and matrices.</summary>
    [Fact]
    public void Calculations() {
        OnnxNumbers table = Real([2, 3], 1, 2, 3, 4, 5, 6);
        Expect([5, 7, 9], [3], 18, "ReduceSum", [table, Whole(0)], ("keepdims", 0));
        Expect([2, 5], [2, 1], 17, "ReduceMean", [table], ("axes", new[] { 1 }));
        Expect([720], [1, 1], 17, "ReduceProd", [table]);
        Expect([5, 3, 0, 11, 6, 0], [2, 3], 17, "CumSum", [table, new(7, [], [1])], ("exclusive", 1), ("reverse", 1));
        Expect([3, 2, 6, 5], [2, 2], 17, "TopK", [table, Whole(2)]);
        Expect([2, 2], [2], 17, "ArgMax", [table], ("axis", 1), ("keepdims", 0));
        Expect([14, 32], [2], 17, "MatMul", [table, Real([3], 1, 2, 3)]);
        Expect([12, 22, 15, 29, 18, 36], [3, 2], 17, "Gemm", [table, Real([2, 2], 1, 2, 3, 4), Real([2], 1, 1)], ("transA", 1), ("transB", 1), ("alpha", 1f), ("beta", 3f));
        Expect([14, 32, 32, 77], [2, 2], 17, "Einsum", [table, table], ("equation", "ij, kj -> ik"));
        Expect([0.5, 0.5, 0.5, 0.5], [1, 2, 2], 11, "Softmax", [Real([1, 2, 2], 0, 0, 0, 0)], ("axis", 2));
        Expect([0.25, 0.25, 0.25, 0.25], [1, 2, 2], 11, "Softmax", [Real([1, 2, 2], 0, 0, 0, 0)]);
        Expect([0, 0.5, 1], [3], 17, "HardSigmoid", [Real([3], -9, 0, 9)]);
    }

    /// <summary>Convolutions and pools with a border on one side only, windows that reach over the edge, and resized images.</summary>
    [Fact]
    public void Images() {
        OnnxNumbers row = Real([1, 1, 5], 1, 2, 3, 4, 5), ones = Real([1, 1, 2], 1, 1), square = Real([1, 1, 2, 2], 1, 2, 3, 4);
        Expect([1, 3, 5, 7, 9], [1, 1, 5], 17, "Conv", [row, ones], ("pads", new[] { 1, 0 }));
        Expect([3, 7, 5], [1, 1, 3], 17, "Conv", [row, ones], ("auto_pad", "SAME_UPPER"), ("strides", new[] { 2 }));
        Expect([1, 5, 9], [1, 1, 3], 17, "Conv", [row, ones], ("auto_pad", "SAME_LOWER"), ("strides", new[] { 2 }));
        Expect([1, 1, 2, 2], [1, 1, 4], 17, "ConvTranspose", [Real([1, 1, 2], 1, 2), ones], ("strides", new[] { 2 }));
        Expect([2, 4, 5], [1, 1, 3], 17, "MaxPool", [row], ("kernel_shape", new[] { 2 }), ("strides", new[] { 2 }), ("ceil_mode", 1));
        Expect([1, 2.5, 4.5], [1, 1, 3], 19, "AveragePool", [row], ("kernel_shape", new[] { 2 }), ("strides", new[] { 2 }), ("pads", new[] { 1, 0 }));
        Expect([0.5, 2.5, 4.5], [1, 1, 3], 19, "AveragePool", [row], ("kernel_shape", new[] { 2 }), ("strides", new[] { 2 }), ("pads", new[] { 1, 0 }), ("count_include_pad", 1));
        Expect([1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4], [1, 1, 4, 4], 17, "Resize", [square, null, Real([4], 1, 1, 2, 2)]);
        Expect([1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4], [1, 1, 3, 3], 17, "Resize", [square, null, null, Whole(1, 1, 3, 3)], ("mode", "linear"), ("coordinate_transformation_mode", "align_corners"));
        Expect([1, 2, 3, 4], [1, 1, 2, 2], 17, "DepthToSpace", [Real([1, 4, 1, 1], 1, 2, 3, 4)], ("blocksize", 2));
        Expect([-1, 1, 3, 5], [1, 2, 2], 17, "InstanceNormalization", [Real([1, 2, 2], 0, 9, 4, 8), Real([2], 1, 1), Real([2], 0, 4)], ("epsilon", 0f));
    }

    static OnnxNumbers Bytes(int[] shape, params double[] numbers) => new(2, shape, numbers);

    static OnnxNumbers Signed(int[] shape, params double[] numbers) => new(3, shape, numbers);

    /// <summary>Numbers are divided by their scale and rounded, halves to the even number. What does not fit is cut off.</summary>
    [Fact]
    public void RoundsNumbers() {
        OnnxNumbers halves = Real([10], 1, 3, 5, -1, -3, 0, 600, -600, 2.2, 251);
        Expect([0, 2, 2, 0, 0, 0, 255, 0, 1, 126], [10], 13, "QuantizeLinear", [halves, Real([], 2)]);                                         // without a zero, there are no signs
        Expect([10, 12, 12, 10, 8, 10, 255, 0, 11, 136], [10], 13, "QuantizeLinear", [halves, Real([], 2), Bytes([], 10)]);
        Expect([-10, -8, -8, -10, -12, -10, 127, -128, -9, 116], [10], 13, "QuantizeLinear", [halves, Real([], 2), Signed([], -10)]);
        Expect([0, 2, 2, 0, -2, 0, 127, -128, 1, 126], [10], 21, "QuantizeLinear", [halves, Real([], 2)], ("output_dtype", 3));
        Expect([65535, 0, 7], [3], 21, "QuantizeLinear", [Real([3], 1e6, -1e6, 0), Real([], 2), new(4, [], [7])]);
        Expect([32767, -32768, 7], [3], 21, "QuantizeLinear", [Real([3], 1e6, -1e6, 0), Real([], 2), new(5, [], [7])]);
        OnnxNumbers table = Real([2, 3], 1, 2, 3, 4, 5, 6);
        Expect([1, 3, 1, 4, 6, 2], [2, 3], 13, "QuantizeLinear", [table, Real([3], 1, 1, 4), Bytes([3], 0, 1, 0)]);                                // one scale for each column
        Expect([1, 2, 3, 2, 2, 3], [2, 3], 13, "QuantizeLinear", [table, Real([2], 1, 2), Signed([2], 0, 0)], ("axis", -2));                         // and for each row. 2.5 becomes 2

        Expect([-20, 490, 2], [3], 13, "DequantizeLinear", [Bytes([3], 0, 255, 11), Real([], 2), Bytes([], 10)]);
        Expect([-256, 254, 22], [3], 13, "DequantizeLinear", [Signed([3], -128, 127, 11), Real([], 2)]);
        Expect([-3, 0, 6, 1.5, 4, 10], [2, 3], 13, "DequantizeLinear", [Signed([2, 3], -2, 0, 3, 1, 2, 5), Real([3], 1.5, 2, 2), Signed([3], 0, 0, 0)], ("axis", 1));
        Expect([200000, -1], [2], 13, "DequantizeLinear", [new(6, [2], [400000, -2]), Real([], 0.5)]);
        Assert.Contains("block_size", Assert.Throws<NotSupportedException>(() => Load(Single(21, "DequantizeLinear", [Bytes([2], 1, 2), Real([1], 1)], false, 1, ("block_size", 2)))).Message);

        // The range always holds zero: -1 to 4 becomes 0 to 255.
        IReadOnlyDictionary<string, Tensor> parts = Load(Single(17, "DynamicQuantizeLinear", [Real([4], -1, 0, 1.5, 4)], false, 3)).Forward(new Dictionary<string, Tensor> { ["a"] = Tensor.FromArray([-1, 0, 1.5f, 4], 4) });
        Check.Close([0, 51, 127, 255], parts["out0"], 0);                          // 1.5 / (5 / 255) is 76.5, which becomes 76
        Check.Close([5 / 255f], parts["out1"], 1e-8);
        Check.Close([51], parts["out2"], 0);
        Check.Close([0, 0], Load(Single(17, "DynamicQuantizeLinear", [Real([2], 0, 0)], false, 3)).Forward(new Dictionary<string, Tensor> { ["a"] = Tensor.Zeros(2) })["out0"], 0);
    }

    /// <summary>Products and convolutions of whole numbers with 8 bits, with and without a sign, and with another number that stands for zero.</summary>
    [Fact]
    public void MultipliesRoundedNumbers() {
        OnnxNumbers left = Bytes([2, 3], 1, 2, 3, 255, 0, 10), right = Signed([3, 2], 1, -1, 2, -128, 3, 127);
        Expect([14, 124, 285, 1015], [2, 2], 17, "MatMulInteger", [left, right]);
        // [0 1 2; 254 -1 9] times [0 0; 1 -127; 2 128]
        Expect([5, 129, 17, 1279], [2, 2], 17, "MatMulInteger", [left, right, Bytes([], 1), Signed([2], 1, -1)]);
        Expect([-7, 253], [1, 2], 17, "MatMulInteger", [Signed([1, 2], -1, 2), Bytes([2, 2], 7, 3, 0, 128)]);
        Expect([1, 2, 2, 4], [2, 1, 2], 17, "MatMulInteger", [Bytes([2, 1, 1], 1, 2), Bytes([1, 1, 2], 1, 2)]);

        OnnxNumbers row = Bytes([1, 1, 4], 1, 2, 3, 255);
        Expect([-1, -1, -252], [1, 1, 3], 17, "ConvInteger", [row, Signed([1, 1, 2], 1, -1)]);
        // Around the row stands 1, which is zero here.
        Expect([0, 0, 1, 254, 0], [1, 1, 5], 17, "ConvInteger", [Bytes([1, 1, 4], 1, 1, 2, 255), Bytes([1, 1, 2], 1, 2), Bytes([], 1), Bytes([], 1)], ("pads", new[] { 1, 1 }), ("strides", new[] { 1 }));
        // Two groups of one channel, each with its own filter and zero
        Expect([9, 14, 3 * 22, 3 * 26], [1, 2, 1, 2], 17, "ConvInteger", [Bytes([1, 2, 2, 3], 1, 2, 3, 2, 4, 5, 5, 6, 7, 5, 6, 7), Signed([2, 1, 2, 2], 1, 1, 1, 1, 2, 2, 2, 2), Bytes([], 0), Signed([2], 0, -1)], ("group", 2));
    }

    /// <summary>The way with special instructions and the one without give exactly the same, also at the limits of the range.</summary>
    [Fact]
    public void BothWaysToMultiplyAgree() {
        Random random = new(5);
        foreach ((int rows, int inputs, int outputs) in new[] { (1, 1, 1), (3, 5, 17), (9, 64, 40), (6, 130, 33) }) {
            foreach (bool isSigned in new[] { false, true }) {
                foreach (bool outputsLast in new[] { false, true }) {
                    foreach (bool isLarge in new[] { false, true }) {
                        byte[] codes = Fill(2 * inputs * outputs, isLarge ? isSigned ? (byte) 128 : (byte) 255 : null), values = Fill(rows * inputs, isLarge ? (byte) 255 : null);
                        // Several parts are only used by filters, which have the outputs first.
                        (int[] shape, int groups) = outputsLast ? (new[] { 2 * inputs, outputs }, 1) : ([2 * outputs, inputs], 2);
                        byte[] own = outputsLast ? [.. values, .. values] : values;
                        OnnxWeights fast = new(codes, shape, isSigned, groups, outputsLast), slow = new(codes, shape, isSigned, groups, outputsLast, isFast: false);
                        Assert.Equal(codes, fast.Unpack());
                        Assert.Equal(codes, slow.Unpack());
                        long[] zeros = [.. Enumerable.Range(0, outputs).Select(output => (long) (isSigned ? output - 3 : 200 + output % 50))];
                        Assert.Equal(slow.Multiply(own, groups - 1, 131, zeros), fast.Multiply(own, groups - 1, 131, zeros));
                        int[] first = slow.Multiply(own, 0, 131, zeros);
                        int width = slow.Inputs;
                        Assert.Equal(Enumerable.Range(0, width).Sum(i => (own[i] - 131) * ((isSigned ? (sbyte) codes[outputsLast ? i * outputs : i] : codes[outputsLast ? i * outputs : i]) - (int) zeros[0])), first[0]);
                    }
                }
            }
        }

        byte[] Fill(int count, byte? value) {
            byte[] bytes = new byte[count];
            random.NextBytes(bytes);
            if (value is byte all) {
                Array.Fill(bytes, all);
            }
            return bytes;
        }
    }

    /// <summary>A network whose weights have 8 bits: a table, a product and a shift, as other programs write them. It keeps them in 8 bits, and says that it cannot be trained or saved.</summary>
    [Fact]
    public void RunsRoundedNetworks() {
        Tensor.Seed(4);
        float[] table = [.. Enumerable.Range(0, 24).Select(i => (i * 37 % 256 - 100) * 0.02f)], weights = [.. Enumerable.Range(0, 24).Select(i => (i * 91 % 255 - 127) * 0.01f * (1 + i % 6))];
        OnnxModel model = Load(Model(17, [
            Step("Gather", ["table", "x"], ["rows"]), Step("DequantizeLinear", ["rows", "step", "zero"], ["a"]), Step("Mul", ["a", "own"], ["b"]), Step("DynamicQuantizeLinear", ["b"], ["codes", "scale", "shift"]),
            Step("MatMulInteger", ["codes", "w", "shift", "none"], ["sums"]), Step("Cast", ["sums"], ["real"], ("to", 1)), Step("Mul", ["scale", "steps"], ["factor"]), Step("Mul", ["real", "factor"], ["scaled"]), Step("Add", ["scaled", "last"], ["y"])
        ], [("x", new OnnxNumbers(7, [1, 3], []))], ["y"],
            Constant("table", Bytes([6, 4], [.. Enumerable.Range(0, 24).Select(i => (double) (i * 37 % 256))])), Constant("step", Real([], 0.02)), Constant("zero", Bytes([], 100)), Constant("own", Real([4], 1, 1, 1, 1)),
            Constant("w", Signed([4, 6], [.. Enumerable.Range(0, 24).Select(i => (double) (i * 91 % 255 - 127))])), Constant("none", Signed([6], 0, 0, 0, 0, 0, 0)), Constant("steps", Real([6], 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)), Constant("last", Real([6], 1, 2, 3, 4, 5, 6))));
        Module network = model.AsModule();
        Tensor input = Tensor.FromArray([5, 0, 2], 1, 3), shift = Tensor.FromArray([1, 2, 3, 4, 5, 6], 6);
        Tensor expected = Tensor.FromArray(table, 6, 4).IndexSelect(0, input.Reshape(-1)).MatMul(Tensor.FromArray(weights, 4, 6)) + shift;
        // Each of the four inputs is wrong by at most half a step, which is 1/255 of the range from -2 to 3.1.
        double most = 5.1 / 255 / 2 * Enumerable.Range(0, 6).Max(output => Enumerable.Range(0, 4).Sum(i => Math.Abs(weights[i * 6 + output])));
        for (int time = 0; time < 2; time++) {
            Check.Close(expected.ToArray(), network.Forward(input), most + 1e-4);
        }
        Assert.Equal(["last", "own", "steps"], model.NamedParameters().Select(entry => entry.Name).Order());
        Assert.Contains("rounded numbers", Assert.Throws<NotSupportedException>(() => network.Forward(input).Sum().Backward()).Message);
        Assert.Contains("cannot be saved", Assert.Throws<NotSupportedException>(() => Onnx.Save(Path.Combine(folder, "again.onnx"), network, input, wholeNumbers: true)).Message);
    }

    /// <summary>Weights of a loaded network learn, and it can be saved and loaded again. Single numbers and averages are no weights.</summary>
    [Fact]
    public void LearnsAndSavesAgain() {
        OnnxModel model = Load(Model(17, [Step("BatchNormalization", ["x", "scale", "shift", "mean", "variance"], ["n"]), Step("MatMul", ["n", "w"], ["p"]), Step("Mul", ["p", "half"], ["y"])], [("x", Real([4, 2], 0, 0, 0, 0, 0, 0, 0, 0))], ["y"],
            Constant("scale", Real([2], 1, 1)), Constant("shift", Real([2], 0, 0)), Constant("mean", Real([2], 1, 0)), Constant("variance", Real([2], 1, 1)), Constant("w", Real([2, 1], 1, 1)), Constant("half", Real([], 0.5))));
        Assert.Equal(["scale", "shift", "w"], model.NamedParameters().Select(entry => entry.Name));
        Module network = model.AsModule();
        Tensor input = Tensor.FromArray([1, 2, 3, 4, 5, 6, 7, 9], 4, 2), target = Tensor.FromArray([4, 3, 2, 1], 4, 1);
        Check.Close([1, 3, 5, 7.5f], network.Forward(input), 1e-4);
        Sgd optimizer = new(0.01f);
        float before = Learn();
        for (int i = 0; i < 20; i++) {
            Learn();
        }
        Assert.True(Learn() < before / 2);
        float[] expected = network.Forward(input).ToArray();
        string second = Path.Combine(folder, "again.onnx");
        Onnx.Save(second, network, input);
        Check.Close(expected, Onnx.Load(second).AsModule().Forward(input), 1e-5);

        float Learn() {
            network.ZeroGrad();
            Tensor loss = (network.Forward(input) - target).Square().Mean();
            loss.Backward();
            optimizer.Step(network.Parameters());
            return loss.Item();
        }
    }

    /// <summary>Windows that differ between height and width, and windows in three dimensions.</summary>
    [Fact]
    public void UnevenAndDeepWindows() {
        OnnxNumbers image = Real([1, 1, 4, 3], 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), pair = Real([1, 1, 2, 1], 1, 1), cube = Real([1, 1, 2, 2, 2], 1, 2, 3, 4, 5, 6, 7, 8);
        Expect([5, 7, 9, 17, 19, 21], [1, 1, 2, 3], 17, "Conv", [image, pair], ("strides", new[] { 2, 1 }));
        Expect([8, 12, 14, 18], [1, 1, 2, 2], 17, "Conv", [image, pair], ("strides", new[] { 1, 2 }), ("dilations", new[] { 2, 1 }));
        Expect([1, 0, 2, 1, 0, 2, 3, 0, 4, 3, 0, 4], [1, 1, 4, 3], 17, "ConvTranspose", [Real([1, 1, 2, 2], 1, 2, 3, 4), pair], ("strides", new[] { 2, 2 }));
        Expect([5, 6, 11, 12], [1, 1, 2, 2], 17, "MaxPool", [image], ("kernel_shape", new[] { 2, 2 }), ("strides", new[] { 2, 1 }));
        Expect([9, 12], [1, 1, 2, 1], 17, "MaxPool", [image], ("kernel_shape", new[] { 2, 2 }), ("dilations", new[] { 2, 2 }));
        Expect([3, 4.5, 9, 10.5], [1, 1, 2, 2], 17, "AveragePool", [image], ("kernel_shape", new[] { 2, 2 }), ("strides", new[] { 2, 2 }), ("ceil_mode", 1));
        Expect([36], [1, 1, 1, 1, 1], 17, "Conv", [cube, Real([1, 1, 2, 2, 2], 1, 1, 1, 1, 1, 1, 1, 1)]);
        Expect([6, 8], [1, 1, 1, 2, 1], 17, "MaxPool", [cube], ("kernel_shape", new[] { 2, 1, 2 }));
        Expect([4.5], [1, 1, 1, 1, 1], 17, "AveragePool", [cube], ("kernel_shape", new[] { 2, 2, 2 }));
        Expect([1, 1, 2, 2], [1, 1, 4, 1, 1], 17, "ConvTranspose", [Real([1, 1, 2, 1, 1], 1, 2), Real([1, 1, 2, 1, 1], 1, 1)], ("strides", new[] { 2, 1, 1 }));
        // Three dimensions with 8 bits do not work.
        Assert.Contains("three-dimensional", Assert.Throws<NotSupportedException>(() => Load(Single(17, "ConvInteger", [new(2, [1, 1, 1, 1, 1], [1]), new(2, [1, 1, 1, 1, 1], [1])], false, 1, ("kernel_shape", new[] { 1, 1, 1 })))).Message);
    }

    static readonly OnnxNumbers Yes = new(9, [], [1]), No = new(9, [], [0]);

    static OnnxNumbers Count(double number) => new(7, [], [number]);

    /// <summary>Only the chosen network runs. Both see the values outside, may have weights with the same name, and can be trained.</summary>
    [Fact]
    public void Conditions() {
        byte[] Branch(string kind, double weight) => Graph([Step(kind, ["doubled", "w"], ["own"])], [], ["own"], Constant("w", Real([2], weight, weight)));
        byte[] file = Model(17, [
            Step("Add", ["x", "x"], ["doubled"]), Step("ReduceSum", ["x"], ["sum"], ("keepdims", 0)), Step("Greater", ["sum", "zero"], ["isLarge"]),
            Step("If", ["isLarge"], ["chosen"], ("then_branch", Branch("Mul", 10)), ("else_branch", Branch("Add", 100))), Step("Identity", ["chosen"], ["y"])
        ], [("x", Real([2], 0, 0))], ["y"], Constant("zero", Real([], 0)));
        OnnxModel model = Load(file);
        Module network = model.AsModule();
        Check.Close([20, 40], network.Forward(Tensor.FromArray([1, 2], 2)));
        Check.Close([98, 96], network.Forward(Tensor.FromArray([-1, -2], 2)));
        Assert.Equal(["chosen.else_branch.w", "chosen.then_branch.w"], model.NamedParameters().Select(weight => weight.Name).Order());

        network.Forward(Tensor.FromArray([1, 2], 2)).Sum().Backward();
        Dictionary<string, Parameter> weights = model.NamedParameters().ToDictionary(weight => weight.Name, weight => weight.Value);
        Check.Close([2, 4], weights["chosen.then_branch.w"].Grad);
        Assert.Null(weights["chosen.else_branch.w"].Grad);
        Assert.Contains("conditions or loops", Assert.Throws<NotSupportedException>(() => Onnx.Save(Path.Combine(folder, "again.onnx"), network, Tensor.Ones(2))).Message);
    }

    /// <summary>A value is kept as long as a network further inside needs it.</summary>
    [Fact]
    public void ConditionsInsideOthers() {
        byte[] deep = Graph([Step("Add", ["early", "x"], ["deepest"])], [], ["deepest"]), other = Graph([], [], ["x"]);
        byte[] middle = Graph([Step("If", ["yes"], ["inner"], ("then_branch", deep), ("else_branch", other))], [], ["inner"]);
        OnnxModel model = Load(Model(17, [
            Step("Mul", ["x", "x"], ["early"]), Step("Neg", ["early"], ["unused"]), Step("If", ["yes"], ["y"], ("then_branch", middle), ("else_branch", other))
        ], [("x", Real([2], 0, 0))], ["y"], Constant("yes", Yes)));
        Check.Close([6, 12], model.AsModule().Forward(Tensor.FromArray([2, 3], 2)));
    }

    /// <summary>x is doubled in each round. The loop ends after a number of rounds, or when its own condition says so, and collects every round.</summary>
    [Theory]
    [InlineData(3, true, 1000, 3), InlineData(null, true, 20, 5), InlineData(3, false, 1000, 0), InlineData(0, true, 1000, 0)]
    public void Loops(int? rounds, bool starts, double largest, int expected) {
        // The number of the round has no dimension, and Concat needs one.
        byte[] body = Graph([
            Step("Add", ["state", "state"], ["next"]), Step("Less", ["next", "largest"], ["isSmall"]), Step("Squeeze", ["isSmall"], ["goesOn"]), Step("Unsqueeze", ["round", "first"], ["flat"]),
            Step("Cast", ["flat"], ["number"], ("to", 1)), Step("Concat", ["next", "number"], ["row"], ("axis", 0))
        ], [("round", Count(0)), ("before", Yes), ("state", Real([1], 0))], ["goesOn", "next", "row"]);
        OnnxModel model = Load(Model(17, [
            Step("Loop", [rounds is null ? "" : "rounds", "starts", "x"], ["y", "all"], ("body", body))
        ], [("x", Real([1], 0))], ["y", "all"], Constant("rounds", Count(rounds ?? 0)), Constant("starts", starts ? Yes : No), Constant("largest", Real([1], largest)), Constant("first", Whole(0))));
        IReadOnlyDictionary<string, Tensor> outputs = model.Forward(new Dictionary<string, Tensor> { ["x"] = Tensor.Ones(1) });
        Check.Close([MathF.Pow(2, expected)], outputs["y"]);
        Assert.Equal(expected, outputs["all"].Size(0));
        Check.Close([.. Enumerable.Range(0, expected).SelectMany(round => new[] { MathF.Pow(2, round + 1), round })], outputs["all"].Reshape(-1));
    }

    /// <summary>Gradients go back through every round.</summary>
    [Fact]
    public void LoopsCanBeTrained() {
        byte[] body = Graph([Step("Mul", ["state", "w"], ["next"]), Step("Identity", ["before"], ["goesOn"])], [("round", Count(0)), ("before", Yes), ("state", Real([2], 0, 0))], ["goesOn", "next"]);
        OnnxModel model = Load(Model(17, [Step("Loop", ["rounds", "", "x"], ["y"], ("body", body))], [("x", Real([2], 0, 0))], ["y"], Constant("rounds", Count(3)), Constant("w", Real([2], 2, 3))));
        Tensor output = model.AsModule().Forward(Tensor.Ones(2));
        Check.Close([8, 27], output);
        output.Sum().Backward();
        Check.Close([12, 27], model.Parameters().Single().Grad);              // the slope of w³ is 3w²
    }

    /// <summary>A loop without an end stops with an error that names the way out.</summary>
    [Fact]
    public void EndlessLoopsStop() {
        byte[] body = Graph([Step("Identity", ["before"], ["goesOn"]), Step("Add", ["state", "state"], ["next"])], [("round", Count(0)), ("before", Yes), ("state", Real([1], 0))], ["goesOn", "next"]);
        OnnxModel Endless(string rounds) => Load(Model(17, [Step("Loop", [rounds, "", "x"], ["y"], ("body", body))], [("x", Real([1], 0))], ["y"], Constant("rounds", Count(20))));
        OnnxModel endless = Endless(""), counted = Endless("rounds");
        Assert.Contains("LoopLimit", Assert.Throws<InvalidOperationException>(() => endless.AsModule().Forward(Tensor.Zeros(1))).Message);
        counted.LoopLimit = 19;
        Assert.Contains("19 rounds", Assert.Throws<InvalidOperationException>(() => counted.AsModule().Forward(Tensor.Zeros(1))).Message);
        counted.LoopLimit = 20;
        Check.Close([1 << 20], counted.AsModule().Forward(Tensor.Ones(1)));
    }

    /// <summary>Running sums over the columns of a table, forwards and backwards, collected as columns or as rows.</summary>
    [Fact]
    public void Scans() {
        byte[] body = Graph([Step("Add", ["sum", "part"], ["next"]), Step("Identity", ["next"], ["copy"])], [("sum", Real([2], 0, 0)), ("part", Real([2], 0, 0))], ["next", "copy"]);
        double[][] expected = [[1, 3, 6, 4, 9, 15], [1, 4, 3, 9, 6, 15], [3, 5, 6, 6, 11, 15], [6, 5, 3, 15, 11, 6]];
        (string, object)[][] settings = [[("scan_output_axes", new[] { 1 })], [], [("scan_input_directions", new[] { 1 }), ("scan_output_axes", new[] { -1 })],
            [("scan_input_directions", new[] { 1 }), ("scan_output_directions", new[] { 1 }), ("scan_output_axes", new[] { 1 })]];
        foreach ((double[] numbers, (string, object)[] own) in expected.Zip(settings)) {
            OnnxModel model = Load(Model(17, [Step("Scan", ["start", "x"], ["last", "all"], [("body", body), ("num_scan_inputs", 1), ("scan_input_axes", new[] { 1 }), .. own])], [("x", Real([2, 3], new double[6]))], ["last", "all"], Constant("start", Real([2], 0, 0))));
            IReadOnlyDictionary<string, Tensor> outputs = model.Forward(new Dictionary<string, Tensor> { ["x"] = Tensor.FromArray([1, 2, 3, 4, 5, 6], 2, 3) });
            Check.Close([6, 15], outputs["last"]);
            Check.Close(Array.ConvertAll(numbers, number => (float) number), outputs["all"]);
        }
    }

    /// <summary>What Grove cannot do is also named if it is inside a condition.</summary>
    [Fact]
    public void RefusesStepsInsideOthers() {
        byte[] strange = Graph([Step("MatMulNBits", ["x"], ["a"])], [], ["a"]);
        string message = Assert.Throws<NotSupportedException>(() => Load(Model(17, [Step("If", ["x"], ["y"], ("then_branch", strange), ("else_branch", strange))], [("x", Real([1], 0))], ["y"]))).Message;
        Assert.Contains("MatMulNBits", message);
        Assert.Contains("If with no network", Assert.Throws<NotSupportedException>(() => Load(Model(17, [Step("If", ["x"], ["y"])], [("x", Real([1], 0))], ["y"]))).Message);
    }

    /// <summary>Uneven windows are saved with a number for each side.</summary>
    [Fact]
    public void UnevenWindowsComeBack() {
        Tensor.Seed(6);
        Tensor image = Tensor.Randn(2, 2, 9, 11);
        Uneven network = new();
        Tensor expected = network.Forward(image);
        Onnx.Save(FilePath, network, image);
        Check.Close(expected.ToArray(), Onnx.Load(FilePath).AsModule().Forward(image), 1e-5);
    }

    private sealed class Uneven : Module {
        private readonly Parameter filters, spread;

        public Uneven() => (filters, spread) = (AddParameter("filters", Tensor.Randn(4, 2, 3, 2)), AddParameter("spread", Tensor.Randn(4, 3, 2, 3)));

        protected override Tensor Run(Tensor input)
            => Tensor.ConvolveTransposed(Tensor.SlidingMax(Tensor.Convolve(input, filters.Value, (2, 1), (1, 0), (1, 2)), (1, 3), (1, 2), (0, 1), (2, 1)), spread.Value, (1, 3), (0, 1), (2, 1));
    }

    /// <summary>Large networks keep their weights in a second file. A file must not be able to read others on the computer.</summary>
    [Fact]
    public void WeightsInASecondFile() {
        File.WriteAllBytes(Path.Combine(folder, "weights.bin"), [9, 9, 9, 9, .. Real([2], 3, 4).Raw()]);
        byte[] Network(string location, int offset) => Model(17, [Step("Add", ["x", "w"], ["y"])], [("x", Real([2], 0, 0))], ["y"],
            [.. Field(1, 2), .. Field(2, 1), .. Field(8, "w"), .. Entry("location", location), .. Entry("offset", offset.ToString()), .. Entry("length", "8"), .. Field(14, 1)]);
        Check.Close([4, 5], Load(Network("weights.bin", 4)).AsModule().Forward(Tensor.Ones(2)), 0);
        Assert.Throws<FileNotFoundException>(() => Load(Network("other.bin", 0)));
        Assert.Contains("too short", Assert.Throws<InvalidDataException>(() => Load(Network("weights.bin", 8))).Message);
        foreach (string outside in new[] { "../weights.bin", "a/../../weights.bin", Path.Combine(folder, "weights.bin"), "" }) {
            Assert.Contains("outside", Assert.Throws<InvalidDataException>(() => Load(Network(outside, 0))).Message);
        }

        static byte[] Entry(string name, string value) => Field(13, [.. Field(1, name), .. Field(2, value)]);
    }

    /// <summary>All steps that Grove cannot do are named at once, and damaged files give a clear error.</summary>
    [Fact]
    public void RefusesWhatItCannotRead() {
        (string, OnnxNumbers)[] input = [("x", Real([1, 1, 4, 4], new double[16]))];
        string message = Assert.Throws<NotSupportedException>(() => Load(Model(17, [
            Step("Loop", ["x"], ["a"]), Step("MatMulNBits", ["a"], ["b"]), Step("Relu", ["b"], ["c"]), Step("MaxPool", ["c"], ["y", "places"], ("storage_order", 1), ("kernel_shape", new[] { 2, 3 }))
        ], input, ["y"]))).Message;
        Assert.All(new[] { "Loop", "MatMulNBits", "MaxPool with the places" }, name => Assert.Contains(name, message));
        Assert.DoesNotContain("Relu", message);
        Assert.Contains("texts", Assert.Throws<NotSupportedException>(() => Load(Model(17, [], [("x", new OnnxNumbers(8, [1], []))], ["x"]))).Message);
        Assert.Contains("'w'", Assert.Throws<InvalidOperationException>(() => Load(Model(17, [Step("Add", ["x", "w"], ["y"])], input, ["y"])).AsModule().Forward(Tensor.Ones(1))).Message);

        byte[] good = Model(17, [Step("Relu", ["x"], ["y"])], input, ["y"], Constant("w", Real([2], 1, 2)));
        Load(good);
        for (int length = 0; length < good.Length; length++) {
            Assert.Throws<InvalidDataException>(() => Load(good[..length]));
        }
        Assert.Throws<InvalidDataException>(() => Load("This is a text and not a network."u8.ToArray()));
        Assert.Contains("'w'", Assert.Throws<InvalidDataException>(() => Load(Model(17, [], input, ["x"], [.. Field(1, 3), .. Field(2, 1), .. Field(8, "w"), .. Field(9, new byte[8])]))).Message);
    }
}
