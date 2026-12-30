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
            Step("Loop", ["x"], ["a"], ("body", Array.Empty<byte>())), Step("QuantizeLinear", ["a"], ["b"]), Step("Relu", ["b"], ["c"]), Step("MaxPool", ["c"], ["y"], ("kernel_shape", new[] { 2, 3 }))
        ], input, ["y"]))).Message;
        Assert.All(new[] { "Loop", "QuantizeLinear", "MaxPool with different kernel_shape" }, name => Assert.Contains(name, message));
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
