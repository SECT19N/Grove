using Grove.Core;
using Grove.Nn;
using static Grove.IO.Tests.OnnxFiles;
using static Grove.IO.Tests.OnnxNumbers;

namespace Grove.IO.Tests;

/// <summary>Operations of ONNX Runtime, and those that join rounding with a calculation. Each is compared with plain loops or with numbers worked out by hand.</summary>
public sealed class OnnxRuntimeTests : IDisposable {
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;
    private readonly Random random = new(3);

    public void Dispose() => Directory.Delete(folder, true);

    private OnnxModel Load(byte[] content) {
        string path = Path.Combine(folder, "network.onnx");
        File.WriteAllBytes(path, content);
        return Onnx.Load(path);
    }

    static Tensor ToTensor(OnnxNumbers value) => Tensor.FromArray(Array.ConvertAll(value.Numbers, number => (float) number), value.Shape);

    /// <summary>Runs one step. Its inputs are called a, b, c and so on, and those that are named in "stored" are part of the file.</summary>
    private Tensor[] Run(string kind, OnnxNumbers?[] inputs, string stored = "", int outputs = 1, bool isOwn = true, int version = 21, params (string, object)[] settings) {
        string[] names = [.. inputs.Select((input, i) => input is null ? "" : ((char) ('a' + i)).ToString())], results = [.. Enumerable.Range(0, outputs).Select(i => $"out{i}")], used = kind is "SkipSimplifiedLayerNormalization" ? [.. results.Select((name, i) => i is 1 or 2 ? "" : name)] : results;
        (string Name, OnnxNumbers Value)[] all = [.. names.Zip(inputs).Where(input => input.Second is not null).Select(input => (input.First, input.Second!))];
        (string Name, OnnxNumbers Value)[] given = [.. all.Where(input => !stored.Contains(input.Name))];
        byte[] step = Step(kind, names, used, settings);
        OnnxModel model = Load(Model(version, [isOwn ? Own(step) : step], given.Length > 0 ? given : [("z", Real([1], 0))], [.. used.Where(name => name.Length > 0)], [.. all.Where(input => stored.Contains(input.Name)).Select(input => Constant(input.Name, input.Value))]));
        Dictionary<string, Tensor> values = given.Length > 0 ? given.ToDictionary(input => input.Name, input => ToTensor(input.Value)) : new() { ["z"] = Tensor.Zeros(1) };
        model.Forward(values);                                              // the second run uses what was kept from the first
        IReadOnlyDictionary<string, Tensor> result = model.Forward(values);
        return [.. used.Where(name => name.Length > 0).Select(name => result[name])];
    }

    private OnnxNumbers Randn(params int[] shape) => Real(shape, [.. Tensor.Randn(shape).ToArray().Select(value => (double) value)]);

    private OnnxNumbers Codes(int type, int low, int high, params int[] shape) => new(type, shape, [.. Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (double) random.Next(low, high))]);

    static int Code(OnnxNumbers packed, int start, int place, int bits) => (int) packed.Numbers[start + place * bits / 8] >> place * bits % 8 & (1 << bits) - 1;

    /// <summary>Weights with few bits give what the unpacked ones would, also if they are not part of the file, and if a row does not fill its last block.</summary>
    [Theory]
    [InlineData(4, 32, 64, false, 0)]
    [InlineData(4, 32, 70, true, 0)]
    [InlineData(4, 128, 130, true, 0)]
    [InlineData(4, 64, 33, false, 1)]
    [InlineData(4, 16, 40, true, 0)]
    [InlineData(2, 32, 40, true, 0)]
    [InlineData(8, 32, 40, true, 0)]
    [InlineData(4, 32, 70, true, 4)]
    public void WeightsWithFewBits(int bits, int block, int inputs, bool hasZeros, int level) {
        const int outputs = 19;
        int blocks = (inputs + block - 1) / block, rowBytes = blocks * block * bits / 8, zeroBytes = (blocks * bits + 7) / 8;
        OnnxNumbers values = Randn(2, 3, inputs), codes = Codes(2, 0, 256, outputs, blocks, block * bits / 8), zeros = Codes(2, 0, 256, outputs, zeroBytes), shift = Randn(outputs);
        OnnxNumbers scales = Real([outputs, blocks], [.. Enumerable.Range(0, outputs * blocks).Select(_ => 0.01 + random.NextDouble() / 50)]);
        float[] expected = new float[6 * outputs];
        for (int i = 0; i < expected.Length; i++) {
            int row = i / outputs, output = i % outputs;
            double sum = shift.Numbers[output];
            for (int input = 0; input < inputs; input++) {
                int zero = hasZeros ? Code(zeros, output * zeroBytes, input / block, bits) : 1 << bits - 1;
                sum += values.Numbers[row * inputs + input] * (Code(codes, output * rowBytes, input, bits) - zero) * scales.Numbers[output * blocks + input / block];
            }
            expected[i] = (float) sum;
        }
        foreach (string stored in new[] { "bcdf", "" }) {
            Tensor result = Run("MatMulNBits", [values, codes, scales, hasZeros ? zeros : null, null, shift], stored, settings: [("K", inputs), ("N", outputs), ("bits", bits), ("block_size", block), ("accuracy_level", level)])[0];
            Assert.Equal([2, 3, outputs], result.Shape);
            Check.Close(expected, result, level is 4 ? 0.1 : 1e-4);          // level 4 allows to round the inputs
        }
    }

    /// <summary>Gradients pass through 4-bit weights to what comes before them.</summary>
    [Fact]
    public void GradientsPassFourBits() {
        byte[][] steps = [Step("MatMul", ["x", "w"], ["y"]), Own(Step("MatMulNBits", ["y", "b", "s"], ["z"], ("K", 32), ("N", 2), ("bits", 4), ("block_size", 32)))];
        OnnxModel model = Load(Model(21, steps, [("x", Real([1, 2], 0, 0))], ["z"], Constant("w", Randn(2, 32)), Constant("b", Codes(2, 0, 256, 2, 1, 16)), Constant("s", Real([2, 1], 0.1, 0.2))));
        Assert.Equal(["w"], model.NamedParameters().Select(weight => weight.Name));
        model.AsModule().Forward(Tensor.FromArray([1, 2], 1, 2)).Sum().Backward();
        Assert.Contains(model.Parameters().Single().Grad.ToArray(), value => value is not 0);
    }

    /// <summary>Rows of weights with few bits, with two numbers in a byte or with the 4-bit type of the format.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(21)]
    [InlineData(22)]
    public void RowsWithFewBits(int type) {
        OnnxNumbers table = type is 2 ? Codes(2, 0, 256, 5, 32) : type is 21 ? Codes(21, 0, 16, 5, 64) : Codes(22, -8, 8, 5, 64), scales = Real([5, 2], [.. Enumerable.Range(1, 10).Select(i => i / 10.0)]);
        int zero = type is 2 ? 8 : 0;
        int[] rows = [4, 0, 4];
        float[] expected = [.. rows.SelectMany(row => Enumerable.Range(0, 64).Select(i => (float) (((type is 2 ? Code(table, row * 32, i, 4) : table.Numbers[row * 64 + i]) - zero) * scales.Numbers[row * 2 + i / 32])))];
        Tensor result = Run("GatherBlockQuantized", [table, new OnnxNumbers(7, [3, 1], [4, 0, 4]), scales], "ac", settings: [("bits", 4), ("block_size", 32), ("gather_axis", 0), ("quantize_axis", 1)])[0];
        Assert.Equal([3, 1, 64], result.Shape);
        Check.Close(expected, result, 1e-5);
    }

    static OnnxNumbers Table(Func<double, double> function, int pairs) => Real([32, pairs], [.. Enumerable.Range(0, 32 * pairs).Select(i => (double) (float) function(i / pairs * Math.Pow(10000, -(double) (i % pairs) / pairs)))]);

    private Tensor[] Grouped(Tensor query, Tensor key, Tensor value, int[] lengths, Tensor[]? past = null, params (string, object)[] settings) {
        static OnnxNumbers Of(Tensor tensor) => Real(tensor.Shape, [.. tensor.ToArray().Select(number => (double) number)]);
        int total = query.Size(1) + (past?[0].Size(2) ?? 0);
        return Run("GroupQueryAttention", [Of(query), Of(key), Of(value), past is null ? null : Of(past[0]), past is null ? null : Of(past[1]), new OnnxNumbers(6, [lengths.Length], [.. lengths.Select(length => length - 1.0)]), new OnnxNumbers(6, [], [total]),
            Table(Math.Cos, 8), Table(Math.Sin, 8)], "hi", 3, settings: [("num_heads", 4), ("kv_num_heads", 2), .. settings]);
    }

    /// <summary>Attention with shared heads is what Grove's own layers calculate, and the same token by token.</summary>
    [Fact]
    public void SharedHeads() {
        (Tensor query, Tensor key, Tensor value) = (Tensor.Randn(2, 5, 64), Tensor.Randn(2, 5, 32), Tensor.Randn(2, 5, 32));
        (Tensor queries, Tensor keys, Tensor values) = (Positions.Rope(Attention.SplitHeads(query, 4)), Positions.Rope(Attention.SplitHeads(key, 2)), Attention.SplitHeads(value, 2));
        Tensor expected = Attention.JoinHeads(Attention.ScaledDotProduct(queries, keys.RepeatInterleave(2, 1), values.RepeatInterleave(2, 1), Attention.CausalMask(5)));
        Tensor[] all = Grouped(query, key, value, [5, 5], null, ("do_rotary", 1));
        Check.Close(expected.ToArray(), all[0], 1e-5);
        Check.Close(keys.ToArray(), all[1], 1e-5);

        Tensor[]? past = null;
        for (int time = 0; time < 5; time++) {
            Tensor[] one = Grouped(query.Slice(1, time, time + 1), key.Slice(1, time, time + 1), value.Slice(1, time, time + 1), [time + 1, time + 1], past, ("do_rotary", 1));
            Check.Close(expected.Slice(1, time, time + 1).ToArray(), one[0], 1e-5);
            past = one[1..];
        }
    }

    /// <summary>A shorter text gives the same as on its own, also for the token after it. A window hides tokens that are far away.</summary>
    [Fact]
    public void TextsOfDifferentLengths() {
        (Tensor query, Tensor key, Tensor value) = (Tensor.Randn(2, 5, 64), Tensor.Randn(2, 5, 32), Tensor.Randn(2, 5, 32));
        static Tensor Second(Tensor all, int length) => all.Slice(0, 1, 2).Slice(1, 0, length);
        Tensor[] both = Grouped(query, key, value, [5, 3], null, ("do_rotary", 1)), alone = Grouped(Second(query, 3), Second(key, 3), Second(value, 3), [3], null, ("do_rotary", 1));
        Check.Close(alone[0].ToArray(), Second(both[0], 3), 1e-5);
        (Tensor nextQuery, Tensor nextKey, Tensor nextValue) = (Tensor.Randn(2, 1, 64), Tensor.Randn(2, 1, 32), Tensor.Randn(2, 1, 32));
        Tensor[] next = Grouped(nextQuery, nextKey, nextValue, [6, 4], both[1..], ("do_rotary", 1)), nextAlone = Grouped(Second(nextQuery, 1), Second(nextKey, 1), Second(nextValue, 1), [4], alone[1..], ("do_rotary", 1));
        Check.Close(nextAlone[0].ToArray(), Second(next[0], 1), 1e-5);

        Tensor window = Grouped(query, key, value, [5, 5], null, ("local_window_size", 2))[0];
        Tensor lastTwo = Grouped(query.Slice(1, 3, 5), key.Slice(1, 3, 5), value.Slice(1, 3, 5), [2, 2])[0];
        Check.Close(lastTwo.Slice(1, 1, 2).ToArray(), window.Slice(1, 4, 5), 1e-5);
    }

    /// <summary>Turning with a table is what Grove's own function does. With neighbours as pairs, only the order differs.</summary>
    [Fact]
    public void TurnsWithATable() {
        OnnxNumbers value = Randn(2, 4, 5, 16), flat = Randn(2, 5, 64);
        (OnnxNumbers cosines, OnnxNumbers sines) = (Table(Math.Cos, 8), Table(Math.Sin, 8));
        Check.Close(Positions.Rope(ToTensor(value), offset: 3).ToArray(), Run("RotaryEmbedding", [value, Whole(3), cosines, sines], "cd")[0], 1e-5);
        OnnxNumbers places = new(7, [2, 5], [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]);
        Check.Close(Attention.JoinHeads(Positions.Rope(Attention.SplitHeads(ToTensor(flat), 4))).ToArray(), Run("RotaryEmbedding", [flat, places, cosines, sines], "cd")[0], 1e-5);

        float[] order = [.. Enumerable.Range(0, 16).Select(i => (float) (i / 2 + i % 2 * 8))], back = [.. Enumerable.Range(0, 16).Select(i => (float) (i % 8 * 2 + i / 8))];
        Tensor halves = ToTensor(value).IndexSelect(3, Tensor.FromArray(back, 16));
        Check.Close(Positions.Rope(halves, offset: 3).IndexSelect(3, Tensor.FromArray(order, 16)).ToArray(), Run("RotaryEmbedding", [value, Whole(3), cosines, sines], "cd", settings: [("interleaved", 1)])[0], 1e-5);
    }

    /// <summary>The usual attention, with shifts, padding and earlier tokens.</summary>
    [Fact]
    public void SeveralHeads() {
        (OnnxNumbers query, OnnxNumbers key, OnnxNumbers value, OnnxNumbers shift) = (Randn(2, 3, 8), Randn(2, 4, 8), Randn(2, 4, 8), Randn(24));
        Tensor Part(OnnxNumbers input, int index) => Attention.SplitHeads(ToTensor(input) + ToTensor(shift).Slice(0, 8 * index, 8 * index + 8), 2);
        Tensor keep = Tensor.FromArray([1, 1, 1, 0, 1, 1, 0, 0], 2, 1, 1, 4);
        Tensor expected = Attention.JoinHeads(Attention.ScaledDotProduct(Part(query, 0), Part(key, 1), Part(value, 2), (1f - keep) * -10000f));
        Check.Close(expected.ToArray(), Run("MultiHeadAttention", [query, key, value, shift, new OnnxNumbers(6, [2, 4], [1, 1, 1, 0, 1, 1, 0, 0])], "d", settings: [("num_heads", 2)])[0], 1e-5);
        Check.Close(expected.ToArray(), Run("MultiHeadAttention", [query, key, value, shift, new OnnxNumbers(6, [2], [3, 2])], "d", settings: [("num_heads", 2)])[0], 1e-5);
        OnnxNumbers past = Randn(2, 2, 2, 4);
        Tensor[] later = Run("MultiHeadAttention", [query, key, value, null, null, null, past, past], outputs: 3, settings: [("num_heads", 2)]);
        Assert.Equal([2, 2, 6, 4], later[1].Shape);
        Check.Close(ToTensor(past).ToArray(), later[2].Slice(2, 0, 2), 1e-5);
    }

    /// <summary>Norms that add their input first, and short forms of activations and products.</summary>
    [Fact]
    public void JoinedSteps() {
        OnnxNumbers ones = Real([2], 1, 1), x = Real([1, 2], 1, 3), y = Real([1, 2], 2, 1);
        double size = Math.Sqrt((9 + 16) / 2.0);
        Check.Close([(float) (3 / size), (float) (4 / size)], Run("SkipSimplifiedLayerNormalization", [x, y, ones], "c")[0], 1e-5);
        Check.Close([3, 4], Run("SkipSimplifiedLayerNormalization", [x, y, ones], "c", 4)[1], 1e-5);
        Check.Close([(float) (1 / Math.Sqrt(5)), (float) (3 / Math.Sqrt(5))], Run("SimplifiedLayerNormalization", [x, ones], "b", isOwn: false, settings: [("axis", -1), ("stash_type", 1)])[0], 1e-5);
        Check.Close([9, 21], Run("SkipLayerNormalization", [x, y, Real([2], 1, 1), Real([2], 10, 20)], "cd")[0], 1e-5);
        Check.Close([10, 20], Run("SkipLayerNormalization", [x, y, ones, Real([2], 10, 20), Real([2], 1, 0)], "cde")[0], 1e-5);
        Check.Close(Activations.Gelu(ToTensor(x)).ToArray(), Run("Gelu", [x])[0], 1e-6);
        Check.Close(Activations.Gelu(Tensor.FromArray([2, 4], 1, 2)).ToArray(), Run("BiasGelu", [x, ones])[0], 1e-6);
        Check.Close(Activations.GeluTanh(Tensor.FromArray([2, 4], 1, 2)).ToArray(), Run("FastGelu", [x, ones])[0], 1e-6);
        Check.Close([(float) (1 / (1 + Math.Exp(-2))), (float) (3 / (1 + Math.Exp(-6)))], Run("QuickGelu", [x], settings: [("alpha", 2f)])[0], 1e-6);
        Check.Close([2.5f], Run("FusedMatMul", [x, y], settings: [("alpha", 0.5f), ("transB", 1)])[0], 1e-6);
    }

    /// <summary>A product and a convolution that round their results again, with one scale for all or one for each output.</summary>
    [Theory]
    [InlineData(2, 2)]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    [InlineData(3, 3)]
    public void RoundsResults(int type, int weightType) {
        (int least, int most) = weightType is 2 ? (0, 256) : (-128, 128);
        (int low, int high, int zero) = type is 2 ? (0, 255, 100) : (-128, 127, -3);
        foreach (int parts in new[] { 1, 4 }) {
            OnnxNumbers left = Codes(type, low, high, 3, 5), right = Codes(weightType, least, most, 5, 4), scales = Real(parts is 1 ? [] : [4], [.. Enumerable.Range(1, parts).Select(i => i * 0.01)]);
            OnnxNumbers zeroLeft = new(type, [], [zero]), zeroRight = new(weightType, parts is 1 ? [] : [4], [.. Enumerable.Repeat(2.0, parts)]), one = Real([], 0.5), last = Real([], 0.7);
            float[] expected = [.. Enumerable.Range(0, 12).Select(i => End(Enumerable.Range(0, 5).Sum(k => (left.Numbers[i / 4 * 5 + k] - zero) * (right.Numbers[k * 4 + i % 4] - 2)), i % 4))];
            Check.Close(expected, Run("QLinearMatMul", [left, one, zeroLeft, right, scales, zeroRight, last, zeroLeft], "bcdefgh", isOwn: false)[0], 1e-6);

            OnnxNumbers image = Codes(type, low, high, 1, 2, 3, 3), filters = Codes(weightType, least, most, 4, 2, 2, 2), shift = Codes(6, -5000, 5000, 4);
            expected = [.. Enumerable.Range(0, 16).Select(i => End(shift.Numbers[i / 4] + Enumerable.Range(0, 8).Sum(k => (image.Numbers[k / 4 * 9 + (i % 4 / 2 + k % 4 / 2) * 3 + i % 2 + k % 2] - zero) * (filters.Numbers[i / 4 * 8 + k] - 2)), i / 4))];
            Check.Close(expected, Run("QLinearConv", [image, one, zeroLeft, filters, scales, zeroRight, last, zeroLeft, shift], "bcdefghi", isOwn: false)[0], 1e-6);

            float End(double sum, int output) => (float) Math.Clamp(MathF.Round((float) (sum * ((float) (0.5f * (float) scales.Numbers[parts is 1 ? 0 : output]) / 0.7f))) + zero, low, high);
        }
    }

    /// <summary>Calculations between rounded numbers, worked out by hand.</summary>
    [Fact]
    public void RoundedNumbers() {
        static OnnxNumbers Bytes(params double[] numbers) => new(2, [1, numbers.Length], numbers);
        static OnnxNumbers Zero(int number) => new(2, [], [number]);
        OnnxNumbers half = Real([], 0.5), one = Real([], 1), a = Bytes(10, 20, 255), b = Bytes(4, 0, 255);                // a stands for 0, 5, 122.5 and b for 2, -2, 253
        Check.Close([3, 4, 255], Run("QLinearAdd", [a, half, Zero(10), b, one, Zero(2), one, Zero(1)], "bcefgh")[0], 1e-6);
        Check.Close([10, 0, 255], Run("QLinearMul", [a, half, Zero(10), b, one, Zero(2), one, Zero(10)], "bcefgh")[0], 1e-6);
        Check.Close([5, 10, 127, 5, 3, 131], Run("QLinearConcat", [Real([], 1), Zero(5), a, half, Zero(10), b, half, Zero(4)], "abdegh", settings: [("axis", 1)])[0].Reshape(-1), 1e-6);
        Check.Close([50, 99, 100], Run("QLinearSigmoid", [a, half, Zero(10), Real([], 0.01), Zero(0)], "bcde")[0], 1e-6);
        OnnxNumbers image = new(2, [1, 1, 2, 2], [10, 20, 30, 40]);
        Check.Close([8], Run("QLinearGlobalAveragePool", [image, half, Zero(10), one, Zero(0)], "bcde")[0], 1e-6);                     // 7.5 goes to the even number
        Check.Close([2, 12], Run("QLinearAveragePool", [image, half, Zero(10), one, Zero(0)], "bcde", settings: [("kernel_shape", new[] { 1, 2 })])[0], 1e-6);
        // ((10 - 10) * 4 + (20 - 10) * 1) * 0.5 * 0.1 + 1
        OnnxNumbers weights = new(3, [2, 1], [4, 1]);
        Check.Close([1.5f], Run("MatMulIntegerToFloat", [Bytes(10, 20), weights, half, Real([], 0.1), Zero(10), null, Real([1], 1)], "bcdeg")[0], 1e-5);
        Check.Close([0.1f * 255 + 1], Run("DynamicQuantizeMatMul", [Real([1, 2], 0, 255), weights, Real([], 0.1), null, Real([1], 1)], "bce")[0], 1e-4);
    }

    /// <summary>One scale for each block, along both dimensions and with 4 bits.</summary>
    [Fact]
    public void ScalesForBlocks() {
        OnnxNumbers scales = Real([2, 2], 1, 2, 10, 20), codes = new(22, [3, 2], [1, -8, 7, 2, 3, -1]);
        Check.Close([1, -16, 7, 4, 30, -20], Run("DequantizeLinear", [codes, scales], "ab", isOwn: false, settings: [("axis", 0), ("block_size", 2)])[0], 1e-6);
        OnnxNumbers wide = Real([2, 3], 1, 2, 30, -4, 6, 300), sides = Real([2, 2], 1, 10, 2, 100);
        Check.Close([1, 2, 3, -2, 3, 3], Run("QuantizeLinear", [wide, sides, new OnnxNumbers(3, [2, 2], new double[4])], "bc", isOwn: false, settings: [("axis", 1), ("block_size", 2)])[0], 1e-6);
        Check.Close([1, 2, 7], Run("QuantizeLinear", [Real([3], 1, 2, 30), Real([], 1), new OnnxNumbers(22, [], [0])], "bc", isOwn: false)[0], 1e-6);
        Assert.Contains("Blocks of 2", Assert.Throws<InvalidOperationException>(() => Run("DequantizeLinear", [codes, Real([1, 2], 1, 2)], "ab", isOwn: false, settings: [("axis", 0), ("block_size", 2)])).Message);
    }

    /// <summary>What Grove cannot do is named while the file is loaded.</summary>
    [Theory]
    [InlineData("MatMulNBits", "weight_prepacked", "K", 32, "N", 1, "block_size", 32, "weight_prepacked", 1)]
    [InlineData("MatMulNBits", "3 bits", "K", 32, "N", 1, "block_size", 32, "bits", 3)]
    [InlineData("MatMulNBits", "blocks of 24", "K", 32, "N", 1, "block_size", 24, "bits", 4)]
    [InlineData("GroupQueryAttention", "smooth_softmax", "num_heads", 1, "kv_num_heads", 1, "smooth_softmax", 1)]
    [InlineData("GroupQueryAttention", "the setting new_idea", "num_heads", 1, "kv_num_heads", 1, "new_idea", 1)]
    [InlineData("QLinearAveragePool", "channels_last", "channels_last", 1)]
    [InlineData("FusedMatMul", "transBatchA", "transBatchA", 1)]
    public void RefusesWhatItCannotDo(string kind, string problem, params object[] settings) {
        (string, object)[] pairs = [.. settings.Chunk(2).Select(pair => ((string) pair[0], pair[1])), .. kind is "QLinearAveragePool" ? [("kernel_shape", new[] { 1, 1 })] : Array.Empty<(string, object)>()];
        Assert.Contains(problem, Assert.Throws<NotSupportedException>(() => Load(Model(21, [Own(Step(kind, ["x", "x", "x", "x", "x", "x", "x"], ["y"], pairs))], [("x", Real([1], 0))], ["y"]))).Message);
    }
}
