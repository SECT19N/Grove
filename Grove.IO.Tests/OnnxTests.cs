using System.Runtime.InteropServices;
using System.Text;
using Grove.Nn;

namespace Grove.IO.Tests;

/// <summary>Tests for ONNX files. A small reader takes them apart and calculates their steps, so they are checked without other programs.</summary>
public sealed class OnnxTests : IDisposable {
    private readonly string path = Path.GetTempFileName();

    /// <inheritdoc/>
    public void Dispose() => File.Delete(path);

    /// <summary>One field of a message: a whole number, or bytes.</summary>
    private readonly record struct Field(int Number, long Value, byte[] Bytes) {
        public string Text => Encoding.UTF8.GetString(Bytes);

        public Field[] Inner => [.. Parse(Bytes)];
    }

    private static IEnumerable<Field> Parse(byte[] bytes) {
        int position = 0;
        while (position < bytes.Length) {
            long key = Next();
            if ((key & 7) is 0) {
                yield return new Field((int) (key >> 3), Next(), []);
                continue;
            }
            Assert.Equal(2, key & 7);
            int length = (int) Next();
            yield return new Field((int) (key >> 3), 0, bytes[position..(position += length)]);
        }

        long Next() {
            long value = 0;
            for (int shift = 0; ; shift += 7) {
                byte own = bytes[position++];
                value |= (long) (own & 127) << shift;
                if (own < 128) {
                    return value;
                }
            }
        }
    }

    private Field[] Graph() {
        Field[] model = [.. Parse(File.ReadAllBytes(path))];
        Assert.Equal(17, model.Single(field => field.Number is 8).Inner.Single(field => field.Number is 2).Value);
        return model.Single(field => field.Number is 7).Inner;
    }

    /// <summary>Calculates the steps of the file. Only the operations of the networks in these tests are known.</summary>
    private Dictionary<string, Tensor> Run(params (string Name, Tensor Value)[] inputs) {
        Field[] graph = Graph();
        Dictionary<string, Tensor> known = inputs.ToDictionary(input => input.Name, input => input.Value);
        foreach (Field[] stored in graph.Where(field => field.Number is 5).Select(field => field.Inner)) {
            int[] shape = [.. stored.Where(field => field.Number is 1).Select(field => (int) field.Value)];
            byte[] raw = stored.Single(field => field.Number is 9).Bytes;
            float[] values = stored.Single(field => field.Number is 2).Value is 1 ? MemoryMarshal.Cast<byte, float>(raw).ToArray() : [.. MemoryMarshal.Cast<byte, long>(raw).ToArray().Select(value => (float) value)];
            known.Add(stored.Single(field => field.Number is 8).Text, Tensor.FromArray(values, shape));
        }
        foreach (Field[] node in graph.Where(field => field.Number is 1).Select(field => field.Inner)) {
            Tensor?[] input = [.. node.Where(field => field.Number is 1).Select(field => field.Text is "" ? null : known[field.Text])];         // every name must be known by now
            Dictionary<string, int[]> settings = node.Where(field => field.Number is 5).Select(field => field.Inner).ToDictionary(setting => setting.Single(field => field.Number is 1).Text,
                setting => setting.Where(field => field.Number is 3 or 8).Select(field => (int) field.Value).ToArray());
            Tensor first = input[0]!;
            int[] Whole(int index) => Array.ConvertAll(input[index]!.ToArray(), value => (int) value);
            known.Add(node.Single(field => field.Number is 2).Text, node.Single(field => field.Number is 4).Text switch {
                "Add" => first + input[1]!, "Sub" => first - input[1]!, "Mul" => first * input[1]!, "Div" => first / input[1]!, "MatMul" => first.MatMul(input[1]!),
                "Relu" => first.Clamp(0, float.PositiveInfinity), "Clip" => first.Clamp(input[1]?.Item() ?? float.NegativeInfinity, input.Length > 2 ? input[2]!.Item() : float.PositiveInfinity),
                "Exp" => first.Exp(), "Sqrt" => first.Sqrt(), "Sigmoid" => first.Sigmoid(), "Erf" => first.Erf(), "Identity" or "Cast" => first,
                "Softmax" => Activations.Softmax(first, settings["axis"][0]), "LogSoftmax" => Activations.LogSoftmax(first, settings["axis"][0]),
                "ReduceMax" => first.Max(settings["axes"][0], settings["keepdims"][0] is 1), "ReduceSum" => first.Sum(Whole(1)[0], settings["keepdims"][0] is 1),
                "Reshape" => first.Reshape(Whole(1)), "Expand" => first.Expand(Whole(1)), "Transpose" => first.Permute(settings["perm"]), "Shape" => Tensor.FromArray([.. first.Shape.Select(size => (float) size)], first.Rank),
                "Slice" => first.Slice(Whole(3)[0], Whole(1)[0], Whole(2)[0]), "Concat" => Tensor.Cat(settings["axis"][0], [.. input.Select(part => part!)]),
                "Gather" => Gather(first, settings["axis"][0], input[1]!),
                "Conv" => Tensor.Convolve(first, input[1]!, settings["strides"][0], settings["pads"][3], settings["dilations"][1], settings["group"][0]),
                "MaxPool" => Tensor.SlidingMax(first, settings["kernel_shape"][1], settings["strides"][1], settings["pads"][0]),
                string kind => throw new NotSupportedException(kind)
            });
        }
        return known;

        static Tensor Gather(Tensor table, int axis, Tensor index) => table.IndexSelect(axis, index.Reshape(-1)).Reshape([.. table.Shape[..axis], .. index.Shape, .. table.Shape[(axis + 1)..]]);
    }

    private static string[] Sizes(Field description)
        => [.. description.Inner.Single(field => field.Number is 2).Inner.Single().Inner.Single(field => field.Number is 2).Inner.Select(dim => dim.Inner[0].Number is 1 ? dim.Inner[0].Value.ToString() : dim.Inner[0].Text)];

    /// <summary>In a file, the same steps run for every input, so all experts are in it. It must never keep the choice of the sample.</summary>
    [Fact]
    public void ExpertsAreNotFixedToTheSample() {
        Tensor.Seed(4);
        MixtureOfExperts model = new(4, 1, () => new Dense(3));
        Tensor sample = Tensor.Randn(2, 3);
        model.Build(sample);
        Assert.True(Onnx.Save(path, model, sample).AnyBatchSize);
        Tensor other = Tensor.Randn(7, 3) * 3f;
        OnnxModel loaded = Onnx.Load(path);
        Check.Close(model.Forward(other).ToArray(), loaded.Forward(new Dictionary<string, Tensor> { [loaded.Inputs.Single().Name] = other }).Values.Single(), 1e-4);
    }

    /// <summary>The order of values is calculated from the input of each run, in both directions, and equal values keep their order.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void SortsInTheFile(bool descending) {
        Lambda model = new(input => input.Argsort(-1, descending) + input.Sort(-1, descending).Values * 10f);
        Onnx.Save(path, model, Tensor.Randn(2, 4));
        Tensor other = Check.Of([3, 1, 3, 2, 0, 0, -1, 5, 1, 1, 1, 1], 3, 4);
        Check.Close(model.Forward(other).ToArray(), Onnx.Load(path).AsModule().Forward(other), 1e-5);
        Assert.False(Onnx.Save(path, new Lambda(input => input.Argsort(0)), Tensor.Randn(2, 4)).AnyBatchSize);            // here the samples themselves are sorted
    }

    /// <summary>Networks give the same answers from the file, also with another number of samples, and with the sizes they were saved with.</summary>
    [Fact]
    public void NetworksComeBack() {
        Tensor.Seed(4);
        Sequential images = new(new Conv2D(8, 3, padding: 1), new BatchNorm(), new Relu(), new MaxPool2D(2), new ResidualBlock(8), new SqueezeExcite(2), new Conv2D(8, 3, groups: 8), new Relu6(), new GlobalAvgPool(), new Dense(3), new Softmax());
        OnnxFile file = Onnx.Save(path, images, Tensor.Randn(2, 3, 12, 14));
        Assert.True(file.AnyBatchSize);
        Assert.True(images.IsTraining);
        Assert.Equal(["batch", "3", "12", "14"], Sizes(Graph().Single(field => field.Number is 11)));
        Assert.Equal(["batch", "3"], Sizes(Graph().Single(field => field.Number is 12)));
        images.SetTraining(false);
        Tensor input = Tensor.Randn(5, 3, 12, 14);
        Check.Close(images.Forward(input).ToArray(), Run(("input", input))["output"], 1e-5);
        Check.Close(images.Forward(input).ToArray(), Onnx.Load(path).AsModule().Forward(input), 1e-5);

        Sequential words = new(new Embedding(20, 8), new PositionalEmbedding(6), new TransformerEncoderLayer(8, 2, 16, causal: true), new LayerNorm(), new Dense(4));
        Assert.True(Onnx.Save(path, words, Tensor.FromArray([3, 1, 4, 1, 5, 9], 1, 6), wholeNumbers: true).AnyBatchSize);
        words.SetTraining(false);
        input = Tensor.FromArray([.. Enumerable.Range(0, 18).Select(i => (float) i)], 3, 6);
        Check.Close(words.Forward(input).ToArray(), Run(("input", input))["output"], 1e-5);
        OnnxModel loaded = Onnx.Load(path);
        Check.Close(words.Forward(input).ToArray(), loaded.AsModule("output").Forward(input), 1e-5);
        Assert.True(loaded.Inputs.Single() is { Name: "input", IsWhole: true, Shape: [null, 6] });
        Assert.Contains(Graph().Where(field => field.Number is 5), stored => stored.Inner.Single(field => field.Number is 8).Text == words.NamedParameters().First().Name);
    }

    /// <summary>Stretched positions come along, also if they depend on the length, because a file is made for one length of text.</summary>
    [Fact]
    public void StretchedPositionsComeBack() {
        Tensor.Seed(4);
        foreach (RotaryScaling recipe in new RotaryScaling[] { new YarnScaling(4) { OriginalLength = 3 }, new DynamicScaling(4) { OriginalLength = 3, Step = 1 } }) {
            Sequential words = new(new Embedding(20, 8), new TransformerEncoderLayer(8, 2, 16, causal: true, rotary: true, rotaryScaling: recipe, details: new LayerDetails { QueryGrowth = new QueryGrowth(0.5f, 2) }));
            Onnx.Save(path, words, Tensor.FromArray([3, 1, 4, 1, 5, 9], 1, 6), wholeNumbers: true);
            words.SetTraining(false);
            Tensor input = Tensor.FromArray([.. Enumerable.Range(0, 18).Select(i => (float) i)], 3, 6);
            Check.Close(words.Forward(input).ToArray(), Run(("input", input))["output"], 1e-5);
        }
    }

    /// <summary>Has a price and a photo as inputs, and two outputs.</summary>
    private sealed class Offer : MultiModule {
        private readonly Dense price, photo;

        public Offer() => (price, photo) = (AddChild(new Dense(4)), AddChild(new Dense(4)));

        protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
            Tensor hidden = price.Forward(inputs["price"]) + photo.Forward(inputs["photo"]);
            return new Dictionary<string, Tensor> { ["good"] = hidden.Sigmoid(), ["best"] = hidden.Max(1) };
        }
    }

    /// <summary>Names of inputs and outputs are kept.</summary>
    [Fact]
    public void SeveralInputs() {
        Offer model = new();
        Tensor price = Tensor.Randn(2, 1), photo = Tensor.Randn(2, 7);
        Onnx.Save(path, model, new Dictionary<string, Tensor> { ["price"] = price, ["photo"] = photo });
        Dictionary<string, Tensor> found = Run(("price", price), ("photo", photo));
        IReadOnlyDictionary<string, Tensor> expected = model.Forward(new Dictionary<string, Tensor> { ["price"] = price, ["photo"] = photo });
        Check.Close(expected["good"].ToArray(), found["good"], 1e-6);
        Check.Close(expected["best"].ToArray(), found["best"], 1e-6);
        OnnxModel loaded = Onnx.Load(path);
        IReadOnlyDictionary<string, Tensor> again = loaded.Forward(new Dictionary<string, Tensor> { ["price"] = price, ["photo"] = photo });
        Check.Close(expected["good"].ToArray(), again["good"], 1e-6);
        Check.Close(expected["best"].ToArray(), again["best"], 1e-6);
        Assert.Contains("price", Assert.Throws<InvalidOperationException>(() => loaded.AsModule()).Message);
        Assert.Contains("photo", Assert.Throws<ArgumentException>(() => loaded.Forward(new Dictionary<string, Tensor> { ["price"] = price })).Message);
    }

    /// <summary>What a file cannot hold gives an error instead of a wrong file, and a fixed batch size is reported with its reason.</summary>
    [Fact]
    public void RefusesWhatItCannotWrite() {
        Tensor sample = Tensor.Randn(2, 4);
        Assert.Contains("ToArray", Assert.Throws<NotSupportedException>(() => Onnx.Save(path, new Lambda(input => input * input.ToArray()[0]), sample)).Message);
        Assert.Contains("does not depend", Assert.Throws<NotSupportedException>(() => Onnx.Save(path, new Lambda(input => Tensor.FromArray(input.ToArray(), input.Shape)), sample)).Message);
        Assert.Throws<NotSupportedException>(() => Onnx.Save(path, new Lambda(input => input.Max().Item() > 1.5f ? input : input + 1f), Tensor.FromArray([2.5f, 0.5f], 2, 1)));
        Assert.Throws<ArgumentException>(() => Onnx.Save(path, new Dense(2), Tensor.Zeros(0, 4)));
        OnnxFile file = Onnx.Save(path, new Lambda(input => input - input.Mean(0, keepDim: true)), sample);
        Assert.False(file.AnyBatchSize);
        Assert.NotEmpty(file.Reason);
        Assert.Equal(["2", "4"], Sizes(Graph().Single(field => field.Number is 11)));
        Dense small = new(3);
        small.Build(sample);
        small.Quantize(NumberType.Int8);
        Assert.Contains("Quantize", Assert.Throws<NotSupportedException>(() => Onnx.Save(path, small, sample)).Message);
    }

    /// <summary>4-bit weights stay small in the file. The blocks of dense layers and tables are stored as they are, and those of transformers are rounded once more.</summary>
    [Theory]
    [InlineData(48, true)]
    [InlineData(35, false)]
    public void SavesFourBits(int features, bool hasLayer) {
        Tensor tokens = Tensor.FromArray([.. Enumerable.Range(0, 21).Select(i => (float) (i * 7 % 20))], 3, 7);
        Module[] layers = [new Embedding(20, features), .. hasLayer ? [new TransformerEncoderLayer(features, 2, 64, causal: true)] : Array.Empty<Module>(), new LayerNorm(), new Dense(20)];
        Sequential words = new(layers);
        words.Build(tokens);
        Onnx.Save(path, words, tokens, wholeNumbers: true);
        long before = new FileInfo(path).Length;
        words.Quantize(NumberType.Int4);
        Assert.True(Onnx.Save(path, words, tokens, wholeNumbers: true).AnyBatchSize);
        Assert.True(new FileInfo(path).Length < before);
        // Processors with fast 8-bit instructions round the inputs in Grove, but not in the file.
        Check.Close(words.Forward(tokens).ToArray(), Onnx.Load(path).AsModule().Forward(tokens), hasLayer ? 0.6 : 0.1);

        // Products with such weights can be loaded and saved again without any change.
        Sequential dense = new(new Dense(40), new Dense(3));
        Tensor sample = Tensor.Randn(2, 35);
        dense.Build(sample);
        dense.Quantize(NumberType.Int4);
        Onnx.Save(path, dense, sample);
        Module loaded = Onnx.Load(path).AsModule();
        float[] expected = loaded.Forward(sample).ToArray();
        Onnx.Save(path, loaded, sample);
        Check.Close(expected, Onnx.Load(path).AsModule().Forward(sample), 1e-5);
    }
}
