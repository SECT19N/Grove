using Grove.Nn;
using Grove.Optim;

namespace Grove.IO.Tests;

/// <summary>Tests for saving and loading.</summary>
public sealed class CheckpointTests : IDisposable {
    readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    string At(string name) => Path.Combine(folder, name);

    static Module CreateModel() => new Sequential(new Conv2D(4, 3, padding: 1), new BatchNorm(), new Relu(), new Flatten(), new Dense(2));

    static readonly Tensor Input = Tensor.Randn(6, 1, 4, 4);
    static readonly Tensor Target = Tensor.Randn(6, 2);

    static void Train(Module model, Optimizer optimizer, int steps) {
        for (int step = 0; step < steps; step++) {
            model.ZeroGrad();
            Losses.Mse(model.Forward(Input), Target).Backward();
            optimizer.Step(model.Parameters());
        }
    }

    /// <summary>Names, shapes, values and metadata survive.</summary>
    [Fact]
    public void SafetensorsRoundTrip() {
        Dictionary<string, Tensor> tensors = new() { ["a.b"] = Check.Of([1, -2.5f, float.MaxValue, 4], 2, 2), ["scalar"] = Tensor.Full(3), ["empty"] = Tensor.Zeros(0, 5) };
        Safetensors.Save(At("a.safetensors"), tensors, new Dictionary<string, string> { ["note"] = "h\u00e9 \"x\"" });
        (Dictionary<string, Tensor> loaded, Dictionary<string, string> metadata) = Safetensors.Load(At("a.safetensors"));
        Assert.Equal("h\u00e9 \"x\"", metadata["note"]);
        Assert.Equal(tensors.Keys.Order(), loaded.Keys.Order());
        foreach ((string name, Tensor tensor) in tensors) {
            Assert.Equal(tensor.Shape, loaded[name].Shape);
            Assert.Equal(tensor.ToArray(), loaded[name].ToArray());
        }
        Assert.Single(Directory.GetFiles(folder));              // no temporary file is left
    }

    /// <summary>Other number types written by hand: half floats, bfloat16 and 64-bit integers.</summary>
    [Fact]
    public void SafetensorsOtherTypes() {
        byte[] header = """{"h":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]},"i":{"dtype":"I64","shape":[1],"data_offsets":[6,14]}}"""u8.ToArray();
        byte[] numbers = [0x00, 0x3E, 0x00, 0xC0, 0xC0, 0x3F, .. BitConverter.GetBytes(-7L)];
        File.WriteAllBytes(At("t.safetensors"), [.. BitConverter.GetBytes((long) header.Length), .. header, .. numbers]);
        Dictionary<string, Tensor> tensors = Safetensors.Load(At("t.safetensors")).Tensors;
        Assert.Equal([1.5f, -2], tensors["h"].ToArray());
        Assert.Equal([1.5f], tensors["b"].ToArray());
        Assert.Equal([-7f], tensors["i"].ToArray());
    }

    /// <summary>Names and shapes come from the start of the file. The numbers follow later, and only those that are asked for.</summary>
    [Fact]
    public void SafetensorsOneByOne() {
        Dictionary<string, Tensor> tensors = new() { ["a"] = Tensor.Randn(3, 4), ["b"] = Tensor.Randn(5), ["empty"] = Tensor.Zeros(0, 5) };
        Safetensors.Save(At("a"), tensors, new Dictionary<string, string> { ["note"] = "x" });
        Dictionary<string, WeightSource> sources = Safetensors.Sources(At("a"));
        Assert.Equal(tensors.Keys.Order(), sources.Keys.Order());
        foreach ((string name, Tensor tensor) in tensors) {
            Assert.Equal(tensor.Shape, sources[name].Shape);
            Assert.Equal(tensor.ToArray(), sources[name].Read().ToArray());
            Assert.Equal(tensor.ToArray(), sources[name].Read().ToArray());             // as often as needed
        }
        byte[] file = File.ReadAllBytes(At("a"));
        File.WriteAllBytes(At("a"), file[..^8]);
        Assert.Contains("a is not", Assert.Throws<InvalidDataException>(() => sources["b"].Read()).Message);
        Assert.Throws<InvalidDataException>(() => Safetensors.Sources(At("a")));
        File.Delete(At("a"));                                                           // no reader keeps the file open
        Assert.Throws<FileNotFoundException>(() => sources["a"].Read());
    }

    /// <summary>Damaged files give a clear error.</summary>
    [Fact]
    public void DamagedFiles() {
        Safetensors.Save(At("a"), new Dictionary<string, Tensor> { ["x"] = Tensor.Ones(100) });
        byte[] file = File.ReadAllBytes(At("a"));
        File.WriteAllBytes(At("cut"), file[..^8]);
        File.WriteAllBytes(At("junk"), [.. Enumerable.Repeat((byte) 200, 50)]);
        Assert.Throws<InvalidDataException>(() => Safetensors.Load(At("cut")));
        Assert.Throws<InvalidDataException>(() => Safetensors.Load(At("junk")));
        Assert.Throws<InvalidDataException>(() => Npy.Load(At("junk")));
    }

    /// <summary>Numpy arrays, including scalars.</summary>
    [Fact]
    public void NpyRoundTrip() {
        foreach (Tensor tensor in (Tensor[]) [Tensor.Randn(2, 3), Tensor.Arange(4), Tensor.Full(7)]) {
            Npy.Save(At("a.npy"), tensor);
            Assert.Equal(0, (File.ReadAllBytes(At("a.npy")).Length - 4 * tensor.ToArray().Length) % 64);
            Tensor loaded = Npy.Load(At("a.npy"));
            Assert.Equal(tensor.Shape, loaded.Shape);
            Assert.Equal(tensor.ToArray(), loaded.ToArray());
        }
    }

    /// <summary>Optimizers that remember different things.</summary>
    public static TheoryData<string> OptimizerNames => ["Sgd", "Adagrad", "RmsProp", "Adam", "AdamW", "Lion", "Lamb", "Adafactor", "Muon", "Adadelta", "Adamax", "NAdam", "RAdam", "EightBitAdam", "Lbfgs"];

    static Optimizer CreateOptimizer(string name) => name switch {
        "Sgd" => new Sgd(0.01f, 0.9f, weightDecay: 0.01f), "Adagrad" => new Adagrad(0.01f), "RmsProp" => new RmsProp(0.01f), "Adam" => new Adam(), "AdamW" => new AdamW(),
        "Lion" => new Lion(0.001f), "Lamb" => new Lamb(0.01f), "Adafactor" => new Adafactor(), "Muon" => new Muon(0.01f), "Adadelta" => new Adadelta(), "Adamax" => new Adamax(),
        "NAdam" => new NAdam(), "RAdam" => new RAdam(), "EightBitAdam" => new EightBitAdam(), _ => new Lbfgs(0.1f)
    };

    /// <summary>Ten steps give the same weights as five steps, saving, loading and five more.</summary>
    /// <param name="name">Optimizer to check.</param>
    [Theory]
    [MemberData(nameof(OptimizerNames))]
    public void ResumeEqualsStraight(string name) {
        Module straight = CreateModel();
        Optimizer first = CreateOptimizer(name);
        Train(straight, first, 5);
        Checkpoint.Save(At("c"), straight, first, new Dictionary<string, string> { ["epoch"] = "5" });
        Train(straight, first, 5);

        Module resumed = CreateModel();
        resumed.Build(Input);
        Optimizer second = CreateOptimizer(name);
        Assert.Equal("5", Checkpoint.Load(At("c"), resumed, second)["epoch"]);
        Train(resumed, second, 5);
        Assert.Equal(straight.Parameters().SelectMany(weight => weight.Value.ToArray()), resumed.Parameters().SelectMany(weight => weight.Value.ToArray()));
        Assert.Equal(straight.NamedBuffers().SelectMany(buffer => buffer.Value.Value.ToArray()), resumed.NamedBuffers().SelectMany(buffer => buffer.Value.Value.ToArray()));
    }

    /// <summary>Files that do not fit are refused with names, and the model stays as it was.</summary>
    [Fact]
    public void MismatchesAreNamed() {
        Module model = CreateModel();
        model.Build(Input);
        Checkpoint.Save(At("c"), model);
        Module other = new Sequential(new Conv2D(5, 3, padding: 1));
        Assert.Contains("Build", Assert.Throws<InvalidOperationException>(() => Checkpoint.Load(At("c"), other)).Message);
        other.Build(Input);
        float[] before = other.Parameters().First().Value.ToArray();
        string message = Assert.Throws<InvalidDataException>(() => Checkpoint.Load(At("c"), other)).Message;
        Assert.Contains("wrong shape: 0.weights is [4, 1, 3, 3]", message);
        Assert.Contains("not in the model: 4.bias", message);
        Assert.Equal(before, other.Parameters().First().Value.ToArray());
        Assert.Throws<InvalidDataException>(() => Checkpoint.Load(At("c"), model, new Adam()));     // saved without an optimizer
    }

    /// <summary>Groups change the step size and the weight decay.</summary>
    [Fact]
    public void ParameterGroups() {
        Parameter usual = Check.Param([1], [1], 1), slow = Check.Param([1], [1], 1), decayed = Check.Param([1], [0], 1);
        Sgd optimizer = new(0.1f);
        optimizer.SetGroup([slow], rateScale: 0.1f);
        optimizer.SetGroup([decayed], weightDecay: 0.5f);
        optimizer.Step([usual, slow, decayed]);
        Check.Close([0.9f], usual.Value);
        Check.Close([0.99f], slow.Value);
        Check.Close([0.95f], decayed.Value);
        Check.Close(0.1, optimizer.LearningRate);
        Assert.Throws<NotSupportedException>(() => new Adagrad(0.1f).SetGroup([usual], weightDecay: 1));
    }

    /// <summary>Writes a small GGUF file by hand and reads all supported types back.</summary>
    [Fact]
    public void ReadsGguf() {
        string path = Path.Combine(Directory.CreateTempSubdirectory().FullName, "model.gguf");
        byte[] half = BitConverter.GetBytes((Half) 0.5f), quarter = BitConverter.GetBytes((Half) 0.25f);
        byte[] small = new byte[12];
        small[1] = 40 | 2 << 6;                                      // group 1: scale 40. The upper two bits belong to group 5
        small[9] = 3 | 5 << 4;                                       // group 5: scale 3 + 2 * 16, lowest 5 + 1 * 16
        small[5] = 7 | 1 << 6;                                       // group 1: lowest 7
        byte[] codes = new byte[128];
        codes[0] = 9 << 4;                                           // first number of group 1
        codes[64 + 3] = 6 << 4;                                      // fourth number of group 5
        byte[] fifth = new byte[32], six = new byte[210];
        fifth[3] = 1 << 5;                                           // fourth number of group 5: 16 more
        six[64 + 32 + 5] = 11 << 4;                                  // second half, last quarter, sixth number: 11 + 2 * 16
        six[128 + 32 + 5] = 2 << 6;
        six[192 + (128 + 96) / 16] = 0xFD;                           // its scale: -3
        half.CopyTo(six, 208);
        (string Name, ulong[] Sizes, uint Type, byte[] Bytes)[] tensors = [
            ("plain", [3, 2], 0, [.. new[] { 1f, 2, 3, 4, 5, 6 }.SelectMany(BitConverter.GetBytes)]),
            ("half", [2], 1, [.. half, .. quarter]),
            ("bytes", [32, 1], 8, [.. half, .. Enumerable.Range(0, 32).Select(i => (byte) (sbyte) (i - 16))]),
            ("joined", [32, 2], 8, [.. half, .. Enumerable.Range(0, 32).Select(i => (byte) i), .. quarter, .. Enumerable.Range(0, 32).Select(i => (byte) i)]),
            ("bits", [32], 2, [.. quarter, .. Enumerable.Range(0, 16).Select(i => (byte) (i | (15 - i) << 4))]),
            ("groups", [256], 12, [.. half, .. quarter, .. small, .. codes]),
            ("five", [256], 13, [.. half, .. quarter, .. small, .. fifth, .. codes]),
            ("six", [256], 14, six),
            ("old4", [32], 3, [.. half, .. quarter, 3 | 7 << 4, .. new byte[15]]),
            ("old5", [32], 6, [.. half, 1, 0, 2, 0, 3, 7 << 4, .. new byte[14]]),
            ("old51", [32], 7, [.. half, .. quarter, 1, 0, 2, 0, 3, 7 << 4, .. new byte[14]]),
            ("other", [256], 10, new byte[84])
        ];
        using (BinaryWriter writer = new(File.Create(path))) {
            void Text(string text) { writer.Write((ulong) text.Length); writer.Write(System.Text.Encoding.UTF8.GetBytes(text)); }
            writer.Write("GGUF"u8);
            writer.Write(3u);
            writer.Write((ulong) tensors.Length);
            writer.Write(3ul);
            Text("general.name"); writer.Write(8u); Text("tiny");
            Text("general.alignment"); writer.Write(4u); writer.Write(64u);
            Text("tokens"); writer.Write(9u); writer.Write(8u); writer.Write(2ul); Text("a"); Text("bc");
            ulong offset = 0;
            foreach ((string name, ulong[] sizes, uint type, byte[] bytes) in tensors) {
                Text(name); writer.Write((uint) sizes.Length); Array.ForEach(sizes, writer.Write); writer.Write(type); writer.Write(offset);
                offset += (ulong) (bytes.Length + 63) / 64 * 64;
            }
            foreach ((_, _, _, byte[] bytes) in tensors) {
                writer.Write(new byte[(64 - writer.BaseStream.Position % 64) % 64]);
                writer.Write(bytes);
            }
        }
        using (GgufFile file = new(path)) {
            Assert.Equal("tiny", file.Metadata["general.name"]);
            Assert.Equal(["a", "bc"], (object[]) file.Metadata["tokens"]);
            Check.Close([2, 3], [1, 2, 3, 4, 5, 6], file.Load("plain"));
            Assert.Equal([0.5f, 0.25f], file.Load("half").ToArray());
            Assert.Equal([.. Enumerable.Range(0, 32).Select(i => 0.5f * (i - 16))], file.Load("bytes").ToArray());
            Assert.Equal([.. Enumerable.Range(0, 16).Select(i => 0.25f * (i - 8)), .. Enumerable.Range(0, 16).Select(i => 0.25f * (7 - i))], file.Load("bits").ToArray());
            float[] groups = file.Load("groups").ToArray();
            Assert.Equal(0, groups[0]);
            Assert.Equal(0.5f * 40 * 9 - 0.25f * 7, groups[32]);
            Assert.Equal(-0.25f * 7, groups[33]);
            Assert.Equal(0.5f * 35 * 6 - 0.25f * 21, groups[5 * 32 + 3]);
            float[] five = file.Load("five").ToArray();
            Assert.Equal(groups[..(5 * 32 + 3)], five[..(5 * 32 + 3)]);
            Assert.Equal(0.5f * 35 * 22 - 0.25f * 21, five[5 * 32 + 3]);
            float[] sixth = file.Load("six").ToArray();
            Assert.Equal(0.5f * -3 * (11 + 32 - 32), sixth[128 + 96 + 5]);
            Assert.Equal(0.5f * -3 * -32, sixth[128 + 96 + 6]);
            Assert.Equal(0, sixth[0]);
            float[] old4 = file.Load("old4").ToArray(), old5 = file.Load("old5").ToArray(), old51 = file.Load("old51").ToArray();
            Assert.Equal([0.5f * 3 + 0.25f, 0.25f, 0.5f * 7 + 0.25f], [old4[0], old4[1], old4[16]]);
            Assert.Equal([0.5f * (19 - 16), 0.5f * -16, 0.5f * (23 - 16)], [old5[0], old5[1], old5[17]]);
            Assert.Equal([0.5f * 19 + 0.25f, 0.25f, 0.5f * 23 + 0.25f], [old51[0], old51[1], old51[17]]);
            Assert.Contains("Q2_K", Assert.Throws<NotSupportedException>(() => file.Load("other")).Message);
            Assert.Throws<ArgumentException>(() => file.Load("nothing"));
            Check.Close([3], [4, 5, 6], file.LoadPart("plain", 1));
            Assert.Equal([.. Enumerable.Range(0, 32).Select(i => 0.25f * i)], file.LoadPart("joined", 1).ToArray());
            Assert.Throws<ArgumentException>(() => file.LoadPart("half", 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => file.LoadPart("joined", 2));
        }
        byte[] all = File.ReadAllBytes(path);
        foreach (int length in new[] { 3, 20, 60, 200, 700 }) {
            File.WriteAllBytes(path, all[..length]);
            Assert.Throws<InvalidDataException>(() => new GgufFile(path));
        }
    }
}
