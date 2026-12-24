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
}
