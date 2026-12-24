using Grove.IO;
using Grove.Nn;

namespace Grove.Models.Tests;

/// <summary>Tests for foreign weights and for using parts of a network. None of them needs a download.</summary>
public class PretrainedTests {
    /// <summary>Tensors as torchvision names them, for a tiny ResNet with one block in each of two stages.</summary>
    static Dictionary<string, Tensor> TinyWeights() {
        Dictionary<string, Tensor> tensors = [];
        void Add(string name, params int[] shape) => tensors[name] = Tensor.Randn(shape);
        void AddNorm(string name, int size) {
            Add(name + ".weight", size);
            Add(name + ".bias", size);
            Add(name + ".running_mean", size);
            tensors[name + ".running_var"] = Tensor.Rand(size) + 1f;
            tensors[name + ".num_batches_tracked"] = Tensor.Full(7);
        }
        Add("conv1.weight", 4, 3, 7, 7);
        AddNorm("bn1", 4);
        foreach ((int stage, int inputs, int outputs) in ((int, int, int)[]) [(1, 4, 4), (2, 4, 8)]) {
            Add($"layer{stage}.0.conv1.weight", outputs, inputs, 3, 3);
            AddNorm($"layer{stage}.0.bn1", outputs);
            Add($"layer{stage}.0.conv2.weight", outputs, outputs, 3, 3);
            AddNorm($"layer{stage}.0.bn2", outputs);
        }
        Add("layer2.0.downsample.0.weight", 8, 4, 1, 1);
        AddNorm("layer2.0.downsample.1", 8);
        Add("fc.weight", 5, 8);
        Add("fc.bias", 5);
        return tensors;
    }

    static T WithFile<T>(Dictionary<string, Tensor> tensors, Func<string, T> use) {
        string path = Path.GetTempFileName();
        try {
            Safetensors.Save(path, tensors);
            return use(path);
        } finally {
            File.Delete(path);
        }
    }

    /// <summary>Every tensor lands in the right place, with and without the head.</summary>
    [Fact]
    public void LoadsForeignNames() {
        Dictionary<string, Tensor> file = TinyWeights();
        Sequential whole = WithFile(file, path => Pretrained.ResNet([1, 1], head: true, path, 4, 5));
        Assert.Equal(["colors", "stem", "stage1", "stage2", "pool", "head"], whole.Children.Select(child => child.Name));
        Dictionary<string, Tensor> loaded = whole.NamedParameters().ToDictionary(entry => entry.Name, entry => entry.Value.Value);
        Assert.Equal(file["layer2.0.conv2.weight"].ToArray(), loaded["stage2.0.second.0.weights"].ToArray());
        Assert.Equal(file["layer2.0.downsample.1.bias"].ToArray(), loaded["stage2.0.shortcut.1.shift"].ToArray());
        Assert.Equal(file["bn1.running_var"].ToArray(), whole.NamedBuffers().Single(entry => entry.Name is "stem.1.runningVariance").Value.Value.ToArray());
        Assert.Equal(file["fc.weight"].ToArray(), loaded["head.weights"].ToArray());

        Sequential features = WithFile(file, path => Pretrained.ResNet([1, 1], head: false, path, 4, 5));
        whole.SetTraining(false);
        features.SetTraining(false);
        Tensor image = Tensor.Rand(2, 3, 32, 32);
        Assert.Equal([2, 8], features.Forward(image).Shape);
        Check.Close([.. whole.WithoutLast().Forward(image).ToArray()], features.Forward(image).ToArray());
    }

    /// <summary>All problems are named, and the model stays as it was.</summary>
    [Fact]
    public void NamesEveryProblem() {
        Module model = new Sequential(new Dense(2), new Dense(1));
        model.Build(Tensor.Zeros(1, 3));
        float[] before = model.Parameters().First().Value.ToArray();
        Dictionary<string, Tensor> tensors = new() { ["0.weights"] = Tensor.Zeros(2, 3), ["0.bias"] = Tensor.Zeros(3), ["1.weights"] = Tensor.Zeros(1, 2), ["other"] = Tensor.Zeros(1) };
        string message = Assert.Throws<InvalidDataException>(() => WeightMap.Load(tensors, model, name => name)).Message;
        Assert.Contains("missing: 1.bias", message);
        Assert.Contains("wrong shape: 0.bias is [3]", message);
        Assert.Contains("not in the model: other", message);
        Assert.Equal(before, model.Parameters().First().Value.ToArray());
        Assert.Throws<InvalidOperationException>(() => WeightMap.Load(tensors, new Dense(1), name => null));
    }

    /// <summary>Parts share weights with the whole, and fixed parts do not change at all during training, not even their averages.</summary>
    [Fact]
    public void PartsAndFreezing() {
        Sequential model = Sequential.Named(("first", new Sequential(new Dense(4), new BatchNorm())), ("second", new Sequential(new Dense(4), new BatchNorm())), ("head", new Dense(1)));
        model.Build(Tensor.Zeros(1, 3));
        Sequential part = model.Until("second");
        Assert.Equal(["first", "second"], part.Children.Select(child => child.Name));
        Assert.Same(model.Parameters().First(), part.Parameters().First());
        Assert.Same(model["head"], model.Children[^1].Value);
        Assert.Contains("first, second, head", Assert.Throws<ArgumentException>(() => model.Until("third")).Message);
        Assert.Throws<ArgumentException>(() => Sequential.Named(("a", new Relu()), ("a", new Relu())));

        model.FreezeUntil("first");
        float[] Buffers(string name) => [.. model[name].NamedBuffers().SelectMany(entry => entry.Value.Value.ToArray())];
        float[] first = Buffers("first"), second = Buffers("second");
        model.Forward(Tensor.Randn(8, 3)).Square().Mean().Backward();
        Assert.Equal(first, Buffers("first"));
        Assert.NotEqual(second, Buffers("second"));
        Assert.All(model["first"].Parameters(), parameter => Assert.Null(parameter.Grad));
        Assert.All(model["second"].Parameters(), parameter => Assert.NotNull(parameter.Grad));
    }
}
