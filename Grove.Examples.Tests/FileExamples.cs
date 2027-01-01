namespace Grove.Examples.Tests;

public class FileExamples : Example {
    [Fact]
    public void Whole() {
        #region ModelFile
        Module model = Networks.Mlp([32], 3);
        model.Build(Tensor.Zeros(1, 4));
        ModelFile.Save("flowers.safetensors", model, new Dictionary<string, string> { ["classes"] = "rose,tulip,lily" });

        // In another program. The file knows the structure, so no code for the network is needed.
        SavedModel saved = ModelFile.Open("flowers.safetensors");
        Tensor scores = saved.Model.Predict(Tensor.Randn(1, 4));
        string best = saved.Notes["classes"].Split(',')[(int) scores.Argmax(1).Item()];
        #endregion
        Assert.Contains(best, new[] { "rose", "tulip", "lily" });
        Tensor input = Tensor.Randn(2, 4);
        Check.Close(model.Predict(input).ToArray(), saved.Model.Predict(input));
    }

    [Fact]
    public void Weights() {
        #region Checkpoint
        Module model = Networks.Mlp([32], 3);
        AdamW optimizer = new();
        model.Build(Tensor.Zeros(1, 4));
        Checkpoint.Save("weights.safetensors", model, optimizer);  // with the optimizer, training can go on later

        Module same = Networks.Mlp([32], 3);  // the structure comes from your code
        same.Build(Tensor.Zeros(1, 4));  // and the weights must exist before loading
        Checkpoint.Load("weights.safetensors", same);
        #endregion
        Tensor input = Tensor.Randn(2, 4);
        Check.Close(model.Predict(input).ToArray(), same.Predict(input));
    }

    [Fact]
    public void NumPy() {
        #region Npy
        Npy.Save("table.npy", Tensor.Arange(6).Reshape(2, 3));  // in Python: numpy.load("table.npy")
        Tensor table = Npy.Load("table.npy");  // also reads what numpy.save wrote
        #endregion
        Check.Close([2, 3], [0, 1, 2, 3, 4, 5], table);
    }

    [Fact]
    public void Tensors() {
        #region Safetensors
        Safetensors.Save("vectors.safetensors", new Dictionary<string, Tensor> { ["photos"] = Tensor.Randn(10, 64), ["labels"] = Tensor.Arange(10) });

        Dictionary<string, Tensor> tensors = Safetensors.Load("vectors.safetensors").Tensors;
        Tensor photos = tensors["photos"];  // [10, 64]
        #endregion
        Assert.Equal([10, 64], photos.Shape);
    }

    [Fact]
    public void SafetensorsOneByOne() {
        #region SafetensorsSources
        Safetensors.Save("large.safetensors", new Dictionary<string, Tensor> { ["first"] = Tensor.Randn(10, 64), ["second"] = Tensor.Randn(64, 5) });

        foreach ((string name, WeightSource weight) in Safetensors.Sources("large.safetensors")) {
            Console.WriteLine($"{name}: [{string.Join(", ", weight.Shape)}]");      // known without reading the numbers
            float largest = weight.Read().Max().Item();                              // only this tensor is in memory
        }
        #endregion
        Assert.Equal([64, 5], Safetensors.Sources("large.safetensors")["second"].Shape);
    }

    [Fact]
    public void Export() {
        #region Onnx
        Module model = Networks.LeNet(10);
        OnnxFile file = Onnx.Save("digits.onnx", model, Tensor.Zeros(1, 1, 28, 28));  // an example input gives the sizes
        Console.WriteLine($"{file.Operations} steps, any batch size: {file.AnyBatchSize}");
        #endregion
        Assert.True(File.Exists("digits.onnx"));
        Assert.True(file.AnyBatchSize);
    }

    [Fact]
    public void Import() {
        Tensor.Seed(1);
        Module original = Networks.LeNet(10);
        Onnx.Save("other.onnx", original, Tensor.Zeros(1, 1, 28, 28));
        #region OnnxLoad
        OnnxModel model = Onnx.Load("other.onnx");  // from PyTorch or another program
        foreach (OnnxSlot input in model.Inputs) {
            Console.WriteLine($"{input.Name}: {string.Join(" x ", input.Shape.Select(size => size?.ToString() ?? "any"))}");
        }
        IReadOnlyDictionary<string, Tensor> outputs = model.Forward(new Dictionary<string, Tensor> { ["input"] = Tensor.Zeros(2, 1, 28, 28) });

        Module network = model.AsModule();  // simpler with only one input, for example for a trainer
        Tensor scores = network.Forward(Tensor.Zeros(2, 1, 28, 28));
        #endregion
        original.SetTraining(false);
        Check.Close(original.Forward(Tensor.Zeros(2, 1, 28, 28)).ToArray(), scores, 1e-5);
        Check.Close(scores.ToArray(), outputs["output"]);
    }

    [Fact]
    public void OtherNames() {
        #region WeightMap
        // A file from another program calls the layer "encoder.fc".
        Safetensors.Save("other.safetensors", new Dictionary<string, Tensor> { ["encoder.fc.weight"] = Tensor.Ones(3, 4), ["encoder.fc.bias"] = Tensor.Zeros(3) });

        Sequential model = Sequential.Named(("dense", new Dense(3)));
        model.Build(Tensor.Zeros(1, 4));
        WeightMap.Load("other.safetensors", model, WeightMap.Rules(("^encoder\\.fc", "dense"), ("weight$", "weights")));
        #endregion
        Check.Close([4, 4, 4], model.Forward(Tensor.Ones(1, 4)));
    }
}
