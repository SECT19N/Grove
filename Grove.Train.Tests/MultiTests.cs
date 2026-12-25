using Grove.Data;
using Grove.Diagnostics;
using Grove.IO;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train.Tests;

/// <summary>Tests for models with several inputs and outputs.</summary>
public class MultiTests {
    /// <summary>Reads two inputs. The sum needs both of them.</summary>
    sealed class Adder : MultiModule {
        private readonly Module left, right, sum, sign;

        public Adder() {
            left = AddChild(new Dense(16, Activations.Tanh), "left");
            right = AddChild(new Dense(16, Activations.Tanh), "right");
            sum = AddChild(new Dense(1), "sum");
            sign = AddChild(new Dense(2), "sign");
        }

        protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
            Tensor joined = left.Forward(inputs["left"]) + right.Forward(inputs["right"]);
            return new Dictionary<string, Tensor> { ["sum"] = sum.Forward(joined), ["sign"] = sign.Forward(joined) };
        }
    }

    static Dictionary<string, Tensor> Named(string first, Tensor firstValue, string second, Tensor secondValue) => new() { [first] = firstValue, [second] = secondValue };

    static ListDataset<Sample> CreateData(int count) {
        Random random = new(1);
        return new ListDataset<Sample>([.. Enumerable.Range(0, count).Select(_ => {
            float a = random.NextSingle() * 2 - 1, b = random.NextSingle() * 2 - 1;
            return (Sample) new MultiSample(Named("left", Check.Of([a], 1), "right", Check.Of([b], 1)), Named("sum", Check.Of([a + b], 1), "sign", Tensor.Full(a + b > 0 ? 1 : 0)));
        })]);
    }

    static MultiLoss CreateLoss() => new(("sum", new MseLoss(), 1), ("sign", new CrossEntropyLoss(), 0.3f));

    /// <summary>Both outputs are learned, and prediction in parts gives the same as the scores say.</summary>
    [Fact]
    public void LearnsBothOutputsFromBothInputs() {
        Tensor.Seed(1);
        ListDataset<Sample> data = CreateData(200);
        Adder model = new();
        Trainer trainer = new(model, CreateLoss(), new AdamW(0.02f), new TrainingOptions { Epochs = 40, Metrics = [new OutputMetric("sign", new Accuracy())] });
        EpochResult last = trainer.Fit(new DataLoader(data, 20, shuffle: true, workers: 2), new DataLoader(data, 50))[^1];
        Assert.True(last.Metrics["sign accuracy"] > 0.95, $"accuracy {last.Metrics["sign accuracy"]}");
        MultiSample all = (MultiSample) Collate.Stack([.. Enumerable.Range(0, 200).Select(i => data[i])]);
        IReadOnlyDictionary<string, Tensor> predicted = trainer.Predict(all.Inputs, batchSize: 70);
        Assert.Equal([200, 1], predicted["sum"].Shape);
        Assert.True(Losses.Mse(predicted["sum"], all.Targets["sum"]).Item() < 0.01f);
        Check.Close(last.Metrics["sign accuracy"], ClassificationMetrics.Accuracy(predicted["sign"], all.Targets["sign"]), 1e-6);
    }

    /// <summary>The short form reports the accuracy of each class, and mixing works during training.</summary>
    [Fact]
    public void ShortFormAndMixing() {
        Tensor.Seed(1);
        ListDataset<Sample> data = CreateData(200);
        MultiLoss loss = new(("sum", new MseLoss(), 1), ("sign", new SoftCrossEntropyLoss(), 0.3f));
        DataLoader mixed = new(data, 20, shuffle: true, batchTransform: new MixUp(1) { OtherClasses = new Dictionary<string, int> { ["sign"] = 2 } }.Apply);
        Adder model = new();
        EpochResult last = model.Fit(mixed, loss, 30, new DataLoader(data, 50), new AdamW(0.02f), quiet: true)[^1];
        Assert.True(last.Metrics["sign accuracy"] > 0.9, $"accuracy {last.Metrics["sign accuracy"]}");
        Check.Close(last.Metrics["sign accuracy"], model.Evaluate(data, loss).Metrics["sign accuracy"], 1e-6);
    }

    /// <summary>The loss is the weighted sum, and outputs without a loss do not count.</summary>
    [Fact]
    public void LossAddsUpWithWeights() {
        Dictionary<string, Tensor> predictions = Named("a", Check.Of([1, 3], 2), "b", Check.Of([2, 2], 2)), targets = Named("a", Check.Of([0, 0], 2), "b", Check.Of([0, 0], 2));
        Check.Close(5 + 0.5 * 4, new MultiLoss(("a", new MseLoss(), 1), ("b", new MseLoss(), 0.5f)).Compute(predictions, targets).Item(), 1e-5);
        Check.Close(5, new MultiLoss(("a", new MseLoss(), 1)).Compute(predictions, targets).Item(), 1e-5);
        Assert.Contains("a, b", Assert.Throws<ArgumentException>(() => new MultiLoss(("c", new MseLoss(), 1)).Compute(predictions, targets)).Message);
    }

    /// <summary>Code that only knows plain samples changes the main input, and the names see that change.</summary>
    [Fact]
    public void PlainChangesReachTheMainInput() {
        FunctionTransform twice = new((tensor, _) => 2 * tensor);
        Sample sample = new MultiSample(Named("photo", Check.Of([1], 1), "row", Check.Of([5], 1)), Named("x", Tensor.Full(0), "y", Tensor.Full(1)));
        MultiSample main = (MultiSample) twice.OnInput()(sample, new Random(1)), other = (MultiSample) twice.OnInput("row")(sample, new Random(1));
        Assert.Equal((2f, 5f), (main.Inputs["photo"].Item(), main.Inputs["row"].Item()));
        Assert.Equal((1f, 10f), (other.Inputs["photo"].Item(), other.Inputs["row"].Item()));
        Assert.Throws<ArgumentException>(() => twice.OnInput("nothing")(sample, new Random(1)));
    }

    /// <summary>Padding works for each input on its own.</summary>
    [Fact]
    public void BatchesPadEachInput() {
        Sample Create(int length) => new MultiSample(Named("text", Tensor.Ones(length), "row", Tensor.Ones(3)), Named("a", Tensor.Full(1), "b", Tensor.Ones(length)));
        MultiSample batch = (MultiSample) Collate.Pad(inputValue: 7)([Create(2), Create(4)]);
        Assert.Equal([1, 1, 7, 7, 1, 1, 1, 1], batch.Inputs["text"].ToArray());
        Assert.Equal([2, 3], batch.Inputs["row"].Shape);
        Assert.Equal([1, 1, -100, -100, 1, 1, 1, 1], batch.Targets["b"].ToArray());
    }

    /// <summary>Mistakes are explained instead of training on half of the data.</summary>
    [Fact]
    public void MismatchesGiveClearErrors() {
        DataLoader named = new(CreateData(4), 2), plain = new(new TensorDataset(Tensor.Ones(4, 1), Tensor.Ones(4, 1)), 2);
        string Message(Module model, Loss loss, DataLoader data, params Metric[] metrics)
            => Assert.Throws<ArgumentException>(() => new Trainer(model, loss, new Sgd(0.1f), new TrainingOptions { Epochs = 1, Metrics = metrics }).Fit(data)).Message;
        Assert.Contains("left, right", Message(new Dense(1), new MseLoss(), named));
        Assert.Contains("MultiSample", Message(new Adder(), CreateLoss(), plain));
        Assert.Contains("MultiLoss", Message(new Adder(), new MseLoss(), named));
        Assert.Contains("OutputMetric", Message(new Adder(), CreateLoss(), named, new Accuracy()));
        Assert.Contains("'size'", Message(new Adder(), CreateLoss(), named, new OutputMetric("size", new Accuracy())));
        Assert.Throws<NotSupportedException>(() => new Adder().Forward(Tensor.Ones(1, 1)));
    }

    /// <summary>Summary, rate finder and saved files work with named inputs too.</summary>
    [Fact]
    public void OtherToolsHandleNamedInputs() {
        Tensor.Seed(2);
        Adder model = new();
        DataLoader data = new(CreateData(60), 10);
        Assert.True(LearningRateFinder.Run(model, CreateLoss(), () => new AdamW(), data).Suggestion > 0);
        Dictionary<string, Tensor> inputs = Named("left", Tensor.Ones(1, 1), "right", Tensor.Ones(1, 1));
        ModelSummary summary = model.Summary(inputs);
        Assert.Equal(["", "left", "right", "sum", "sign"], summary.Layers.Select(layer => layer.Name));
        string path = Path.GetTempFileName();
        try {
            Checkpoint.Save(path, model);
            Adder loaded = new();
            loaded.Build(inputs);
            Checkpoint.Load(path, loaded);
            Assert.Equal(model.Forward(inputs)["sum"].Item(), loaded.Forward(inputs)["sum"].Item());
        } finally {
            File.Delete(path);
        }
    }
}
