using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train.Tests;

/// <summary>Tests for the training loop.</summary>
public sealed class TrainerTests : IDisposable {
    readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    string At(string name) => Path.Combine(folder, name);

    static readonly TensorDataset Data = SyntheticData.Moons(new Random(1), 60);

    static DataLoader Load(int batchSize = 16, int seed = 3) => new(Data, batchSize, shuffle: true, seed: seed);

    static Module CreateModel(int seed = 5, float dropout = 0) {
        Tensor.Seed(seed);
        Module model = new Sequential(new Dense(16), new BatchNorm(), new Relu(), new Dropout(dropout), new Dense(2));
        model.Build(Tensor.Zeros(1, 2));
        return model;
    }

    static float[] Weights(Module model) => [.. model.Parameters().SelectMany(weight => weight.Value.ToArray())];

    sealed class StopAfter(int epoch) : Callback {
        public override void OnEpochEnd(Trainer trainer, EpochResult result) => trainer.StopRequested |= result.Epoch >= epoch;
    }

    /// <summary>A small network learns two moons, and prediction and evaluation agree with that.</summary>
    [Fact]
    public void LearnsMoons() {
        Module model = CreateModel();
        Accuracy accuracy = new();
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.02f), new TrainingOptions { Epochs = 100, Metrics = [accuracy], Schedule = Schedulers.WarmupCosine(0.02, 10) });
        List<EpochResult> history = trainer.Fit(Load(), new DataLoader(Data, 50));
        Assert.Equal(100, history.Count);
        Assert.True(history[^1].Metrics["accuracy"] > 0.97, $"accuracy {history[^1].Metrics["accuracy"]}");
        Assert.True(history[^1].TrainingLoss < history[0].TrainingLoss / 3);
        Check.Close(history[^1].Metrics["accuracy"], ClassificationMetrics.Accuracy(trainer.Predict(Data.Inputs, 7), Data.Targets), 1e-6);
        Assert.True(model.IsTraining);
    }

    /// <summary>Stopping after two epochs and continuing gives the same weights as one long run, with dropout, averaging, momentum and shuffling.</summary>
    [Fact]
    public void ResumeEqualsStraight() {
        TrainingOptions options = new() { Epochs = 5, AverageDecay = 0.9f, ClipNorm = 1, AccumulationSteps = 2, Schedule = Schedulers.WarmupCosine(0.02, 5) };
        Module straight = CreateModel(dropout: 0.3f);
        Trainer whole = new(straight, new CrossEntropyLoss(), new Adam(), options);
        List<EpochResult> history = whole.Fit(Load(), Load());

        string path = At("c.safetensors");
        new Trainer(CreateModel(dropout: 0.3f), new CrossEntropyLoss(), new Adam(), options with { CheckpointPath = path, Callbacks = [new StopAfter(2)] }).Fit(Load(), Load());
        // The stop is part of the saved state, so clear it as a user with a changed plan would: with a copy that was not stopped.
        Dictionary<string, Tensor> tensors = Safetensors.Load(path).Tensors;
        Dictionary<string, string> metadata = Safetensors.Load(path).Metadata;
        Assert.Equal("True", metadata["stopped"]);
        metadata["stopped"] = "False";
        Safetensors.Save(path, tensors, metadata);
        Module resumed = new Sequential(new Dense(16), new BatchNorm(), new Relu(), new Dropout(0.3f), new Dense(2));     // not built yet
        Trainer second = new(resumed, new CrossEntropyLoss(), new Adam(), options with { CheckpointPath = path, Resume = true });
        List<EpochResult> rest = second.Fit(Load(), Load());

        Assert.Equal([3, 4, 5], rest.Select(result => result.Epoch));
        Assert.Equal(Weights(straight), Weights(resumed));
        Assert.Equal(history[^1].ValidationLoss, rest[^1].ValidationLoss);
        whole.UseAverage();
        second.UseAverage();
        Assert.Equal(Weights(straight), Weights(resumed));
    }

    /// <summary>Two half batches give the same update as one whole batch.</summary>
    [Fact]
    public void AccumulationActsLikeALargerBatch() {
        Module Create() {
            Tensor.Seed(5);
            Module model = new Sequential(new Dense(8, Activations.Tanh), new Dense(2));
            model.Build(Tensor.Zeros(1, 2));
            return model;
        }
        Module large = Create(), small = Create();
        new Trainer(large, new CrossEntropyLoss(), new Sgd(0.1f), new TrainingOptions { Epochs = 2 }).Fit(Load(20));
        new Trainer(small, new CrossEntropyLoss(), new Sgd(0.1f), new TrainingOptions { Epochs = 2, AccumulationSteps = 2 }).Fit(Load(10));
        Check.Close(Weights(large), Weights(small), 1e-5);
    }

    /// <summary>Early stopping, saving the best model, lowering the rate and the log file.</summary>
    [Fact]
    public void Callbacks() {
        Module model = CreateModel();
        Sgd optimizer = new(0);                                    // nothing improves without steps
        SaveBest best = new(At("best"), "accuracy", higherIsBetter: true);
        StringWriter output = new();
        Trainer trainer = new(model, new CrossEntropyLoss(), optimizer, new TrainingOptions {
            Epochs = 20, Metrics = [new Accuracy()], Callbacks = [new EarlyStopping(patience: 3, smallestChange: 10), best, new CsvLog(At("log.csv")), new PrintProgress(output)]
        });
        Assert.Equal(5, trainer.Fit(Load(), Load()).Count);        // the first epoch is the best, then 3 tolerated ones and the last
        Assert.Equal(5, CsvTable.Load(At("log.csv")).RowCount);
        Assert.Contains("epoch 5  loss", output.ToString());
        Module copy = CreateModel(seed: 9);
        Checkpoint.Load(At("best"), copy);
        Check.Close(best.Best!.Value, ClassificationMetrics.Accuracy(new Trainer(copy, new CrossEntropyLoss(), optimizer).Predict(Data.Inputs), Data.Targets), 1e-6);

        Sgd falling = new(1e-6f);
        new Trainer(CreateModel(), new CrossEntropyLoss(), falling, new TrainingOptions { Epochs = 5, Callbacks = [new LowerRateOnPlateau(0.5f, patience: 1, metric: "zero")], Metrics = [new ConfusionMetric("zero", 2, _ => 0)] }).Fit(Load());
        Check.Close(0.25e-6, falling.LearningRate, 1e-9);
    }

    /// <summary>A diverging loss and a cancelled run stop at once.</summary>
    [Fact]
    public void StopsOnTrouble() {
        Trainer trainer = new(CreateModel(), new MseLoss(), new Sgd(1e30f), new TrainingOptions { Epochs = 3 });
        DataLoader pairs = new(new TensorDataset(Data.Inputs, Data.Inputs), 16);
        Assert.Contains("learning rate", Assert.Throws<InvalidOperationException>(() => trainer.Fit(pairs)).Message);
        Assert.Throws<OperationCanceledException>(() => trainer.Fit(pairs, cancellation: new CancellationToken(true)));
    }

    /// <summary>Mixed batches train against shares while validation uses plain ids.</summary>
    [Fact]
    public void MixUpTraining() {
        DataLoader mixed = new(Data, 20, shuffle: true, batchTransform: new MixUp(2).Apply);
        List<EpochResult> history = new Trainer(CreateModel(), new SoftCrossEntropyLoss(), new Adam(0.02f), new TrainingOptions { Epochs = 15, Metrics = [new Accuracy()] }).Fit(mixed, Load());
        Assert.True(history[^1].Metrics["accuracy"] > 0.85);
    }

    /// <summary>The adapter starts without effect, trains only itself and can be merged.</summary>
    [Fact]
    public void LoraTrainsOnlyTheCorrection() {
        foreach ((Module layer, Tensor input) in new (Module, Tensor)[] { (new Dense(3, Activations.Tanh), Tensor.Randn(4, 5)), (new Conv2D(3, 3), Tensor.Randn(2, 2, 5, 5)) }) {
            Tensor before = layer.Forward(input);
            LoraLayer adapter = new(layer, rank: 2);
            Check.Close(before.ToArray(), adapter.Forward(input), 1e-6);
            float[] frozen = Weights(layer);
            Adam optimizer = new(0.05f);
            for (int step = 0; step < 5; step++) {
                adapter.ZeroGrad();
                adapter.Forward(input).Square().Mean().Backward();
                optimizer.Step(adapter.Parameters());
            }
            Assert.Equal(frozen, Weights(layer));
            Tensor adapted = adapter.Forward(input);
            Assert.True((adapted - before).Abs().Mean().Item() > 1e-3);
            Check.Close(adapted.ToArray(), adapter.Merge().Forward(input), 1e-5);
            Check.Close(adapted.ToArray(), adapter.Forward(input), 1e-5);
        }
    }

    /// <summary>Layers that adapters must work with, each with an input.</summary>
    public static IEnumerable<object[]> Adaptable => new[] { "attention", "feedForward", "swiGlu", "conv", "embedding" }.SelectMany(name => new object[][] { [name, false], [name, true] });

    static (Module Model, Tensor Input) CreateAdaptable(string name) => name switch {
        "attention" => (new MultiHeadAttention(4, 2, causal: true, keyValueHeads: 1), Tensor.Randn(2, 3, 4)),
        "feedForward" => (new FeedForward(4, 6), Tensor.Randn(2, 3, 4)),
        "swiGlu" => (new SwiGlu(4, 6), Tensor.Randn(2, 3, 4)),
        "conv" => (new Conv2D(4, 3, groups: 2), Tensor.Randn(2, 2, 5, 5)),
        _ => (new Embedding(7, 4), Tensor.FromArray([0, 3, 6, 3], 2, 2))
    };

    /// <summary>LoRA and DoRA start without effect, have right gradients, train only themselves, and stay the same when merged or saved.</summary>
    [Theory]
    [MemberData(nameof(Adaptable))]
    public void AdaptersFitEveryLayer(string layer, bool learnLength) {
        Tensor.Seed(3);
        (Module model, Tensor input) = CreateAdaptable(layer);
        Tensor before = model.Forward(input), wanted = Tensor.Randn(before.Shape);
        float[] original = Weights(model);
        IReadOnlyList<string> names = Adapters.Add(model, _ => true, rank: 2, learnLength: learnLength);
        Check.Close(before.ToArray(), model.Forward(input), 1e-5);
        Assert.Equal(names.Count * (learnLength ? 3 : 2), model.Parameters().Count(parameter => parameter.IsTrainable));

        Adam optimizer = new(0.05f);
        Tensor Loss() => (model.Forward(input) - wanted).Square().Mean();
        double first = Loss().Item();
        for (int step = 0; step < 20; step++) {
            model.ZeroGrad();
            Loss().Backward();
            optimizer.Step([.. model.Parameters().Where(parameter => parameter.Grad is not null)]);
        }
        Assert.True(Loss().Item() < 0.98 * first);

        model.ZeroGrad();
        Loss().Backward();
        foreach ((string name, Parameter parameter) in model.NamedParameters().Where(entry => entry.Value.IsTrainable).ToArray()) {
            float[] values = parameter.Value.ToArray(), gradient = parameter.Grad.ToArray();
            int place = Array.IndexOf(gradient, gradient.MaxBy(Math.Abs));
            double At(float change) {
                float[] moved = [.. values];
                moved[place] += change;
                parameter.Value = Tensor.FromArray(moved, parameter.Value.Shape);
                return Loss().Item();
            }
            double numeric = (At(0.002f) - At(-0.002f)) / 0.004;
            parameter.Value = Tensor.FromArray(values, parameter.Value.Shape);
            Assert.True(Math.Abs(numeric - gradient[place]) < 0.01 * Math.Abs(numeric) + 1e-3, $"{name}: {gradient[place]} instead of {numeric}");
        }

        Tensor adapted = model.Forward(input);
        string path = Path.Combine(Directory.CreateTempSubdirectory().FullName, "adapter.safetensors");
        Adapters.Save(path, model);
        Assert.All(Safetensors.Load(path).Tensors.Keys, name => Assert.Contains(names, weight => name.StartsWith(weight + ".")));
        Adapters.Remove(model);
        Assert.Equal(original, Weights(model));
        Check.Close(before.ToArray(), model.Forward(input), 1e-6);
        Adapters.Load(path, model);
        Check.Close(adapted.ToArray(), model.Forward(input), 1e-6);
        Adapters.Load(path, model);                                  // a second time replaces the first
        Assert.Equal(names.Count, model.Adapters().Count());
        Adapters.Merge(model);
        Assert.Empty(model.Adapters());
        Check.Close(adapted.ToArray(), model.Forward(input), 1e-4);
        Assert.Equal(original.Length, Weights(model).Length);
    }

    /// <summary>Packed layers give almost the same results, need less memory, survive saving, and can still be adapted (QLoRA).</summary>
    [Theory]
    [InlineData(NumberType.Float16, 0.002), InlineData(NumberType.BFloat16, 0.02), InlineData(NumberType.Int8, 0.03), InlineData(NumberType.Int4, 0.35), InlineData(NumberType.Nf4, 0.35), InlineData(NumberType.Ternary, 3)]
    public void PackedLayers(NumberType type, double error) {
        string path = Path.Combine(Directory.CreateTempSubdirectory().FullName, "packed.safetensors");
        foreach (string layer in new[] { "attention", "feedForward", "swiGlu", "conv", "embedding" }) {
            Tensor.Seed(4);
            (Module model, Tensor input) = CreateAdaptable(layer);
            Tensor before = model.Forward(input);
            model.Quantize(type);
            Tensor packed = model.Forward(input);
            Assert.True((packed - before).Abs().Mean().Item() <= error * before.Abs().Mean().Item(), $"{layer}: {(packed - before).Abs().Mean().Item()}");

            Checkpoint.Save(path, model);
            (Module other, _) = CreateAdaptable(layer);
            other.Build(input);
            Checkpoint.Load(path, other);
            Assert.All(other.NamedParameters().Where(entry => entry.Value.Shape.Length > 1), entry => Assert.Equal(type, entry.Value.Packed?.Type));
            Assert.Equal(packed.ToArray(), other.Forward(input).ToArray());

            float[] stored = Weights(model);
            Adapters.Add(model, _ => true, rank: 2);
            Check.Close(packed.ToArray(), model.Forward(input), 1e-5);
            Tensor wanted = Tensor.Randn(packed.Shape);
            Adam optimizer = new(0.05f);
            Tensor Loss() => (model.Forward(input) - wanted).Square().Mean();
            double first = Loss().Item();
            for (int step = 0; step < 20; step++) {
                model.ZeroGrad();
                Loss().Backward();
                optimizer.Step([.. model.Parameters().Where(parameter => parameter.Grad is not null)]);
            }
            Assert.True(Loss().Item() < 0.98 * first);
            Adapters.Remove(model);
            Assert.Equal(stored, Weights(model));

            model.Quantize(NumberType.Float32);
            model.Freeze(false);
            Assert.All(model.Parameters(), parameter => Assert.True(parameter.IsTrainable && parameter.Packed is null));
        }
    }

    /// <summary>Different types in one model, and ternary weights that were trained as such.</summary>
    [Fact]
    public void MixedTypesAndTernaryTraining() {
        Tensor.Seed(1);
        Module model = new Sequential(new Dense(32, Activations.Relu), new QuantizationAware(new Dense(32, Activations.Relu), NumberType.Ternary), new Dense(2));
        Trainer trainer = new(model, new CrossEntropyLoss(), new Adam(0.02f), new TrainingOptions { Epochs = 30, Metrics = [new Accuracy()] });
        double accuracy = trainer.Fit(Load())[^1].Metrics["accuracy"];
        Assert.True(accuracy > 0.85, $"{accuracy}");
        model.Quantize(name => name.StartsWith("1.") ? NumberType.Ternary : name.StartsWith("0.") ? NumberType.Float16 : NumberType.Int8);
        Assert.Equal([NumberType.Float16, null, NumberType.Ternary, null, NumberType.Int8, null], model.Parameters().Select(parameter => parameter.Packed?.Type));
        Assert.InRange(trainer.Test(Load()).Metrics["accuracy"], accuracy - 0.02, 1);
        Assert.Throws<InvalidOperationException>(() => new Dense(2).Quantize(NumberType.Int8));
    }

    /// <summary>A new head is saved together with the adapters, normal checkpoints hold everything, and files that do not fit change nothing.</summary>
    [Fact]
    public void AdapterFiles() {
        Tensor input = Tensor.Randn(2, 1, 8, 8);
        VisionTransformer Create() {
            VisionTransformer model = new(3, 4, new TransformerOptions { Features = 8, Heads = 2, Layers = 2 });
            model.Build(input);
            model.SetTraining(false);
            return model;
        }
        VisionTransformer model = Create();
        Assert.Throws<ArgumentException>(() => Adapters.Add(model, _ => false));
        Assert.Equal(8, Adapters.Add(model, name => name.Contains("attention."), rank: 2).Count);
        foreach (Parameter parameter in model.NamedParameters().Where(entry => entry.Name.StartsWith("head.") || entry.Name.EndsWith(".up")).Select(entry => entry.Value).ToArray()) {
            parameter.IsTrainable = true;
            parameter.Value = Tensor.Randn(parameter.Value.Shape);
        }
        string folder = Directory.CreateTempSubdirectory().FullName, small = Path.Combine(folder, "small.safetensors"), all = Path.Combine(folder, "all.safetensors");
        Adapters.Save(small, model);
        Checkpoint.Save(all, model);
        Assert.Contains("head.weights", Safetensors.Load(small).Tensors.Keys);
        Assert.Equal(18, Safetensors.Load(small).Tensors.Count);

        VisionTransformer other = Create();
        Adapters.Add(other, name => name.Contains("attention."), rank: 2);
        Checkpoint.Load(all, other);
        Check.Close(model.Forward(input).ToArray(), other.Forward(input), 1e-6);

        VisionTransformer wrong = new(3, 4, new TransformerOptions { Features = 12, Heads = 2, Layers = 2 });
        wrong.Build(input);
        Assert.Contains("wrong shape", Assert.Throws<InvalidDataException>(() => Adapters.Load(small, wrong)).Message);
        Assert.Empty(wrong.Adapters());
        Assert.True(wrong.Parameters().All(parameter => parameter.IsTrainable));
        Assert.Throws<InvalidDataException>(() => Adapters.Load(all, other));
    }

    /// <summary>Rounded weights use few values, and the gradient ignores the rounding.</summary>
    [Fact]
    public void QuantizationAwareTraining() {
        Tensor values = Tensor.Randn(50).TrackGradient();
        Tensor rounded = QuantizationAware.Round(values, 3);
        Assert.True(rounded.ToArray().Select(value => MathF.Round(value, 4)).Distinct().Count() <= 8);
        (rounded * 2f).Sum().Backward();
        Check.Close(Tensor.Full(2, 50).ToArray(), values.Grad!);
        Module model = new Sequential(new QuantizationAware(new Dense(16, Activations.Relu), 4), new QuantizationAware(new Dense(2), 4));
        List<EpochResult> history = new Trainer(model, new CrossEntropyLoss(), new Adam(0.02f), new TrainingOptions { Epochs = 30, Metrics = [new Accuracy()] }).Fit(Load());
        Assert.True(history[^1].Metrics["accuracy"] > 0.85);
    }

    /// <summary>The wanted share of weights is gone at the end.</summary>
    [Fact]
    public void GradualPruning() {
        Module model = CreateModel();
        new Trainer(model, new CrossEntropyLoss(), new Adam(0.02f), new TrainingOptions { Epochs = 10, Callbacks = [new PruneGradually(0.5f)] }).Fit(Load());
        float[] weights = model.NamedParameters().First(entry => entry.Name is "0.weights").Value.Value.ToArray();
        Assert.Equal(16, weights.Count(value => value is 0));
    }

    /// <summary>The usual accuracy looks for the classes where the loss does.</summary>
    [Fact]
    public void FitMeasuresAModelWithAScoreForEveryToken() {
        // Four classes and four places, so that the wrong dimension would fit as well.
        Random random = new(1);
        Tensor tokens = Tensor.FromArray([.. Enumerable.Range(0, 32 * 4).Select(_ => (float) random.Next(4))], 32, 4);
        Module model = new Sequential(new Embedding(4, 16), new Dense(4));
        EpochResult last = model.Fit(tokens, tokens, new CrossEntropyLoss(), epochs: 30, optimizer: new AdamW(0.05f), quiet: true)[^1];
        Check.Close(1, last.TrainingMetrics["accuracy"]);
    }

    /// <summary>Padding must not count as a wrong answer.</summary>
    [Fact]
    public void FitDoesNotMeasureWhatTheLossSkips() {
        Tensor tokens = Tensor.Zeros(8, 3);
        Tensor targets = Tensor.FromArray([.. Enumerable.Range(0, 8).SelectMany(_ => new float[] { 0, -1, -1 })], 8, 3);
        Module model = new Sequential(new Embedding(2, 8), new Dense(2));
        EpochResult last = model.Fit(tokens, targets, new CrossEntropyLoss(ignoreIndex: -1), epochs: 20, optimizer: new AdamW(0.05f), quiet: true)[^1];
        Check.Close(1, last.TrainingMetrics["accuracy"]);
    }
}
