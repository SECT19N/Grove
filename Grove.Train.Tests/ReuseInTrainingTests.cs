using Grove.Data;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train.Tests;

/// <summary>Whole trainings give exactly the same weights with and without reused arrays.</summary>
public class ReuseInTrainingTests {
    private static readonly Dictionary<string, Func<(Module Model, Tensor Inputs, Tensor Targets)>> Networks = new() {
        ["gpt"] = () => Texts(new Gpt(50, Small)),
        ["llama with accumulated gradients"] = () => Texts(new Gpt(50, Small, modern: true, keyValueHeads: 2)),
        ["lora"] = () => Adapted(learnLength: false),
        ["dora"] = () => Adapted(learnLength: true),
        ["cnn"] = () => (Grove.Models.Networks.Cnn(4), Tensor.Randn(24, 3, 16, 16), Classes(24)),
        ["lstm"] = () => (new Sequential(new Lstm(16), new Flatten(), new Dense(4)), Tensor.Randn(24, 9, 5), Classes(24))
    };

    private static TransformerOptions Small => new() { Features = 32, Heads = 4, Layers = 2, MaxLength = 24, Dropout = 0.1f };

    public static TheoryData<string> Names => [.. Networks.Keys];

    private static Tensor Classes(int count) => Tensor.FromArray([.. Enumerable.Range(0, count).Select(i => (float) (i * 7 % 4))], count);

    private static (Module, Tensor, Tensor) Texts(Gpt model) {
        Tensor tokens = (Tensor.Rand(24, 17) * 49).Floor();
        return (model, tokens.Slice(1, 0, 16), tokens.Slice(1, 1, 17));
    }

    private static (Module, Tensor, Tensor) Adapted(bool learnLength) {
        (Module model, Tensor inputs, Tensor targets) = Texts(new Gpt(50, Small, modern: true));
        model.Predict(inputs);
        Adapters.Add(model, name => name.Contains("attention"), learnLength: learnLength);
        return (model, inputs, targets);
    }

    private static float[][] Train(string name, bool reuse) {
        bool before = Arrays.IsOn;
        Arrays.IsOn = reuse;
        try {
            Tensor.Seed(5);
            (Module model, Tensor inputs, Tensor targets) = Networks[name]();
            DataLoader loader = new(new TensorDataset(inputs, targets), 6, shuffle: true);
            List<EpochResult> history = new Trainer(model, new CrossEntropyLoss(), new AdamW(0.01f), new TrainingOptions { Epochs = 3, ClipNorm = 1, AccumulationSteps = name.Contains("accumulated") ? 2 : 1, AverageDecay = 0.9f }).Fit(loader);
            return [[.. history.Select(epoch => (float) epoch.TrainingLoss)], .. model.Parameters().Select(parameter => parameter.Value.ToArray())];
        } finally {
            Arrays.IsOn = before;
        }
    }

    /// <param name="name">Kind of network.</param>
    [Theory]
    [MemberData(nameof(Names))]
    public void TheWeightsAreTheSame(string name) {
        float[][] expected = Train(name, reuse: false);
        Assert.All(expected, values => Assert.All(values, value => Assert.True(float.IsFinite(value))));
        Assert.Equal(expected, Train(name, reuse: true));
        Assert.Equal(0, Arrays.FreeBytes);
    }
}
