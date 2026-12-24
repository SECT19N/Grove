using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Samples;

/// <summary>The whole flow in a few lines: data, split, model, training, prediction.</summary>
static class SpiralSample {
    /// <summary>Runs the sample.</summary>
    public static void Run() {
        Tensor.Seed(1);
        TensorDataset data = SyntheticData.Spirals(new Random(1), pointsPerClass: 300, classes: 3);
        Subset<Sample>[] parts = DatasetSplit.Random(data, new Random(1), 0.8, 0.2);
        Trainer trainer = new(Networks.Mlp([64, 64], outputs: 3), new CrossEntropyLoss(), new AdamW(0.01f), new TrainingOptions {
            Epochs = 40, Metrics = [new Accuracy()], Callbacks = [new PrintProgress()]
        });
        trainer.Fit(new DataLoader(parts[0], 32, shuffle: true), new DataLoader(parts[1], 64));
        Tensor scores = trainer.Predict(Tensor.FromArray([0.5f, 0], 1, 2));
        Console.WriteLine($"The point (0.5, 0) belongs to arm {scores.Argmax(1).Item()}.");
    }
}
