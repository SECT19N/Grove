using Grove.Core;
using Grove.Nn;

namespace Grove.Diagnostics;

/// <summary>The loss around the trained weights. Two random directions stand for the many thousand real ones, so it is a picture to compare models with and not a proof.</summary>
/// <remarks>Use it to compare two trained models, or to explain training. It takes many predictions, so give it one batch and not the whole dataset. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="LossLandscape" /></example>
/// <param name="Losses">Loss at each point of the grid. The trained weights are in the middle.</param>
/// <param name="Reach">Distance from the middle to the edge. 1 moves each filter by its own length.</param>
public sealed record LossLandscape(double[,] Losses, double Reach) {
    /// <summary>Measures the loss on a grid. The weights are the same again afterwards. It runs the model points times points times.</summary>
    /// <param name="model">Trained model.</param>
    /// <param name="loss">Loss to measure.</param>
    /// <param name="inputs">A few hundred samples are enough.</param>
    /// <param name="targets">Their targets.</param>
    /// <param name="random">Chooses the directions. Use the same seed to compare two models.</param>
    /// <param name="points">Points along each side. An odd number has the trained weights exactly in the middle.</param>
    /// <param name="reach">Distance from the middle to the edge.</param>
    /// <returns>The landscape.</returns>
    public static LossLandscape Compute(Module model, Loss loss, Tensor inputs, Tensor targets, Random random, int points = 25, double reach = 1) {
        ArgumentOutOfRangeException.ThrowIfLessThan(points, 3);
        if (points % 2 is 0) {
            throw new ArgumentException("Use an odd number of points, so that one of them is the trained model.", nameof(points));
        }
        // Biases and the weights of normalization layers stay as they are.
        (Parameter Weight, Tensor Value, Tensor First, Tensor Second)[] weights = [.. model.NamedParameters()
            .Where(entry => IsMainWeight(entry.Name, entry.Value)).Select(entry => (entry.Value, entry.Value.Value, Direction(entry.Value.Value, random), Direction(entry.Value.Value, random)))];
        if (weights.Length is 0) {
            throw new InvalidOperationException("The model has no weights yet. Run or build it first.");
        }
        double[,] losses = new double[points, points];
        bool wasTraining = model.IsTraining;
        model.SetTraining(false);
        try {
            using IDisposable pause = Autograd.NoGrad();
            for (int row = 0; row < points; row++) {
                for (int column = 0; column < points; column++) {
                    float down = (float) (reach * (2.0 * row / (points - 1) - 1)), across = (float) (reach * (2.0 * column / (points - 1) - 1));
                    foreach ((Parameter weight, Tensor value, Tensor first, Tensor second) in weights) {
                        weight.Value = value + across * first + down * second;
                    }
                    losses[row, column] = loss.Compute(model.Forward(inputs), targets).Item();
                }
            }
        } finally {
            foreach ((Parameter weight, Tensor value, _, _) in weights) {
                weight.Value = value;
            }
            model.SetTraining(wasTraining);
        }
        return new LossLandscape(losses, reach);
    }

    /// <summary>True for the weights that mix inputs, and false for biases and for the scales of normalization layers.</summary>
    /// <param name="name">Full name of the weight.</param>
    /// <param name="parameter">The weight.</param>
    /// <returns>Whether it is a main weight.</returns>
    public static bool IsMainWeight(string name, Parameter parameter) => parameter.Shape.Length > 1 && name.Split('.')[^1] is not ("scale" or "shift" or "bias");

    /// <summary>A random step in which each filter is as long as the filter it is added to. Without this, networks with large weights would look flatter than they are.</summary>
    static Tensor Direction(Tensor weights, Random random) {
        float[] values = weights.ToArray(), step = new float[values.Length];
        int size = values.Length / weights.Size(0);
        for (int start = 0; start < values.Length; start += size) {
            double own = 0, chosen = 0;
            for (int i = start; i < start + size; i++) {
                step[i] = (float) (Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
                own += (double) values[i] * values[i];
                chosen += (double) step[i] * step[i];
            }
            float scale = chosen > 0 ? (float) Math.Sqrt(own / chosen) : 0;
            for (int i = start; i < start + size; i++) {
                step[i] *= scale;
            }
        }
        return Tensor.FromArray(step, weights.Shape);
    }
}
