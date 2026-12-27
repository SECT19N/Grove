using Grove.Core;
using Grove.Data;
using Grove.Nn;
using Grove.Optim;
using Buffer = Grove.Core.Buffer;

namespace Grove.Train;

/// <summary>What a <see cref="LearningRateFinder"/> saw.</summary>
/// <param name="Rates">Tried learning rates, rising.</param>
/// <param name="Losses">Smoothed loss at each rate.</param>
/// <param name="Suggestion">A good first choice: the rate at which the loss fell fastest.</param>
public sealed record RateTrial(IReadOnlyList<double> Rates, IReadOnlyList<double> Losses, double Suggestion);

/// <summary>Finds a learning rate by a short training during which the rate rises from tiny to huge. Too low hardly changes the loss, and too high makes it explode.</summary>
/// <remarks>Use it for a new network or new data, before the first long run. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="LearningRateFinder" /></example>
public static class LearningRateFinder {
    const double Smoothing = 0.9;

    /// <summary>Runs the trial. The model gets its old weights back afterwards.</summary>
    /// <param name="model">Model to train.</param>
    /// <param name="loss">What to make small.</param>
    /// <param name="optimizer">Creates the kind of optimizer you want to use, such as () => new AdamW(). Only the trial uses it.</param>
    /// <param name="data">Training batches. They are repeated if there are too few.</param>
    /// <param name="lowest">First rate.</param>
    /// <param name="highest">Last rate. The trial ends earlier when the loss explodes.</param>
    /// <param name="steps">Number of updates.</param>
    /// <returns>The rates, the losses and a suggestion.</returns>
    public static RateTrial Run(Module model, Loss loss, Func<Optimizer> optimizer, DataLoader data, double lowest = 1e-6, double highest = 1, int steps = 100) {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 10);
        if (lowest <= 0 || highest <= lowest) {
            throw new ArgumentOutOfRangeException(nameof(lowest), lowest, "The lowest rate must be above 0 and below the highest.");
        }
        if (data.BatchCount is 0) {
            throw new ArgumentException("The training data has no batches.", nameof(data));
        }
        const double Explosion = 4;
        int epoch = data.Epoch;
        bool wasTraining = model.IsTraining;
        Answers.Build(model, data);
        (Parameter Weight, Tensor Value)[] weights = [.. model.Parameters().Select(weight => (weight, weight.Value))];
        (Buffer Buffer, Tensor Value)[] buffers = [.. model.NamedBuffers().Select(entry => (entry.Value, entry.Value.Value))];
        List<double> rates = [], losses = [];
        double average = 0, best = double.PositiveInfinity;
        Optimizer trial = optimizer();
        model.SetTraining(true);
        try {
            foreach (Sample batch in Enumerable.Repeat(data, steps).SelectMany(repeated => repeated).Take(steps)) {
                double rate = lowest * Math.Pow(highest / lowest, rates.Count / (steps - 1.0));
                model.ZeroGrad();
                Tensor value = Answers.Of(model, batch).Loss(loss);
                average = Smoothing * average + (1 - Smoothing) * value.Item();
                double smooth = average / (1 - Math.Pow(Smoothing, rates.Count + 1));
                if (!double.IsFinite(smooth) || (rates.Count > steps / 10 && smooth > Explosion * best)) {
                    break;
                }
                best = Math.Min(best, smooth);
                rates.Add(rate);
                losses.Add(smooth);
                value.Backward();
                trial.LearningRate = (float) rate;
                trial.Step([.. model.Parameters().Where(parameter => parameter.Grad is not null)]);
            }
        } finally {
            model.ZeroGrad();
            foreach ((Parameter weight, Tensor value) in weights) {
                weight.Value = value;
            }
            foreach ((Buffer buffer, Tensor value) in buffers) {
                buffer.Value = value;
            }
            model.SetTraining(wasTraining);
            data.Epoch = epoch;
        }
        if (rates.Count < 5) {
            throw new InvalidOperationException("The loss exploded at once. Try a smaller lowest rate, and check the data for undefined numbers.");
        }
        return new RateTrial(rates, losses, Steepest(rates, losses));
    }

    /// <summary>Rate at which the loss fell fastest, looking only at the part before the lowest loss. The smoothed loss follows the real one some steps later, so the answer lies that many steps earlier.</summary>
    static double Steepest(List<double> rates, List<double> losses) {
        const int Reach = 2;
        int lowest = losses.IndexOf(losses.Min()), found = Reach;
        double steepest = 0;
        for (int i = Reach; i + Reach <= lowest; i++) {
            double change = losses[i + Reach] - losses[i - Reach];
            if (change < steepest) {
                (steepest, found) = (change, i);
            }
        }
        return rates[Math.Max(0, found - (int) Math.Round(Smoothing / (1 - Smoothing)))];
    }
}
