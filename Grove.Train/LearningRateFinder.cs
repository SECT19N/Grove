using Grove.Core;
using Grove.Data;
using Grove.Nn;
using Grove.Optim;
using Buffer = Grove.Core.Buffer;

namespace Grove.Train;

/// <summary>What a <see cref="LearningRateFinder"/> saw.</summary>
/// <param name="Rates">Tried learning rates, rising.</param>
/// <param name="Losses">Smoothed loss at each rate.</param>
/// <param name="Suggestion">A good first choice, or null if the loss never fell clearly. Then no tried rate made the model learn within the trial.</param>
public sealed record RateTrial(IReadOnlyList<double> Rates, IReadOnlyList<double> Losses, double? Suggestion);

/// <summary>Finds a learning rate by a short training during which the rate rises from tiny to huge. Too low hardly changes the loss, and too high makes it explode.</summary>
/// <remarks>
/// <para>Use it for a new network or new data, before the first long run.</para>
/// <para>There is no suggestion if the loss does not fall by clearly more than it differs between batches. This happens with small batches, and with networks that learn little at first.
/// Try more steps or larger batches. If that does not help, the network itself may be hard to train, for example because of many <see cref="Sigmoid"/> layers in a row.</para>
/// <para>More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="LearningRateFinder" /></example>
public static class LearningRateFinder {
    const double Smoothing = 0.9;

    /// <summary>Slopes are measured over this many powers of ten to each side of a rate.</summary>
    const double Reach = 0.8;

    /// <summary>A fall counts only if it is this many times larger than its standard error. Differences between batches rarely get there.</summary>
    const double Certainty = 5;

    /// <summary>The suggestion stays this far below the rate with the lowest loss, because the loss is about to rise there.</summary>
    const double Margin = 5;

    /// <summary>Runs the trial. The model gets its old weights back afterwards.</summary>
    /// <param name="model">Model to train.</param>
    /// <param name="loss">What to make small.</param>
    /// <param name="optimizer">Creates the kind of optimizer you want to use, such as () => new AdamW(). Only the trial uses it.</param>
    /// <param name="data">Training batches. They are repeated if there are too few.</param>
    /// <param name="lowest">First rate.</param>
    /// <param name="highest">Last rate. The trial ends earlier when the loss explodes.</param>
    /// <param name="steps">Number of updates. Use more for small batches and for networks that start slowly.</param>
    /// <returns>The rates, the losses and a suggestion, if there is one.</returns>
    public static RateTrial Run(Module model, Loss loss, Func<Optimizer> optimizer, DataLoader data, double lowest = 1e-6, double highest = 1, int steps = 200) {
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
        List<double> rates = [], losses = [], measured = [];
        double average = 0, best = double.PositiveInfinity;
        Optimizer trial = optimizer();
        model.SetTraining(true);
        try {
            foreach (Sample batch in Enumerable.Repeat(data, steps).SelectMany(repeated => repeated).Take(steps)) {
                double rate = lowest * Math.Pow(highest / lowest, rates.Count / (steps - 1.0));
                model.ZeroGrad();
                Tensor value = Answers.Of(model, batch).Loss(loss);
                double current = value.Item();
                average = Smoothing * average + (1 - Smoothing) * current;
                double smooth = average / (1 - Math.Pow(Smoothing, rates.Count + 1));
                if (!double.IsFinite(smooth) || (rates.Count > steps / 10 && smooth > Explosion * best)) {
                    break;
                }
                best = Math.Min(best, smooth);
                rates.Add(rate);
                losses.Add(smooth);
                measured.Add(current);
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
        return new RateTrial(rates, losses, Suggest(rates, measured));
    }

    /// <summary>The rate at which the loss fell fastest, but well below the rate with the lowest loss. Uses straight lines through the unsmoothed losses, because a running average hardly smooths its first values.</summary>
    static double? Suggest(List<double> rates, List<double> losses) {
        int reach = Math.Clamp((int) Math.Round(Reach / Math.Log10(rates[1] / rates[0])), 3, Math.Max(3, losses.Count / 4));     // short trials need shorter lines
        double lowest = double.PositiveInfinity, steepest = 0;
        int bottom = 0;
        List<(int Index, double Slope)> falls = [];
        for (int i = reach; i + reach < losses.Count; i++) {
            (double middle, double slope, double error) = Line(losses, i, reach);
            if (middle < lowest) {
                (lowest, bottom) = (middle, i);
            }
            if (slope < -Certainty * error) {
                falls.Add((i, slope));
            }
        }
        int? found = null;
        foreach ((int index, double slope) in falls) {
            if (index <= bottom && slope < steepest) {
                (steepest, found) = (slope, index);
            }
        }
        return found is int best ? Math.Max(rates[0], Math.Min(rates[best], rates[bottom] / Margin)) : null;
    }

    /// <summary>Fits a line to the losses around a step.</summary>
    /// <returns>Height of the line at the step, its slope per step, and the standard error of the slope.</returns>
    static (double Middle, double Slope, double Error) Line(List<double> losses, int center, int reach) {
        double middle = 0, slope = 0, spread = 0, rest = 0;
        int count = 2 * reach + 1;
        for (int offset = -reach; offset <= reach; offset++) {
            middle += losses[center + offset] / count;
            slope += offset * losses[center + offset];
            spread += offset * offset;
        }
        slope /= spread;
        for (int offset = -reach; offset <= reach; offset++) {
            double miss = losses[center + offset] - middle - slope * offset;
            rest += miss * miss;
        }
        return (middle, slope, Math.Sqrt(rest / (count - 2) / spread));
    }
}
