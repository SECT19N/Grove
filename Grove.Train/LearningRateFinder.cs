using Grove.Core;
using Grove.Data;
using Grove.Nn;
using Grove.Optim;
using Buffer = Grove.Core.Buffer;

namespace Grove.Train;

/// <summary>What a <see cref="LearningRateFinder"/> saw.</summary>
/// <param name="Rates">Learning rates of the first sweep, rising. Empty if there was none.</param>
/// <param name="Losses">Smoothed loss at each rate of the sweep.</param>
/// <param name="Suggestion">The rate that learned most, or null if no rate clearly made the model better.</param>
/// <param name="Runs">The short trainings that were compared, from the lowest rate to the highest.</param>
public sealed record RateTrial(IReadOnlyList<double> Rates, IReadOnlyList<double> Losses, double? Suggestion, IReadOnlyList<RateRun> Runs);

/// <summary>A short training with one learning rate.</summary>
/// <param name="Rate">The learning rate.</param>
/// <param name="Losses">Loss of each batch. The list ends early if the loss was no longer a number.</param>
/// <param name="WasDropped">Whether other rates were better after the first round.</param>
public sealed record RateRun(double Rate, IReadOnlyList<double> Losses, bool WasDropped);

/// <summary>How long a <see cref="LearningRateFinder"/> tries. The usual values suit most models.</summary>
/// <remarks>Use <see cref="ShareOf"/> to spend a part of the whole training on it. Longer trials help with small batches and with networks that start slowly.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="RateTrialOptions" /></example>
public sealed record RateTrialOptions {
    const double SmallestScale = 0.5;

    /// <summary>Updates of the first sweep, during which the rate rises. It finds the range to look at.</summary>
    public int SweepSteps { get; init; } = 200;

    /// <summary>Number of rates to compare. They are spread evenly on a logarithmic scale between the lowest and the highest one.</summary>
    public int Rates { get; init; } = 6;

    /// <summary>Lowest rate to compare, or null to let the sweep decide. If you set the highest one too, there is no sweep.</summary>
    public double? LowestRate { get; init; }

    /// <summary>Highest rate to compare, or null for the last one of the sweep before the loss explodes.</summary>
    public double? HighestRate { get; init; }

    /// <summary>Updates that every rate gets.</summary>
    public int FirstSteps { get; init; } = 40;

    /// <summary>Number of rates that train on after that.</summary>
    public int Kept { get; init; } = 3;

    /// <summary>Further updates for each of these.</summary>
    public int SecondSteps { get; init; } = 80;

    /// <summary>Updates of the whole trial. It can end earlier when a loss explodes.</summary>
    public int Updates => (NeedsSweep ? SweepSteps : 0) + Rates * FirstSteps + Kept * SecondSteps;

    /// <summary>Spends a share of the whole training on the trial. All steps grow or shrink alike.</summary>
    /// <param name="totalUpdates">Updates of the training that you plan: batches per epoch times epochs.</param>
    /// <param name="share">Part of it for the trial, such as 0.05. Very small trials would only measure chance, so there are always at least half of the usual steps.</param>
    /// <returns>The options.</returns>
    public static RateTrialOptions ShareOf(int totalUpdates, double share) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(totalUpdates);
        if (share is not (> 0 and <= 1)) {
            throw new ArgumentOutOfRangeException(nameof(share), share, "The share must be above 0 and at most 1.");
        }
        RateTrialOptions usual = new();
        double scale = Math.Max(SmallestScale, totalUpdates * share / usual.Updates);
        return usual with { SweepSteps = Scaled(usual.SweepSteps), FirstSteps = Scaled(usual.FirstSteps), SecondSteps = Scaled(usual.SecondSteps) };

        int Scaled(int steps) => (int) Math.Round(steps * scale);
    }

    internal bool NeedsSweep => LowestRate is null || HighestRate is null;

    internal void Check() {
        const int Fewest = 10;
        ArgumentOutOfRangeException.ThrowIfLessThan(SweepSteps, Fewest);
        ArgumentOutOfRangeException.ThrowIfLessThan(FirstSteps, Fewest);
        ArgumentOutOfRangeException.ThrowIfLessThan(SecondSteps, Fewest);
        ArgumentOutOfRangeException.ThrowIfLessThan(Rates, 2);
        ArgumentOutOfRangeException.ThrowIfLessThan(Kept, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(Kept, Rates);
        if (LowestRate is not (null or > 0 and < double.PositiveInfinity) || HighestRate is not (null or > 0 and < double.PositiveInfinity) || LowestRate >= HighestRate) {
            throw new ArgumentException($"The rates to compare must be above 0, and the lowest one below the highest, but they are {LowestRate} and {HighestRate}.");
        }
    }
}

/// <summary>Finds a learning rate by trying several. A sweep from tiny to huge rates finds the range, and short trainings from the same start compare the rates in it.</summary>
/// <remarks>
/// <para>Use it for a new network or new data, before the first long run. It takes 680 updates, or as many as you set in <see cref="RateTrialOptions"/>.</para>
/// <para>The best rate of a short training is a good start, but not always the best one for a long training.</para>
/// <para>There is no suggestion if no rate makes the model clearly better than it was. Try a longer trial or larger batches. If that does not help, the network itself may be hard to train, for example because of many <see cref="Sigmoid"/> layers in a row.</para>
/// <para>More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="LearningRateFinder" /></example>
public static class LearningRateFinder {
    const double Smoothing = 0.9;

    /// <summary>Slopes are measured over this many powers of ten to each side of a rate.</summary>
    const double Reach = 0.8;

    /// <summary>A change counts only if it is this many times larger than its standard error. Differences between batches rarely get there.</summary>
    const double Certainty = 5;

    /// <summary>The sweep points this far below the rate with the lowest loss, because the loss is about to rise there.</summary>
    const double Margin = 5;

    /// <summary>The comparison starts this far below the rate that the sweep points to.</summary>
    const double Below = 3;

    /// <summary>If the sweep points nowhere, the comparison covers this range below its last rate.</summary>
    const double Wide = 3e4;

    /// <summary>Part of a round, at its end, whose mean loss decides.</summary>
    const double Tail = 0.375;

    /// <summary>The best rate must lower the loss by at least this part.</summary>
    const double SmallestGain = 0.01;

    /// <summary>Runs the trial. The model gets its old weights back afterwards.</summary>
    /// <param name="model">Model to train.</param>
    /// <param name="loss">What to make small.</param>
    /// <param name="optimizer">Creates the kind of optimizer you want to use, such as () => new AdamW(). It must create a new one with every call. Only the trial uses them.</param>
    /// <param name="data">Training batches. They are repeated if there are too few.</param>
    /// <param name="lowest">First rate of the sweep.</param>
    /// <param name="highest">Last rate of the sweep. It ends earlier when the loss explodes.</param>
    /// <param name="options">Length of the trial, or null for the usual one.</param>
    /// <returns>What was tried, and a suggestion, if there is one.</returns>
    public static RateTrial Run(Module model, Loss loss, Func<Optimizer> optimizer, DataLoader data, double lowest = 1e-6, double highest = 1, RateTrialOptions? options = null) {
        options ??= new RateTrialOptions();
        options.Check();
        if (lowest <= 0 || highest <= lowest) {
            throw new ArgumentOutOfRangeException(nameof(lowest), lowest, "The lowest rate must be above 0 and below the highest.");
        }
        if (data.BatchCount is 0) {
            throw new ArgumentException("The training data has no batches.", nameof(data));
        }
        int epoch = data.Epoch, skip = data.Skip;
        bool wasTraining = model.IsTraining;
        Answers.Build(model, data);
        State start = State.Of(model);
        model.SetTraining(true);
        try {
            (List<double> rates, List<double> smooth, List<double> losses) = options.NeedsSweep
                ? Sweep(model, loss, optimizer(), Batches(data, epoch, 0, options.SweepSteps), lowest, highest, options.SweepSteps) : ([], [], []);
            (double first, double last) = Range(options, rates, losses, lowest);
            List<Candidate> runs = [.. Enumerable.Range(0, options.Rates).Select(i => new Candidate(first * Math.Pow(last / first, i / (options.Rates - 1.0))))];
            List<Candidate> best = [];
            foreach (Candidate run in runs) {
                start.Restore();
                run.Optimizer = optimizer();
                run.Train(model, loss, Batches(data, epoch, 0, options.FirstSteps), options.FirstSteps);
                run.State = State.Of(model);
                best = [.. best.Append(run).OrderBy(candidate => candidate.Score)];
                if (best.Count > options.Kept) {
                    best[^1].Forget();                          // only the best ones need memory
                    best.RemoveAt(best.Count - 1);
                }
            }
            foreach (Candidate run in best.Where(run => double.IsFinite(run.Score))) {
                run.State!.Restore();
                run.Train(model, loss, Batches(data, epoch, options.FirstSteps, options.SecondSteps), options.SecondSteps);
                run.Forget();
            }
            Candidate winner = best.MinBy(run => run.Score)!;
            start.Restore();
            double? suggestion = double.IsFinite(winner.Score) && IsBetter(model, loss, winner, data, epoch, options) ? winner.Rate : null;
            return new RateTrial(rates, smooth, suggestion, [.. runs.Select(run => new RateRun(run.Rate, run.Losses, !best.Contains(run)))]);
        } finally {
            model.ZeroGrad();
            start.Restore();
            model.SetTraining(wasTraining);
            (data.Epoch, data.Skip) = (epoch, skip);
        }
    }

    /// <summary>Lowest and highest rate to compare. What the user set comes first, then what the sweep found.</summary>
    static (double First, double Last) Range(RateTrialOptions options, List<double> rates, List<double> losses, double lowest) {
        double last = options.HighestRate ?? rates[^1];
        if (options.LowestRate is double chosen) {
            return chosen < last ? (chosen, last) : throw new InvalidOperationException($"The loss exploded at a rate of {last:G2}, below the lowest rate to compare, {chosen:G2}. Set a smaller one.");
        }
        double first = Math.Max(lowest, Suggest(rates, losses) / Below ?? last / Wide);
        return (first < last ? first : last / Wide, last);              // the user can choose a highest rate below what the sweep found
    }

    /// <summary>The same batches each time, without keeping them in memory.</summary>
    static IEnumerable<Sample> Batches(DataLoader data, int epoch, int first, int count) {
        (data.Epoch, data.Skip) = (epoch + first / data.BatchCount, first % data.BatchCount);
        return Enumerable.Repeat(data, count).SelectMany(repeated => repeated).Take(count);
    }

    static double Update(Module model, Loss loss, Optimizer optimizer, Sample batch, double rate) {
        model.ZeroGrad();
        Tensor value = Answers.Of(model, batch).Loss(loss);
        double current = value.Item();
        if (double.IsFinite(current)) {
            value.Backward();
            optimizer.LearningRate = (float) rate;
            optimizer.Step([.. model.Parameters().Where(parameter => parameter.Grad is not null)]);
        }
        return current;
    }

    /// <summary>One training during which the rate rises. Too low hardly changes the loss, and too high makes it explode.</summary>
    static (List<double> Rates, List<double> Smooth, List<double> Losses) Sweep(Module model, Loss loss, Optimizer optimizer, IEnumerable<Sample> batches, double lowest, double highest, int steps) {
        const double Explosion = 4;
        List<double> rates = [], smooth = [], losses = [];
        double average = 0, best = double.PositiveInfinity;
        foreach (Sample batch in batches) {
            double rate = lowest * Math.Pow(highest / lowest, rates.Count / (steps - 1.0));
            double current = Update(model, loss, optimizer, batch, rate);
            average = Smoothing * average + (1 - Smoothing) * current;
            double corrected = average / (1 - Math.Pow(Smoothing, rates.Count + 1));
            if (!double.IsFinite(corrected) || (rates.Count > steps / 10 && corrected > Explosion * best)) {
                break;
            }
            best = Math.Min(best, corrected);
            rates.Add(rate);
            smooth.Add(corrected);
            losses.Add(current);
        }
        return rates.Count >= 5 ? (rates, smooth, losses)
            : throw new InvalidOperationException("The loss exploded at once. Try a smaller lowest rate, and check the data for undefined numbers.");
    }

    /// <summary>Whether a run ended clearly below the losses of the untouched model on the same batches.</summary>
    static bool IsBetter(Module model, Loss loss, Candidate run, DataLoader data, int epoch, RateTrialOptions options) {
        int count = TailOf(options.SecondSteps), first = options.FirstSteps + options.SecondSteps - count;
        List<double> before = [];
        using (Autograd.NoGrad()) {
            foreach (Sample batch in Batches(data, epoch, first, count)) {
                before.Add(Answers.Of(model, batch).Loss(loss).Item());
            }
        }
        double[] gains = [.. before.Zip(run.Losses.Skip(first), (old, now) => old - now)];
        double gain = gains.Average(), error = Math.Sqrt(gains.Sum(value => (value - gain) * (value - gain)) / (count - 1) / count);
        return gain > Certainty * error && gain > SmallestGain * Math.Abs(before.Average());
    }

    static int TailOf(int steps) => Math.Max(3, (int) Math.Round(steps * Tail));

    /// <summary>Where the sweep points to: the rate at which the loss fell fastest, but well below the rate with the lowest loss. Uses straight lines through the unsmoothed losses, because a running average hardly smooths its first values.</summary>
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

    /// <summary>Weights and averages of a model at one moment.</summary>
    sealed class State {
        private readonly (Parameter Weight, Tensor Value)[] weights;
        private readonly (Buffer Buffer, Tensor Value)[] buffers;

        private State(Module model) {
            weights = [.. model.Parameters().Select(weight => (weight, weight.Value))];
            buffers = [.. model.NamedBuffers().Select(entry => (entry.Value, entry.Value.Value))];
        }

        public static State Of(Module model) => new(model);

        public void Restore() {
            foreach ((Parameter weight, Tensor value) in weights) {
                weight.Value = value;
            }
            foreach ((Buffer buffer, Tensor value) in buffers) {
                buffer.Value = value;
            }
        }
    }

    /// <summary>A rate in the comparison.</summary>
    sealed class Candidate(double rate) {
        public double Rate => rate;
        public List<double> Losses { get; } = [];
        public double Score { get; private set; } = double.PositiveInfinity;
        public Optimizer? Optimizer { get; set; }
        public State? State { get; set; }

        public void Train(Module model, Loss loss, IEnumerable<Sample> batches, int steps) {
            Score = double.PositiveInfinity;
            foreach (Sample batch in batches) {
                double current = Update(model, loss, Optimizer!, batch, rate);
                if (!double.IsFinite(current)) {
                    return;
                }
                Losses.Add(current);
            }
            Score = Losses.TakeLast(TailOf(steps)).Average();
        }

        public void Forget() => (Optimizer, State) = (null, null);
    }
}
