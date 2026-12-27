namespace Grove.Optim;

/// <summary>Learning rate over a whole run, for example (step, total) => Schedulers.Cosine(0.001, step, total).</summary>
/// <param name="step">Number of the update, from 0.</param>
/// <param name="totalSteps">Number of updates in the whole run.</param>
/// <returns>The learning rate.</returns>
public delegate double LearningRateSchedule(int step, int totalSteps);

/// <summary>baseRate is the starting learning rate, step the step or epoch. Constant is just baseRate.</summary>
/// <remarks>A rate that rises for a moment and then falls gives better results than a fixed one. <c>WarmupCosine</c> suits almost everything. Set it as <c>Schedule</c> in <c>TrainingOptions</c>. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Schedulers" /></example>
public static class Schedulers {
    /// <summary>Drops the rate at fixed intervals.</summary>
    /// <param name="baseRate">Starting learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="stepSize">Steps between drops.</param>
    /// <param name="factor">Multiplier at each drop.</param>
    /// <returns>The learning rate for this epoch.</returns>
    public static double Step(double baseRate, int step, int stepSize, double factor) => baseRate * Math.Pow(factor, step / stepSize);

    /// <summary>Drops the rate at chosen steps.</summary>
    /// <param name="baseRate">Starting learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="milestones">Steps where the rate drops.</param>
    /// <param name="factor">Multiplier at each drop.</param>
    /// <returns>The learning rate for this epoch.</returns>
    public static double MultiStep(double baseRate, int step, int[] milestones, double factor)
        => baseRate * Math.Pow(factor, milestones.Count(milestone => milestone <= step));

    /// <summary>Multiplies the rate by a factor every step.</summary>
    /// <param name="baseRate">Starting learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="factor">Multiplier per step.</param>
    /// <returns>The learning rate for this step.</returns>
    public static double Exponential(double baseRate, int step, double factor) => baseRate * Math.Pow(factor, step);

    /// <summary>Lowers the rate along a polynomial curve.</summary>
    /// <param name="baseRate">Starting learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="totalSteps">Number of steps in the whole run.</param>
    /// <param name="power">Shape of the curve.</param>
    /// <param name="endRate">Rate at the end.</param>
    /// <returns>The learning rate for this step.</returns>
    public static double Polynomial(double baseRate, int step, int totalSteps, double power = 1, double endRate = 0)
        => (baseRate - endRate) * Math.Pow(1 - Math.Min(step, totalSteps) / (double) totalSteps, power) + endRate;

    /// <summary>Lowers the rate along half a cosine wave.</summary>
    /// <param name="baseRate">Starting learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="totalSteps">Number of steps in the whole run.</param>
    /// <param name="minRate">Lowest learning rate.</param>
    /// <returns>The learning rate for this step.</returns>
    public static double Cosine(double baseRate, int step, int totalSteps, double minRate = 0)
        => minRate + 0.5 * (baseRate - minRate) * (1 + Math.Cos(Math.PI * Math.Min(step, totalSteps) / totalSteps));

    /// <summary>Each cycle is cycleGrowth times longer than the one before.</summary>
    /// <param name="baseRate">Starting learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="firstCycle">Length of the first cycle.</param>
    /// <param name="cycleGrowth">How much longer each cycle is.</param>
    /// <param name="minRate">Lowest learning rate.</param>
    /// <returns>The learning rate for this step.</returns>
    public static double CosineRestarts(double baseRate, int step, int firstCycle, int cycleGrowth = 1, double minRate = 0) {
        int cycleLength = firstCycle, stepInCycle = step;
        while (stepInCycle >= cycleLength) { stepInCycle -= cycleLength; cycleLength *= cycleGrowth; }
        return minRate + 0.5 * (baseRate - minRate) * (1 + Math.Cos(Math.PI * stepInCycle / cycleLength));
    }

    /// <summary>Raises the rate linearly from 0.</summary>
    /// <param name="baseRate">Starting learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="warmupSteps">Steps needed to reach the base rate.</param>
    /// <returns>The learning rate for this step.</returns>
    public static double Warmup(double baseRate, int step, int warmupSteps) => baseRate * Math.Min(1.0, (double) step / warmupSteps);

    /// <summary>Puts a linear rise in front of any schedule.</summary>
    /// <param name="warmupSteps">Steps needed to reach the first rate of the schedule.</param>
    /// <param name="after">Schedule for the remaining steps, which it counts from 0.</param>
    /// <returns>The joined schedule.</returns>
    public static LearningRateSchedule WithWarmup(int warmupSteps, LearningRateSchedule after) => (step, totalSteps) => {
        int remaining = Math.Max(1, totalSteps - warmupSteps);
        return step < warmupSteps ? Warmup(after(0, remaining), step + 1, warmupSteps) : after(step - warmupSteps, remaining);
    };

    /// <summary>Rises linearly at first and then falls along half a cosine wave. A good default for most models.</summary>
    /// <param name="maxRate">Peak learning rate.</param>
    /// <param name="warmupSteps">Steps needed to reach the peak.</param>
    /// <param name="minRate">Rate at the end.</param>
    /// <returns>The schedule.</returns>
    public static LearningRateSchedule WarmupCosine(double maxRate, int warmupSteps, double minRate = 0) => (step, totalSteps) => step < warmupSteps
        ? Warmup(maxRate, step + 1, warmupSteps)
        : Cosine(maxRate, step - warmupSteps, Math.Max(1, totalSteps - warmupSteps), minRate);

    /// <summary>Moves from one value to another along a cosine curve.</summary>
    /// <param name="start">Value at progress 0.</param>
    /// <param name="end">Value at progress 1.</param>
    /// <param name="progress">How far along, from 0 to 1.</param>
    /// <returns>A value between the start and the end.</returns>
    public static double CosInterp(double start, double end, double progress)
        => end + 0.5 * (start - end) * (1 + Math.Cos(Math.PI * progress));

    /// <summary>Rises from maxRate / startDivisor to maxRate over the first part of training, then falls to maxRate / (startDivisor * finalDivisor).</summary>
    /// <param name="maxRate">Peak learning rate.</param>
    /// <param name="step">Step number.</param>
    /// <param name="totalSteps">Number of steps in the whole run.</param>
    /// <param name="risingFraction">Share of training spent rising.</param>
    /// <param name="startDivisor">The start rate is the peak divided by this.</param>
    /// <param name="finalDivisor">The end rate is the start rate divided by this.</param>
    /// <returns>The learning rate for this step.</returns>
    public static double OneCycle(double maxRate, int step, int totalSteps, double risingFraction = 0.3,
                                  double startDivisor = 25, double finalDivisor = 1e4) {
        double peakStep = risingFraction * totalSteps;
        return step <= peakStep
            ? CosInterp(maxRate / startDivisor, maxRate, step / peakStep)
            : CosInterp(maxRate, maxRate / (startDivisor * finalDivisor), (step - peakStep) / (totalSteps - peakStep));
    }
}

/// <summary>A rule, not a curve. Lower metric is better, with an absolute threshold.</summary>
public sealed class ReduceOnPlateau {
    double best = double.PositiveInfinity;
    int badEpochs;

    /// <summary>Current learning rate.</summary>
    public double LearningRate;

    /// <summary>Lowers the rate when a metric stops improving.</summary>
    /// <param name="learningRate">Starting learning rate.</param>
    public ReduceOnPlateau(double learningRate) => LearningRate = learningRate;

    /// <summary>Reports one epoch's metric.</summary>
    /// <param name="metric">The value to watch. Lower is better.</param>
    /// <param name="factor">Multiplier when the rate is cut.</param>
    /// <param name="patience">Epochs without improvement that are tolerated.</param>
    /// <param name="threshold">Smallest change that counts as improvement.</param>
    /// <param name="minRate">Lowest learning rate.</param>
    public void Step(double metric, double factor = 0.1, int patience = 10, double threshold = 1e-4, double minRate = 0) {
        if (metric < best - threshold) { best = metric; badEpochs = 0; } else if (++badEpochs > patience) { LearningRate = Math.Max(LearningRate * factor, minRate); badEpochs = 0; }
    }
}
