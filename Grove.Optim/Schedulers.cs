namespace Grove.Optim;

/// <summary>baseRate is the starting learning rate, step the step or epoch. Constant is just baseRate.</summary>
public static class Schedulers {
    public static double Step(double baseRate, int step, int stepSize, double factor) => baseRate * Math.Pow(factor, step / stepSize);

    public static double MultiStep(double baseRate, int step, int[] milestones, double factor)
        => baseRate * Math.Pow(factor, milestones.Count(milestone => milestone <= step));

    public static double Exponential(double baseRate, int step, double factor) => baseRate * Math.Pow(factor, step);

    public static double Polynomial(double baseRate, int step, int totalSteps, double power = 1, double endRate = 0)
        => (baseRate - endRate) * Math.Pow(1 - Math.Min(step, totalSteps) / (double) totalSteps, power) + endRate;

    public static double Cosine(double baseRate, int step, int totalSteps, double minRate = 0)
        => minRate + 0.5 * (baseRate - minRate) * (1 + Math.Cos(Math.PI * Math.Min(step, totalSteps) / totalSteps));

    /// <summary>Each cycle is cycleGrowth times longer than the one before.</summary>
    public static double CosineRestarts(double baseRate, int step, int firstCycle, int cycleGrowth = 1, double minRate = 0) {
        int cycleLength = firstCycle, stepInCycle = step;
        while (stepInCycle >= cycleLength) { stepInCycle -= cycleLength; cycleLength *= cycleGrowth; }
        return minRate + 0.5 * (baseRate - minRate) * (1 + Math.Cos(Math.PI * stepInCycle / cycleLength));
    }

    public static double Warmup(double baseRate, int step, int warmupSteps) => baseRate * Math.Min(1.0, (double) step / warmupSteps);

    public static double CosInterp(double start, double end, double progress)
        => end + 0.5 * (start - end) * (1 + Math.Cos(Math.PI * progress));

    /// <summary>Rises from maxRate / startDivisor to maxRate over the first part of training, then falls to maxRate / (startDivisor * finalDivisor).</summary>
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
    public double LearningRate;
    public ReduceOnPlateau(double learningRate) => LearningRate = learningRate;

    public void Step(double metric, double factor = 0.1, int patience = 10, double threshold = 1e-4, double minRate = 0) {
        if (metric < best - threshold) { best = metric; badEpochs = 0; } else if (++badEpochs > patience) { LearningRate = Math.Max(LearningRate * factor, minRate); badEpochs = 0; }
    }
}
