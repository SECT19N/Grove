namespace Grove.Optim.Tests;

/// <summary>Tests for learning rate schedules.</summary>
public class SchedulerTests {
    /// <summary>Step decay.</summary>
    [Fact] public void Step() => Check.Close(0.25, Schedulers.Step(1, 25, 10, 0.5));

    /// <summary>Decay at chosen epochs.</summary>
    [Fact] public void MultiStep() => Check.Close(0.25, Schedulers.MultiStep(1, 20, [10, 20, 30], 0.5));

    /// <summary>Exponential decay.</summary>
    [Fact] public void Exponential() => Check.Close(0.125, Schedulers.Exponential(1, 3, 0.5));

    /// <summary>Polynomial decay.</summary>
    [Fact] public void Polynomial() => Check.Close(0.55, Schedulers.Polynomial(1, 50, 100, endRate: 0.1));

    /// <summary>The rate stays at the end value.</summary>
    [Fact] public void PolynomialHoldsAfterTheEnd() => Check.Close(0.1, Schedulers.Polynomial(1, 200, 100, endRate: 0.1));

    /// <summary>Cosine decay at a given step.</summary>
    /// <param name="step">Training step.</param>
    /// <param name="expected">Wanted learning rate.</param>
    [Theory]
    [InlineData(0, 1)]
    [InlineData(50, 0.5)]
    [InlineData(100, 0)]
    [InlineData(150, 0)]
    public void Cosine(int step, double expected) => Check.Close(expected, Schedulers.Cosine(1, step, 100));

    /// <summary>Each cycle is longer than the last.</summary>
    /// <param name="step">Training step.</param>
    /// <param name="expected">Wanted learning rate.</param>
    [Theory]
    [InlineData(5, 0.5)]
    [InlineData(10, 1)]
    [InlineData(20, 0.5)]
    [InlineData(30, 1)]
    public void CosineRestartsGrowEachCycle(int step, double expected)
        => Check.Close(expected, Schedulers.CosineRestarts(1, step, 10, cycleGrowth: 2));

    /// <summary>The rate rises at the start.</summary>
    /// <param name="step">Training step.</param>
    /// <param name="expected">Wanted learning rate.</param>
    [Theory]
    [InlineData(5, 0.5)]
    [InlineData(20, 1)]
    public void Warmup(int step, double expected) => Check.Close(expected, Schedulers.Warmup(1, step, 10));

    /// <summary>The rate rises and then falls.</summary>
    /// <param name="step">Training step.</param>
    /// <param name="expected">Wanted learning rate.</param>
    [Theory]
    [InlineData(0, 0.04)]
    [InlineData(30, 1)]
    [InlineData(100, 0.000004)]
    public void OneCycle(int step, double expected) => Check.Close(expected, Schedulers.OneCycle(1, step, 100), 1e-7);

    /// <summary>The rate drops when the loss stops improving.</summary>
    [Fact]
    public void ReduceOnPlateauCutsAfterPatience() {
        ReduceOnPlateau scheduler = new(1);
        for (int i = 0; i < 3; i++) {
            scheduler.Step(5, patience: 2);
        }
        Check.Close(1, scheduler.LearningRate);
        scheduler.Step(5, patience: 2);
        Check.Close(0.1, scheduler.LearningRate);
    }
}
