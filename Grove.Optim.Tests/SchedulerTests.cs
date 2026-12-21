namespace Grove.Optim.Tests;

public class SchedulerTests {
    [Fact] public void Step() => Check.Close(0.25, Schedulers.Step(1, 25, 10, 0.5));
    [Fact] public void MultiStep() => Check.Close(0.25, Schedulers.MultiStep(1, 20, [10, 20, 30], 0.5));
    [Fact] public void Exponential() => Check.Close(0.125, Schedulers.Exponential(1, 3, 0.5));
    [Fact] public void Polynomial() => Check.Close(0.55, Schedulers.Polynomial(1, 50, 100, endRate: 0.1));
    [Fact] public void PolynomialHoldsAfterTheEnd() => Check.Close(0.1, Schedulers.Polynomial(1, 200, 100, endRate: 0.1));

    [Theory]
    [InlineData(0, 1)]
    [InlineData(50, 0.5)]
    [InlineData(100, 0)]
    [InlineData(150, 0)]
    public void Cosine(int step, double expected) => Check.Close(expected, Schedulers.Cosine(1, step, 100));

    [Theory]
    [InlineData(5, 0.5)]
    [InlineData(10, 1)]
    [InlineData(20, 0.5)]
    [InlineData(30, 1)]
    public void CosineRestartsGrowEachCycle(int step, double expected)
        => Check.Close(expected, Schedulers.CosineRestarts(1, step, 10, cycleGrowth: 2));

    [Theory]
    [InlineData(5, 0.5)]
    [InlineData(20, 1)]
    public void Warmup(int step, double expected) => Check.Close(expected, Schedulers.Warmup(1, step, 10));

    [Theory]
    [InlineData(0, 0.04)]
    [InlineData(30, 1)]
    [InlineData(100, 0.000004)]
    public void OneCycle(int step, double expected) => Check.Close(expected, Schedulers.OneCycle(1, step, 100), 1e-7);

    [Fact]
    public void ReduceOnPlateauCutsAfterPatience() {
        var scheduler = new ReduceOnPlateau(1);
        for (int i = 0; i < 3; i++) scheduler.Step(5, patience: 2);
        Check.Close(1, scheduler.LearningRate);
        scheduler.Step(5, patience: 2);
        Check.Close(0.1, scheduler.LearningRate);
    }
}
