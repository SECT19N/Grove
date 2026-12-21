namespace Grove.Models.Tests;

public class GradientBoostingTests {
    [Fact] public void LeafWeight() => Check.Close(-1, GradientBoosting.LeafWeight(3, 2, 1));
    [Fact] public void SplitGain() => Check.Close(3.5, GradientBoosting.SplitGain(2, 1, -2, 1, 0, 0.5));
}
