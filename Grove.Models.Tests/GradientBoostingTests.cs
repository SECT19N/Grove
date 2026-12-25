namespace Grove.Models.Tests;

/// <summary>Tests for gradient boosting formulas.</summary>
public class GradientBoostingTests {
    /// <summary>Best output of a leaf.</summary>
    [Fact] public void LeafWeight() => Check.Close(-1, GradientBoosting.LeafWeight(3, 2, 1));

    /// <summary>Gain from splitting a leaf.</summary>
    [Fact] public void SplitGain() => Check.Close(3.5, GradientBoosting.SplitGain(2, 1, -2, 1, 0, 0.5));
}
