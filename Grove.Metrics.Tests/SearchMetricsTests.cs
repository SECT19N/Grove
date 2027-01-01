namespace Grove.Metrics.Tests;

/// <summary>Tests for the scores of searches, with values by hand.</summary>
public class SearchMetricsTests {
    [Fact]
    public void ScoresMatchValuesByHand() {
        int[][] found = [[3, 1, 2], [5, 6], []], right = [[1, 9], [5], [4]];
        Assert.Equal((0 + 1 + 0) / 3.0, SearchMetrics.Recall(found, right, 1), 1e-9);
        Assert.Equal((0.5 + 1 + 0) / 3, SearchMetrics.Recall(found, right, 3), 1e-9);
        Assert.Equal((0.5 + 1 + 0) / 3, SearchMetrics.ReciprocalRank(found, right), 1e-9);
        Assert.Throws<ArgumentException>(() => SearchMetrics.Recall(found, [[1]], 1));
        Assert.Throws<ArgumentException>(() => SearchMetrics.ReciprocalRank([[1]], [[]]));
    }
}
