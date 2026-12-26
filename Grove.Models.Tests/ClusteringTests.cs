using Grove.Data;

namespace Grove.Models.Tests;

/// <summary>Tests for models that work without labels.</summary>
public class ClusteringTests {
    /// <summary>Points around the origin, and three far away at the end.</summary>
    static Tensor WithStrangers() {
        Tensor.Seed(4);
        return Tensor.Cat(0, Tensor.Randn(300, 2), Tensor.FromArray([6, 6, -7, 3, 0, 8], 3, 2));
    }

    /// <summary>The far points get the highest scores, and a point in the middle a low one.</summary>
    [Fact]
    public void IsolationForestFindsStrangers() {
        Tensor points = WithStrangers();
        IsolationForest forest = IsolationForest.Fit(points, new Random(1));
        float[] scores = forest.Score(points).ToArray();
        Assert.Equal([300, 301, 302], scores.Index().OrderByDescending(entry => entry.Item).Take(3).Select(entry => entry.Index).Order());
        Assert.All(scores[300..], score => Assert.InRange(score, 0.6f, 1));
        Assert.InRange(forest.Score(Tensor.Zeros(1, 2)).Item(), 0, 0.5f);
        Assert.InRange(IsolationForest.Fit(Tensor.Ones(50, 2), new Random(1)).Score(Tensor.Ones(1, 2)).Item(), 0.49f, 0.51f);        // equal rows are all equally normal
        Assert.Throws<ArgumentException>(() => forest.Score(Tensor.Full(float.NaN, 1, 2)));
    }

    /// <summary>Two half moons that are bent into each other are two groups. k-means cannot do that.</summary>
    [Fact]
    public void DbscanFollowsShapes() {
        TensorDataset moons = SyntheticData.Moons(new Random(1), 200, 0.05f);
        float[] groups = Dbscan.Fit(Tensor.Cat(0, moons.Inputs, Tensor.FromArray([9, 9], 1, 2)), 0.25f).ToArray(), labels = moons.Targets.ToArray();
        Assert.Equal(-1, groups[^1]);
        Assert.Equal(2, groups[..^1].Distinct().Count());
        Assert.Equal(2, groups[..^1].Zip(labels).Distinct().Count());                    // each group is exactly one moon
    }

    /// <summary>A place needs enough rows, and rows at its edge join without extending the group.</summary>
    [Fact]
    public void DbscanEdges() {
        Tensor line = Tensor.FromArray([0, 1, 2, 3, 10, 11], 6, 1);
        Assert.Equal([0, 0, 0, 0, -1, -1], Dbscan.Fit(line, 1, 3).ToArray());
        Assert.Equal([0, 0, 0, 0, 1, 1], Dbscan.Fit(line, 1, 2).ToArray());
    }

    /// <summary>Two stretched clouds are found again with shares and centers. A single cloud has the known density.</summary>
    [Fact]
    public void GaussianMixtureFindsClouds() {
        Tensor.Seed(2);
        Random random = new(2);
        Tensor turn = Tensor.FromArray([2, 1.8f, 0, 0.3f], 2, 2);
        Tensor points = Tensor.Cat(0, Tensor.Randn(600, 2).MatMul(turn), Tensor.Randn(200, 2).MatMul(turn) + Tensor.FromArray([0, 6], 2));
        GaussianMixture model = GaussianMixture.Fit(points, 2, random);
        int second = model.Centers.ToArray()[1] > 3 ? 0 : 1;
        Assert.Equal(0.25, model.Shares.ToArray()[second], 0.02);
        Assert.Equal(6, model.Centers.ToArray()[second * 2 + 1], 0.4);
        Assert.Equal(0, model.Centers.ToArray()[second * 2], 0.4);
        Tensor chances = model.Predict(points);
        Check.Close(Tensor.Ones(800).ToArray(), chances.Sum(1), 1e-5);
        Assert.True(chances.Argmax(1).ToArray().Index().Count(entry => (entry.Index >= 600) == ((int) entry.Item == second)) > 790);

        Tensor row = Tensor.FromArray([1, 2, 3, 4, 6, 5], 3, 2);                         // mean (3.33, 3.67), covariance ((4.222, 2.444), (2.444, 1.556))
        double determinant = 4.2222222 * 1.5555556 - 2.4444444 * 2.4444444;
        Assert.Equal(-Math.Log(2 * Math.PI) - 0.5 * Math.Log(determinant), GaussianMixture.Fit(row, 1, random).LogDensity(Tensor.FromArray([10f / 3, 11f / 3], 1, 2)).Item(), 1e-3);
        Assert.True(float.IsFinite(GaussianMixture.Fit(Tensor.Ones(20, 2), 1, random).LogDensity(Tensor.Ones(1, 2)).Item()));
    }
}
