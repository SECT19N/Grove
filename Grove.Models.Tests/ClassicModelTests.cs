using Grove.Data;
using Grove.Metrics;

namespace Grove.Models.Tests;

/// <summary>Tests for models that are fitted in one go.</summary>
public class ClassicModelTests {
    static readonly TensorDataset Training = SyntheticData.Moons(new Random(1), 200), Test = SyntheticData.Moons(new Random(2), 200);

    static float Score(ITableModel model) => ClassificationMetrics.Accuracy(model.Predict(Test.Inputs), Test.Targets);

    /// <summary>Curved borders are found by all models that can bend.</summary>
    [Fact]
    public void MoonsClassifiers() {
        ITableModel[] models = [
            DecisionTree.FitClasses(Training.Inputs, Training.Targets, 2, new TreeOptions { SmallestLeaf = 3 }),
            RandomForest.FitClasses(Training.Inputs, Training.Targets, 2, new Random(1), treeCount: 50),
            BoostedTrees.FitClasses(Training.Inputs, Training.Targets, 2),
            NearestNeighbors.FitClasses(Training.Inputs, Training.Targets, 2)
        ];
        foreach (ITableModel model in models) {
            Assert.True(Score(model) > 0.95, $"{model.GetType().Name}: {Score(model)}");
            Check.Close(Tensor.Ones(400).ToArray(), model.Predict(Test.Inputs).Sum(1));
        }
        Assert.InRange(Score(LogisticRegression.Fit(Training.Inputs, Training.Targets, 2)), 0.8, 0.95);        // a straight line cannot do better
    }

    /// <summary>Three clouds.</summary>
    [Fact]
    public void ThreeClasses() {
        Random random = new(5);
        Tensor labels = Tensor.FromArray([.. Enumerable.Range(0, 300).Select(i => (float) (i % 3))], 300);
        Tensor noise = Tensor.FromArray([.. Enumerable.Range(0, 600).Select(_ => RandomOps.Normal(random))], 300, 2);
        Tensor inputs = Check.Of([0, 0, 4, 0, 0, 4], 3, 2).IndexSelect(0, labels) + 0.7f * noise;
        foreach (ITableModel model in (ITableModel[]) [NaiveBayes.Fit(inputs, labels, 3), LogisticRegression.Fit(inputs, labels, 3), BoostedTrees.FitClasses(inputs, labels, 3)]) {
            Assert.True(ClassificationMetrics.Accuracy(model.Predict(inputs), labels) > 0.97, model.GetType().Name);
        }
        KMeans groups = KMeans.Fit(inputs, 3, new Random(1));
        // The group numbers are arbitrary, so look at which class fills each group.
        float[] assigned = groups.Assign(inputs).ToArray();
        Assert.True(Enumerable.Range(0, 300).GroupBy(row => assigned[row]).Sum(group => group.CountBy(row => row % 3).Max(count => count.Value)) > 291);
        Check.Close(2 * 0.49, groups.Spread, 0.15);
    }

    /// <summary>Least squares recovers the true weights.</summary>
    [Fact]
    public void LinearWeights() {
        TensorDataset line = SyntheticData.LinearRegression(new Random(1), 500, [2, -1, 0.5f], bias: 3, noise: 0.05f);
        LinearRegression model = LinearRegression.Fit(line.Inputs, line.Targets);
        Check.Close([2, -1, 0.5f], model.Weights, 0.01);
        Check.Close([3], model.Bias, 0.01);
        Assert.True(RegressionMetrics.R2(model.Predict(line.Inputs), line.Targets) > 0.999);
        Assert.True(LinearRegression.Fit(line.Inputs, line.Targets, ridge: 1000).Weights.Abs().Sum().Item() < 2);
    }

    /// <summary>Trees follow a curve. Fully grown trees repeat the training data.</summary>
    [Fact]
    public void TreesPredictNumbers() {
        Tensor inputs = Tensor.Linspace(-3, 3, 200).Unsqueeze(1), targets = Sine(inputs);
        Check.Close(targets.ToArray(), DecisionTree.FitValues(inputs, targets, new TreeOptions { MaxDepth = 30 }).Predict(inputs), 1e-4);
        Assert.True(RegressionMetrics.R2(BoostedTrees.FitValues(inputs, targets).Predict(inputs), targets.Unsqueeze(1)) > 0.99);
        Assert.True(RegressionMetrics.R2(RandomForest.FitValues(inputs, targets, new Random(1)).Predict(inputs), targets.Unsqueeze(1)) > 0.99);
        Assert.Equal(1, DecisionTree.FitValues(inputs, Tensor.Ones(200)).NodeCount);
        Assert.Throws<ArgumentException>(() => DecisionTree.FitValues(inputs.Log(), targets));
    }

    static Tensor Sine(Tensor inputs) => Tensor.FromArray(Array.ConvertAll(inputs.ToArray(), MathF.Sin), inputs.Size(0));

    /// <summary>Points on a line in three dimensions need a single component.</summary>
    [Fact]
    public void PrincipalComponents() {
        Tensor inputs = Tensor.Randn(100, 1).MatMul(Check.Of([1, 2, 2], 1, 3)) + 5f;
        Pca pca = Pca.Fit(inputs, 1);
        Check.Close([1], pca.ExplainedShare);
        Check.Close([1f / 3, 2f / 3, 2f / 3], pca.Components.Abs(), 1e-3);
        Check.Close(inputs.ToArray(), pca.Restore(pca.Transform(inputs)), 1e-3);
    }
}
