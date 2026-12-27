namespace Grove.Metrics.Tests;

/// <summary>Tests for scores over several batches.</summary>
public class AccumulatorTests {
    static double Run(Metric metric, params (Tensor Prediction, Tensor Target)[] batches) {
        metric.Reset();
        foreach ((Tensor prediction, Tensor target) in batches) {
            metric.Update(prediction, target);
        }
        return metric.Compute();
    }

    /// <summary>Batches of different size count by their samples.</summary>
    [Fact]
    public void MeansAreWeighted() {
        Accuracy accuracy = new();
        Tensor three = Check.Of([9, 0, 9, 0, 9, 0], 3, 2), one = Check.Of([9, 0], 1, 2);
        Check.Close(0.75, Run(accuracy, (three, Tensor.Zeros(3)), (one, Tensor.Ones(1))));
        Check.Close(0, Run(accuracy, (one, Tensor.Ones(1))));                              // the reset worked
        Check.Close(1, Run(accuracy, (one, Check.Of([0.8f, 0.2f], 1, 2))));                // shares per class
        Check.Close(Math.Sqrt(5), Run(new RootMeanSquaredError(), (Check.Of([1], 1), Check.Of([0], 1)), (Check.Of([3], 1), Check.Of([0], 1))));
        Check.Close(1, Run(new TopAccuracy(2), (Check.Of([1, 3, 2], 1, 3), Check.Of([2], 1))));
        Check.Close(0.5, Run(new BinaryAccuracy(), (Check.Of([2, 1], 2), Check.Of([1, 0], 2))));
    }

    /// <summary>Accumulated scores equal the scores of all samples at once.</summary>
    [Fact]
    public void MatchWholeDataset() {
        Tensor scores = Tensor.Randn(40), target = Tensor.Rand(40).Gt(0.5f);
        (Tensor, Tensor)[] batches = [(scores.Slice(0, 0, 25), target.Slice(0, 0, 25)), (scores.Slice(0, 25, 40), target.Slice(0, 25, 40))];
        Check.Close(RegressionMetrics.R2(scores, target), Run(new ExplainedVariance(), batches), 1e-3);
        Check.Close(ClassificationMetrics.Auc(scores.ToArray(), [.. target.ToArray().Select(value => value is 1)]), Run(new AreaUnderCurve(), batches), 1e-6);
    }

    /// <summary>Scores from a confusion matrix, worked out by hand.</summary>
    [Fact]
    public void ConfusionScores() {
        int[,] confusion = { { 6, 2 }, { 1, 3 } };                   // F1: 12/15 and 6/9
        Check.Close((0.8 + 2.0 / 3) / 2, ClassificationMetrics.MacroF1(confusion));
        Check.Close(0.75, ClassificationMetrics.MicroF1(confusion));
        Check.Close((6 * 3 - 2 * 1) / Math.Sqrt(8.0 * 4 * 7 * 5), ClassificationMetrics.Mcc(confusion));
        Check.Close((6.0 / 9 + 3.0 / 6) / 2, ClassificationMetrics.MeanIou(confusion));
        ConfusionMetric pixels = ConfusionMetric.MeanIou(2);
        Tensor masks = Check.Of([1, 1, 0, 0, 0, 0, 1, 1], 1, 2, 2, 2);        // top row class 0, bottom row class 1
        Check.Close(1, Run(pixels, (masks, Check.Of([0, -100, 1, 1], 1, 2, 2))));
        Assert.Equal(3, pixels.Counts.Cast<int>().Sum());
        // Class 1 is true for pixels 0 and 1, and predicted for pixels 1 and 2.
        (Tensor, Tensor) half = (Check.Of([1, 0, 0, 1, 0, 1, 1, 0], 1, 2, 4), Check.Of([1, 1, 0, 0], 1, 4));
        Check.Close(1.0 / 3, Run(ConfusionMetric.Iou(2, 1), half));
        Check.Close(1.0 / 2, Run(ConfusionMetric.Dice(2, 1), half));
        Assert.Equal("iou 1", ConfusionMetric.Iou(2, 1).Name);
        Assert.Equal(double.NaN, Run(ConfusionMetric.Iou(3, 2), (Tensor.Zeros(1, 3, 4), Tensor.Zeros(1, 4))));
    }

    /// <summary>Double boxes go away, classes stay apart, and the score counts misses and wrong boxes over several batches.</summary>
    [Fact]
    public void FindsObjects() {
        // Boxes, middle and size of the cell, and one score for each of two classes.
        float[] Row(float left, float right, float first, float second) => [left, 0, right, 10, 0, 0, 8, first, second];
        Tensor output = Check.Of([.. Row(0, 10, 3, -9), .. Row(1, 11, 2, -9), .. Row(0, 10, -9, 1), .. Row(50, 60, 0, -9), .. Row(20, 30, -4, -9)], 1, 5, 9);
        List<Detection> found = DetectionOutput.Read(output);
        Assert.Equal([(0, 0f), (1, 0f), (0, 50f)], found.Select(detection => (detection.Class, detection.Box[0])));
        Assert.Equal(1 / (1 + Math.Exp(-3)), found[0].Score, 1e-5);

        Tensor truth = Check.Of([0, 0, 0, 10, 10, -1, -1, -1, -1, -1], 1, 2, 5), other = Check.Of([1, 0, 0, 10, 10, 0, 50, 0, 60, 7], 1, 2, 5);
        Assert.Single(DetectionOutput.Truths(truth));
        Check.Close(1, Run(DetectionPrecision.AtHalf(), (output, truth)));
        // Class 0: the boxes are right, wrong, wrong and right, so 0.5 * 1 + 0.5 * 2 / 4. Class 1: wrong and right, so 1 / 2.
        double half = Run(DetectionPrecision.AtHalf(), (output, truth), (output, other));
        Check.Close((0.75 + 0.5) / 2, half);
        Assert.True(Run(DetectionPrecision.Strict(), (output, truth), (output, other)) < half);
        Assert.Equal(double.NaN, Run(DetectionPrecision.AtHalf(), (output, Tensor.Full(-1, 1, 1, 5))));
    }

    /// <summary>Mixed labels count for their largest share.</summary>
    [Fact]
    public void ConfusionReadsShares() {
        ConfusionMetric metric = ConfusionMetric.MacroF1(2);
        metric.Update(Check.Of([1, 0, 0, 1, 1, 0], 3, 2), Check.Of([0.9f, 0.1f, 0.2f, 0.8f, 0.4f, 0.6f], 3, 2));
        Assert.Equal(new[,] { { 1, 0 }, { 1, 1 } }, metric.Counts);
    }

    /// <summary>Curves treat equal scores as one step.</summary>
    [Fact]
    public void Curves() {
        float[] scores = [0.9f, 0.5f, 0.5f, 0.1f];
        bool[] positive = [true, true, false, false];
        Assert.Equal([(0, 0), (0, 0.5), (0.5, 1), (1, 1)], ClassificationMetrics.RocCurve(scores, positive));
        Assert.Equal((2.0 / 3, 1, 0.5f), ClassificationMetrics.PrecisionRecallCurve(scores, positive)[1]);
        Check.Close(-Math.Log(0.25), ClassificationMetrics.LogLoss(Check.Of([0.25f, 0.75f], 1, 2), Tensor.Zeros(1)));
        Check.Close(0.5, RegressionMetrics.Mape(Check.Of([1, 3], 2), Check.Of([2, 2], 2)));
    }

    /// <summary>A repeated detection counts as a mistake, and classes are averaged.</summary>
    [Fact]
    public void DetectionScore() {
        float[] box = [0, 0, 10, 10], far = [50, 50, 60, 60];
        Detection[] truths = [new(0, 0, 0, box), new(1, 0, 0, box), new(0, 1, 0, far)];
        Detection[] found = [new(0, 0, 0.9f, box), new(0, 0, 0.8f, box), new(1, 0, 0.7f, box)];
        Check.Close((0.5 * 1 + 0.5 * 2 / 3) / 2, VisionMetrics.MeanAveragePrecision(found, truths));
    }

    /// <summary>One class per token, where padding does not count.</summary>
    [Fact]
    public void AccuracyPerToken() {
        Tensor scores = Check.Of([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0], 2, 3, 2);         // classes 0, 1, 0 and 1, 0, 0
        Accuracy accuracy = new(classDimension: -1);
        accuracy.Update(scores, Check.Of([0, 1, 1, 1, -100, -100], 2, 3));
        Check.Close(0.75, accuracy.Compute());
    }

    /// <summary>A batch that holds only padding changes nothing.</summary>
    [Fact]
    public void AccuracyWithoutTargets() {
        Accuracy accuracy = new();
        accuracy.Update(Check.Of([1, 0], 1, 2), Check.Of([0], 1));
        accuracy.Update(Check.Of([1, 0], 1, 2), Check.Of([-100], 1));
        Check.Close(1, accuracy.Compute());
    }
}
