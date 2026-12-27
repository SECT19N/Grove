namespace Grove.Examples.Tests;

public class LossExamples : Example {
    [Fact]
    public void Classes() {
        #region CrossEntropyLoss
        Tensor scores = Tensor.FromArray([2, 0, 0, 0, 3, 0], 2, 3);  // raw scores of 2 samples for 3 classes, no softmax
        Tensor labels = Tensor.FromArray([0, 1], 2);  // the right classes, as plain numbers

        float loss = new CrossEntropyLoss().Compute(scores, labels).Item();  // 0.17: both are right and fairly sure

        // With a rare class, let its mistakes count more.
        CrossEntropyLoss weighted = new(classWeights: Tensor.FromArray([1, 1, 10], 3));
        #endregion
        Check.Close(0.1674, loss, 1e-3);
        Assert.True(weighted.Compute(scores, Tensor.FromArray([2, 1], 2)).Item() > new CrossEntropyLoss().Compute(scores, Tensor.FromArray([2, 1], 2)).Item());
    }

    [Fact]
    public void YesOrNo() {
        #region BinaryCrossEntropyLoss
        // Several answers can be yes at once: is there a cat, a dog, a tree in the photo?
        Tensor scores = Tensor.FromArray([4, -4, 3], 1, 3);  // raw scores: above 0 means yes
        Tensor targets = Tensor.FromArray([1, 0, 1], 1, 3);

        float loss = new BinaryCrossEntropyLoss().Compute(scores, targets).Item();  // 0.03
        Tensor chances = scores.Sigmoid();  // 0.98, 0.02, 0.95
        #endregion
        Check.Close(0.0283, loss, 1e-3);
        Check.Close([0.982f, 0.018f, 0.953f], chances, 1e-3);
    }

    [Fact]
    public void Numbers() {
        #region HuberLoss
        Tensor prediction = Tensor.FromArray([1, 2, 3], 3);
        Tensor target = Tensor.FromArray([1, 2, 103], 3);  // the last value is a typing error in the data

        float squared = new MseLoss().Compute(prediction, target).Item();  // 3333: this one row decides everything
        float huber = new HuberLoss().Compute(prediction, target).Item();  // 33
        #endregion
        Check.Close(3333.33, squared, 1);
        Check.Close(33.17, huber, 0.1);
    }

    [Fact]
    public void Quantile() {
        #region QuantileLoss
        // Asked for the 90 % quantile, too low is punished 9 times as hard as too high.
        QuantileLoss loss = new(0.9f);
        float tooLow = loss.Compute(Tensor.FromArray([8], 1), Tensor.FromArray([10], 1)).Item();  // 1.8
        float tooHigh = loss.Compute(Tensor.FromArray([12], 1), Tensor.FromArray([10], 1)).Item();  // 0.2
        #endregion
        Check.Close(1.8, tooLow);
        Check.Close(0.2, tooHigh);
    }

    [Fact]
    public void Shares() {
        #region SoftCrossEntropyLoss
        Tensor scores = Tensor.FromArray([1, 1, 0], 1, 3);
        Tensor shares = Tensor.FromArray([0.7f, 0.3f, 0], 1, 3);  // 70 % cat and 30 % dog, as MixUp makes them
        float loss = new SoftCrossEntropyLoss().Compute(scores, shares).Item();
        #endregion
        Check.Close(0.8620, loss, 1e-3);
    }

    [Fact]
    public void Pixels() {
        #region PixelOverlapLoss
        Tensor scores = Tensor.Randn(2, 3, 16, 16);  // 2 photos, 3 classes, a score for every pixel
        Tensor masks = Tensor.Zeros(2, 16, 16);  // the right class of every pixel
        Tensor loss = new PixelOverlapLoss().Compute(scores, masks);
        #endregion
        Assert.True(loss.Item() > 0);
    }

    [Fact]
    public void Pairs() {
        #region ContrastiveLoss
        // Row 0 belongs to row 0, row 1 to row 1. All other pairs should be far apart.
        Tensor questions = Tensor.FromArray([1, 0, 0, 1], 2, 2);
        Tensor answers = Tensor.FromArray([1, 0, 0, 1], 2, 2);

        float right = new ContrastiveLoss().Compute(questions, answers).Item();  // almost 0
        float swapped = new ContrastiveLoss().Compute(questions, answers.Flip(0)).Item();  // about 14
        #endregion
        Assert.True(right < 0.01);
        Check.Close(14.29, swapped, 0.1);
    }

    [Fact]
    public void Several() {
        #region MultiLoss
        // The number says how much each output counts.
        MultiLoss loss = new(("price", new HuberLoss(), 1), ("kind", new CrossEntropyLoss(), 0.5f));

        Tensor total = loss.Compute(
            new Dictionary<string, Tensor> { ["price"] = Tensor.Zeros(2, 1), ["kind"] = Tensor.Zeros(2, 4) },
            new Dictionary<string, Tensor> { ["price"] = Tensor.Ones(2, 1), ["kind"] = Tensor.Zeros(2) });  // 0.5 + 0.5 * 1.39
        #endregion
        Check.Close(1.193, total.Item(), 1e-2);
    }
}
