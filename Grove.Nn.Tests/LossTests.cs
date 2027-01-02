namespace Grove.Nn.Tests;

/// <summary>Tests for loss functions.</summary>
public class LossTests {
    static readonly double Ln2 = Math.Log(2);

    /// <summary>Builds a vector.</summary>
    /// <returns>The tensor.</returns>
    /// <param name="values">Elements of the vector.</param>
    static Tensor Vector(params float[] values) => Check.Of(values, values.Length);

    /// <summary>Checks a one-element loss.</summary>
    /// <param name="expected">Wanted loss.</param>
    /// <param name="loss">Computed loss.</param>
    static void AssertLoss(double expected, Tensor loss) => Check.Close(expected, loss.Item());

    /// <summary>Mean squared error.</summary>
    [Fact] public void Mse() => AssertLoss(5, Losses.Mse(Vector(1, 3), Vector(0, 0)));

    /// <summary>Mean absolute error.</summary>
    [Fact] public void Mae() => AssertLoss(2, Losses.Mae(Vector(1, -3), Vector(0, 0)));

    /// <summary>Huber loss.</summary>
    [Fact] public void Huber() => AssertLoss(1.5, Losses.Huber(Vector(0.5f, 3.375f), Vector(0, 0)));

    /// <summary>Negative log-likelihood.</summary>
    [Fact] public void Nll() => AssertLoss(2, Losses.Nll(Check.Of([-1, -5, -5, -3], 2, 2), Vector(0, 1)));

    /// <summary>Cross-entropy from logits.</summary>
    [Fact] public void CrossEntropy() => AssertLoss(Ln2, Losses.CrossEntropy(Tensor.Zeros(2, 2), Vector(0, 1)));

    /// <summary>Cross-entropy is one step. It must agree with its single steps, also with rows that do not count and with weights.</summary>
    /// <param name="classCount">Number of classes.</param>
    [Theory]
    [InlineData(1)] [InlineData(5)] [InlineData(8)] [InlineData(3001)]
    public void CrossEntropyMatchesItsSteps(int classCount) {
        Tensor.Seed(classCount);
        const int Rows = 40;
        Tensor scores = 4 * Tensor.Randn(Rows, classCount) + 200, weights = Tensor.Rand(classCount) + 0.5f;
        Tensor classes = Tensor.FromArray([.. Enumerable.Range(0, Rows).Select(row => (float) (row * 7 % classCount))], Rows);
        Tensor keep = Tensor.Arange(Rows).Ge(25), partly = Tensor.Where(keep, classes, Tensor.Full(-100, 1));
        Same(input => Losses.CrossEntropy(input, classes), Tensor.Ones(Rows));
        Same(input => Losses.MaskedCrossEntropy(input, classes), Tensor.Ones(Rows));
        Same(input => Losses.MaskedCrossEntropy(input, partly), keep);
        Same(input => Losses.MaskedCrossEntropy(input.Reshape(8, 5, classCount), partly.Reshape(8, 5), classWeights: weights), keep * weights.IndexSelect(0, classes));
        Same(input => Losses.MaskedCrossEntropy(input, Tensor.Full(-100, Rows)), Tensor.Zeros(Rows));

        void Same(Func<Tensor, Tensor> loss, Tensor shares) {
            Tensor fast = scores.TrackGradient(), slow = scores.TrackGradient();
            Tensor output = loss(fast), picked = Activations.LogSoftmax(slow).Gather(1, classes.Unsqueeze(1)).Squeeze(1);
            Tensor expected = -(picked * shares).Sum() / MathF.Max(shares.Sum().Item(), 1e-12f);
            Assert.Empty(output.Shape);
            (3 * output).Backward();
            (3 * expected).Backward();
            Check.Close(expected.Item(), output.Item(), 1e-4);
            Check.Close(slow.Grad!.ToArray(), fast.Grad!, 1e-5);
        }
    }

    /// <summary>Gradients of cross-entropy, measured.</summary>
    [Fact]
    public void CrossEntropyHasTheRightSlope() {
        Tensor scores = Check.Of([1, -2, 0.5f, 3, 0, 1, 2, 2, -1], 3, 3);
        Check.Gradient(input => Losses.CrossEntropy(input, Vector(2, 0, 1)), scores);
        Check.Gradient(input => Losses.MaskedCrossEntropy(input, Vector(2, -100, 1), classWeights: Vector(1, 2, 3)), scores);
    }

    /// <summary>Classes that do not exist are refused, and so are targets that do not fit.</summary>
    [Fact]
    public void CrossEntropyRefusesWrongTargets() {
        foreach (float wrong in new[] { 2f, -1f, 0.5f }) {
            Assert.Throws<ArgumentOutOfRangeException>(() => Losses.CrossEntropy(Tensor.Zeros(2, 2), Vector(0, wrong)));
            Assert.Throws<ArgumentOutOfRangeException>(() => Losses.MaskedCrossEntropy(Tensor.Zeros(2, 2), Vector(0, wrong)));
        }
        Assert.ThrowsAny<ArgumentException>(() => Losses.MaskedCrossEntropy(Tensor.Zeros(2, 2), Vector(0, 1, 1)));
    }

    /// <summary>Binary cross-entropy from logits.</summary>
    [Fact] public void Bce() => AssertLoss(Ln2, Losses.BceWithLogits(Vector(0, 0), Vector(0, 1)));

    /// <summary>Large logits stay finite.</summary>
    [Fact] public void BceIsStableForLargeLogits() => AssertLoss(0, Losses.BceWithLogits(Vector(200, -200), Vector(1, 0)));

    /// <summary>Focal loss.</summary>
    [Fact] public void Focal() => AssertLoss(0.25 * 0.25 * Ln2, Losses.FocalBinary(Vector(0), Vector(1)));

    /// <summary>Cross-entropy with label smoothing.</summary>
    [Fact] public void SmoothedCrossEntropy() => AssertLoss(Ln2, Losses.SmoothedCrossEntropy(Tensor.Zeros(1, 2), Vector(0)));

    /// <summary>Equal distributions have divergence 0.</summary>
    [Fact]
    public void KlOfEqualDistributionsIsZero() {
        Tensor logProbabilities = Check.Of([MathF.Log(0.25f), MathF.Log(0.75f)], 1, 2);
        AssertLoss(0, Losses.KlDiv(logProbabilities, logProbabilities));
    }

    /// <summary>Adding probabilities in log space.</summary>
    [Fact]
    public void LogAdd() {
        Check.Close(Ln2, Losses.LogAdd(0, 0));
        Check.Close(3, Losses.LogAdd(float.NegativeInfinity, 3));
    }

    /// <summary>A table filled with the log of one half.</summary>
    /// <returns>The table.</returns>
    /// <param name="timeSteps">Number of rows.</param>
    static float[,] Half(int timeSteps) {
        float[,] values = new float[timeSteps, 2];
        for (int i = 0; i < timeSteps; i++) {
            values[i, 0] = values[i, 1] = MathF.Log(0.5f);
        }
        return values;
    }

    // One label over two frames: 3 of the 4 paths collapse to it.
    /// <summary>Connectionist temporal classification loss.</summary>
    [Fact] public void Ctc() => Check.Close(-Math.Log(0.75), Losses.CtcLoss(Half(2), [1]));

    /// <summary>An empty label list means all blanks.</summary>
    [Fact] public void CtcWithNoLabels() => Check.Close(2 * Ln2, Losses.CtcLoss(Half(2), []));

    /// <summary>Transducer loss.</summary>
    [Fact]
    public void Rnnt() {
        float logHalf = MathF.Log(0.5f);
        Check.Close(-2 * logHalf, Losses.RnntLoss(new float[,] { { logHalf, logHalf } }, new float[,] { { logHalf } }));
    }

    /// <summary>Every pair counts, and captions that appear twice belong to both images.</summary>
    [Fact]
    public void PairLossAsksEveryPair() {
        Tensor scores = Check.Of([2, -1, 0.5f, 3], 2, 2);
        static double Cost(double score, bool together) => Math.Log(1 + Math.Exp(together ? -score : score));
        AssertLoss((Cost(2, true) + Cost(-1, false) + Cost(0.5, false) + Cost(3, true)) / 2, new PairLoss().Compute(scores, Check.Of([4, 7], 2)));
        AssertLoss((Cost(2, true) + Cost(-1, true) + Cost(0.5, true) + Cost(3, true)) / 2, new PairLoss().Compute(scores, Check.Of([7, 7], 2)));
        Assert.Throws<ArgumentException>(() => new PairLoss().Compute(Tensor.Zeros(2, 3), Tensor.Zeros(2)));
    }

    /// <summary>Contrastive loss on unrelated pairs.</summary>
    [Fact]
    public void InfoNceWithOrthogonalPairs()
        => AssertLoss(Math.Log(1 + Math.Exp(-1)), Losses.InfoNce(Tensor.Eye(2), Tensor.Eye(2), temperature: 1));

    /// <summary>Triplet loss.</summary>
    [Fact]
    public void Triplet() {
        Tensor anchor = Check.Of([0, 0], 1, 2);
        AssertLoss(0.5, Losses.Triplet(anchor, Check.Of([3, 4], 1, 2), Check.Of([0, 5.5f], 1, 2)));
    }

    /// <summary>Perfect masks have no loss.</summary>
    [Fact]
    public void DiceAndIouOfPerfectMasksAreZero() {
        AssertLoss(0, Losses.DiceLoss(Vector(1, 0), Vector(1, 0)));
        AssertLoss(0, Losses.IouLoss(Vector(1, 0), Vector(1, 0)));
    }

    /// <summary>The overlap of areas over several classes, by hand. Ignored pixels change nothing, and the slope is right.</summary>
    [Fact]
    public void PixelDice() {
        Tensor even = Tensor.Zeros(1, 2, 1, 4), target = Check.Of([0, 0, 0, 1], 1, 1, 4);
        // Every chance is a half: class 0 has 2 * 1.5 of 2 + 3, and class 1 has 2 * 0.5 of 2 + 1.
        AssertLoss(1 - (3.0 / 5 + 1.0 / 3) / 2, Losses.PixelDice(even, target, smoothing: 0));
        Tensor sure = Check.Of([50, 50, 50, 0, 0, 0, 0, 50], 1, 2, 1, 4);
        AssertLoss(0, Losses.PixelDice(sure, target));
        AssertLoss(0, Losses.PixelDice(sure, Check.Of([-100, 0, 0, 1], 1, 1, 4)));
        Tensor scores = Tensor.Randn(2, 3, 2, 3), truth = Check.Of([0, 1, 2, 2, -100, 1, 0, 0, 1, 2, 2, 0], 2, 2, 3);
        Check.Gradient(input => new PixelOverlapLoss(0.4f).Compute(input, truth), scores);
    }

    /// <summary>Elements at their goal have no slope, and others are pulled toward it.</summary>
    [Fact]
    public void QualityFocal() {
        AssertLoss(0.25 * Ln2, Losses.QualityFocal(Vector(0), Vector(1)).Sum());
        AssertLoss(0, Losses.QualityFocal(Vector(0), Vector(0.5f)).Sum());
        Check.Gradient(scores => Losses.QualityFocal(scores, Vector(0, 0.3f, 1)).Sum(), Vector(0.5f, -1, 2));
    }

    /// <summary>Generator and discriminator losses.</summary>
    [Fact]
    public void Gan() {
        AssertLoss(2 * Ln2, Losses.DLoss(Vector(0), Vector(0)));
        AssertLoss(Ln2, Losses.GLoss(Vector(0)));
    }

    /// <summary>Predicting the noise exactly gives 0.</summary>
    [Fact]
    public void DiffusionLossIsZeroForAPerfectModel() {
        Tensor cleanImages = Tensor.Zeros(2, 1, 1, 1);
        Tensor alphaBar = Tensor.Full(0.75f, 2, 1, 1, 1);
        AssertLoss(0, Losses.DiffusionLoss(cleanImages, alphaBar, Tensor.Zeros(2), (noisyImages, timeSteps) => noisyImages / 0.5f));
    }

    /// <summary>Loss on feature layers.</summary>
    [Fact] public void Perceptual() => AssertLoss(2, Losses.Perceptual(Vector(1), Vector(0), [values => values, values => values * 2], [2, 0]));

    /// <summary>Preference loss when both answers tie.</summary>
    [Fact] public void DpoAtZeroMargin() => AssertLoss(Ln2, Losses.Dpo(Vector(1), Vector(2), Vector(1), Vector(2)));
}

/// <summary>Tests for weight initializers.</summary>
public class InitializerTests {
    /// <summary>Input and output counts of a weight shape.</summary>
    [Fact]
    public void Fans() {
        Assert.Equal((3, 4), Initializers.Fans([4, 3]));
        Assert.Equal((72, 144), Initializers.Fans([16, 8, 3, 3]));
    }

    /// <summary>Checks that every value is inside plus or minus a limit.</summary>
    /// <param name="tensor">Values to check.</param>
    /// <param name="limit">Largest allowed absolute value.</param>
    static void Within(Tensor tensor, float limit) => Assert.All(tensor.ToArray(), value => Assert.InRange(value, -limit, limit));

    /// <summary>Standard deviation around zero.</summary>
    /// <returns>The deviation.</returns>
    /// <param name="tensor">Values to measure.</param>
    static double Std(Tensor tensor) => Math.Sqrt(tensor.ToArray().Average(value => (double) value * value));

    /// <summary>Values stay inside the range.</summary>
    [Fact] public void Uniform() => Assert.All(Initializers.Uniform([1000], 2, 3).ToArray(), value => Assert.InRange(value, 2f, 3f));

    /// <summary>Mean and spread are as asked.</summary>
    [Fact] public void Normal() => Check.Close(2, Std(Initializers.Normal([100, 100], 0, 2)), 0.1);

    /// <summary>Xavier uniform limits.</summary>
    [Fact] public void XavierUniform() => Within(Initializers.XavierUniform([100, 100]), MathF.Sqrt(6f / 200));

    /// <summary>Xavier normal spread.</summary>
    [Fact] public void XavierNormal() => Check.Close(0.1, Std(Initializers.XavierNormal([100, 100])), 0.01);

    /// <summary>He uniform limits.</summary>
    [Fact] public void HeUniform() => Within(Initializers.HeUniform([100, 100]), MathF.Sqrt(2f) * MathF.Sqrt(3f / 100) + 1e-6f);

    /// <summary>He normal spread.</summary>
    [Fact] public void HeNormal() => Check.Close(Math.Sqrt(2) / 10, Std(Initializers.HeNormal([100, 100])), 0.01);

    /// <summary>No value leaves the range.</summary>
    [Fact]
    public void TruncatedNormalStaysInRange() {
        Random random = new(5);
        for (int i = 0; i < 1000; i++) {
            Assert.InRange(Initializers.TruncatedNormal(random, 0, 1, -0.5f, 0.5f), -0.5f, 0.5f);
        }
    }

    /// <summary>Rows or columns are orthogonal.</summary>
    /// <param name="rows">Number of rows.</param>
    /// <param name="cols">Number of columns.</param>
    [Theory]
    [InlineData(4, 2)]
    [InlineData(2, 4)]
    public void Orthogonal(int rows, int cols) {
        Tensor weights = Initializers.Orthogonal(rows, cols);
        Assert.Equal([rows, cols], weights.Shape);
        Tensor gram = rows >= cols ? weights.T.MatMul(weights) : weights.MatMul(weights.T);
        Check.Close([1, 0, 0, 1], gram);
    }
}
