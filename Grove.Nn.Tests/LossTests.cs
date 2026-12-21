namespace Grove.Nn.Tests;

public class LossTests {
    static readonly double Ln2 = Math.Log(2);
    static Tensor Vector(params float[] values) => Check.Of(values, values.Length);
    static void AssertLoss(double expected, Tensor loss) => Check.Close(expected, loss.Item());

    [Fact] public void Mse() => AssertLoss(5, Losses.Mse(Vector(1, 3), Vector(0, 0)));
    [Fact] public void Mae() => AssertLoss(2, Losses.Mae(Vector(1, -3), Vector(0, 0)));
    [Fact] public void Huber() => AssertLoss(1.5, Losses.Huber(Vector(0.5f, 3.375f), Vector(0, 0)));
    [Fact] public void Nll() => AssertLoss(2, Losses.Nll(Check.Of([-1, -5, -5, -3], 2, 2), Vector(0, 1)));
    [Fact] public void CrossEntropy() => AssertLoss(Ln2, Losses.CrossEntropy(Tensor.Zeros(2, 2), Vector(0, 1)));
    [Fact] public void Bce() => AssertLoss(Ln2, Losses.BceWithLogits(Vector(0, 0), Vector(0, 1)));
    [Fact] public void BceIsStableForLargeLogits() => AssertLoss(0, Losses.BceWithLogits(Vector(200, -200), Vector(1, 0)));
    [Fact] public void Focal() => AssertLoss(0.25 * 0.25 * Ln2, Losses.FocalBinary(Vector(0), Vector(1)));
    [Fact] public void SmoothedCrossEntropy() => AssertLoss(Ln2, Losses.SmoothedCrossEntropy(Tensor.Zeros(1, 2), Vector(0)));

    [Fact]
    public void KlOfEqualDistributionsIsZero() {
        var logProbabilities = Check.Of([MathF.Log(0.25f), MathF.Log(0.75f)], 1, 2);
        AssertLoss(0, Losses.KlDiv(logProbabilities, logProbabilities));
    }

    [Fact]
    public void LogAdd() {
        Check.Close(Ln2, Losses.LogAdd(0, 0));
        Check.Close(3, Losses.LogAdd(float.NegativeInfinity, 3));
    }

    static float[,] Half(int timeSteps) {
        var values = new float[timeSteps, 2];
        for (int i = 0; i < timeSteps; i++) values[i, 0] = values[i, 1] = MathF.Log(0.5f);
        return values;
    }

    // One label over two frames: 3 of the 4 paths collapse to it.
    [Fact] public void Ctc() => Check.Close(-Math.Log(0.75), Losses.CtcLoss(Half(2), [1]));
    [Fact] public void CtcWithNoLabels() => Check.Close(2 * Ln2, Losses.CtcLoss(Half(2), []));

    [Fact]
    public void Rnnt() {
        var logHalf = MathF.Log(0.5f);
        Check.Close(-2 * logHalf, Losses.RnntLoss(new float[,] { { logHalf, logHalf } }, new float[,] { { logHalf } }));
    }

    [Fact]
    public void InfoNceWithOrthogonalPairs()
        => AssertLoss(Math.Log(1 + Math.Exp(-1)), Losses.InfoNce(Tensor.Eye(2), Tensor.Eye(2), temperature: 1));

    [Fact]
    public void Triplet() {
        var anchor = Check.Of([0, 0], 1, 2);
        AssertLoss(0.5, Losses.Triplet(anchor, Check.Of([3, 4], 1, 2), Check.Of([0, 5.5f], 1, 2)));
    }

    [Fact]
    public void DiceAndIouOfPerfectMasksAreZero() {
        AssertLoss(0, Losses.DiceLoss(Vector(1, 0), Vector(1, 0)));
        AssertLoss(0, Losses.IouLoss(Vector(1, 0), Vector(1, 0)));
    }

    [Fact]
    public void Gan() {
        AssertLoss(2 * Ln2, Losses.DLoss(Vector(0), Vector(0)));
        AssertLoss(Ln2, Losses.GLoss(Vector(0)));
    }

    [Fact]
    public void DiffusionLossIsZeroForAPerfectModel() {
        var cleanImages = Tensor.Zeros(2, 1, 1, 1);
        var alphaBar = Tensor.Full(0.75f, 2, 1, 1, 1);
        AssertLoss(0, Losses.DiffusionLoss(cleanImages, alphaBar, Tensor.Zeros(2), (noisyImages, timeSteps) => noisyImages / 0.5f));
    }

    [Fact] public void Perceptual() => AssertLoss(2, Losses.Perceptual(Vector(1), Vector(0), [values => values, values => values * 2], [2, 0]));
    [Fact] public void DpoAtZeroMargin() => AssertLoss(Ln2, Losses.Dpo(Vector(1), Vector(2), Vector(1), Vector(2)));
}

public class InitializerTests {
    [Fact]
    public void Fans() {
        Assert.Equal((3, 4), Initializers.Fans([4, 3]));
        Assert.Equal((72, 144), Initializers.Fans([16, 8, 3, 3]));
    }

    static void Within(Tensor tensor, float limit) => Assert.All(tensor.ToArray(), value => Assert.InRange(value, -limit, limit));
    static double Std(Tensor tensor) => Math.Sqrt(tensor.ToArray().Average(value => (double) value * value));

    [Fact] public void Uniform() => Assert.All(Initializers.Uniform([1000], 2, 3).ToArray(), value => Assert.InRange(value, 2f, 3f));
    [Fact] public void Normal() => Check.Close(2, Std(Initializers.Normal([100, 100], 0, 2)), 0.1);
    [Fact] public void XavierUniform() => Within(Initializers.XavierUniform([100, 100]), MathF.Sqrt(6f / 200));
    [Fact] public void XavierNormal() => Check.Close(0.1, Std(Initializers.XavierNormal([100, 100])), 0.01);
    [Fact] public void HeUniform() => Within(Initializers.HeUniform([100, 100]), MathF.Sqrt(2f) * MathF.Sqrt(3f / 100) + 1e-6f);
    [Fact] public void HeNormal() => Check.Close(Math.Sqrt(2) / 10, Std(Initializers.HeNormal([100, 100])), 0.01);

    [Fact]
    public void TruncatedNormalStaysInRange() {
        var random = new Random(5);
        for (int i = 0; i < 1000; i++) Assert.InRange(Initializers.TruncatedNormal(random, 0, 1, -0.5f, 0.5f), -0.5f, 0.5f);
    }

    [Theory]
    [InlineData(4, 2)]
    [InlineData(2, 4)]
    public void Orthogonal(int rows, int cols) {
        var weights = Initializers.Orthogonal(rows, cols);
        Assert.Equal(new[] { rows, cols }, weights.Shape);
        var gram = rows >= cols ? weights.T.MatMul(weights) : weights.MatMul(weights.T);
        Check.Close([1, 0, 0, 1], gram);
    }
}
