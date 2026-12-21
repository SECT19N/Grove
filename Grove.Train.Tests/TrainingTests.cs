namespace Grove.Train.Tests;

public class LoraTests {
    [Fact]
    public void AddsLowRankTermToTheBase() {
        var output = Lora.Dense(Check.Of([1, 2], 1, 2), Check.Of([1, 1], 1, 2), Check.Of([1], 1),
                           Check.Of([1, 0], 1, 2), Check.Of([3], 1, 1), alpha: 2, rank: 1);
        Check.Close([1, 1], [10], output);
    }

    [Fact] public void NearestCode() => Assert.Equal((byte) 2, Quantization.NearestCode(0.4f, [-1, 0, 0.5f, 1]));
}

public class QuantizationTests {
    [Fact]
    public void Symmetric() {
        var (codes, scale) = Quantization.QuantSym([-1, 0.5f, 1], 8);
        Assert.Equal(new[] { -127, 64, 127 }, codes);
        Check.Close(1.0 / 127, scale);
    }

    [Fact] public void SymmetricZeros() => Check.Close(1, Quantization.QuantSym([0, 0], 4).Scale);

    [Fact]
    public void Asymmetric() {
        var (codes, scale, zeroPoint) = Quantization.QuantAsym([-1, 0, 2], 8);
        Assert.Equal(new[] { 0, 85, 255 }, codes);
        Assert.Equal(85, zeroPoint);
        Check.Close(3.0 / 255, scale);
    }
}

public class DistillationAndPruningTests {
    [Fact]
    public void MatchingTeacherLeavesOnlyCrossEntropy() {
        var logits = Tensor.Zeros(1, 2);
        Check.Close(0.5 * Math.Log(2), Distillation.Loss(logits, logits, Check.Of([0], 1)).Item());
    }

    [Fact]
    public void PruneDropsTheSmallest()
        => Check.Close([0, 1, 0, 1], Pruning.Mask(Check.Of([0.1f, -3, 0.2f, 4], 4), 0.5f));

    [Fact] public void ZeroSparsityKeepsAll() => Check.Close([1, 1], Pruning.Mask(Check.Of([0, 1], 2), 0));
}

public class LossScalerTests {
    [Fact]
    public void UnscalesAndGrows() {
        var scaler = new LossScaler { Scale = 4 };
        var parameter = Check.Param([0], [8], 1);
        Assert.True(scaler.Unscale([parameter], growthInterval: 1));
        Check.Close([2], parameter.Grad);
        Check.Close(8, scaler.Scale);
    }

    [Fact]
    public void OverflowSkipsAndShrinks() {
        var scaler = new LossScaler { Scale = 4 };
        Assert.False(scaler.Unscale([Check.Param([0], [float.PositiveInfinity], 1)]));
        Check.Close(2, scaler.Scale);
    }
}

public class ReinforcementLearningTests {
    [Fact] public void Returns() => Check.Close([1.75f, 1.5f, 1], ReinforcementLearning.Returns([1, 1, 1], 0.5f));

    [Fact]
    public void ReinforceLoss()
        => Check.Close(2.5, ReinforcementLearning.ReinforceLoss(Check.Of([-1, -2], 2), Check.Of([1, 2], 2)).Item());

    [Fact]
    public void QUpdate() {
        var qTable = new float[,] { { 0, 0 }, { 1, 2 } };
        ReinforcementLearning.QUpdate(qTable, 0, 1, 1, 1, done: false, learningRate: 0.5f, discount: 0.5f);
        Check.Close(1, qTable[0, 1]);
    }

    [Fact]
    public void QUpdateIgnoresFutureWhenDone() {
        var qTable = new float[,] { { 0, 0 }, { 1, 2 } };
        ReinforcementLearning.QUpdate(qTable, 0, 0, 1, 1, done: true, learningRate: 0.5f);
        Check.Close(0.5, qTable[0, 0]);
    }

    [Fact]
    public void Gae()
        => Check.Close([1.5f, 1], ReinforcementLearning.Gae([1, 1], [0, 0], 0, discount: 0.5f, smoothing: 1));

    [Fact]
    public void PpoClipsTheRatio() {
        var loss = ReinforcementLearning.PpoLoss(Check.Of([MathF.Log(2)], 1), Tensor.Zeros(1), Tensor.Ones(1));
        Check.Close(-1.2, loss.Item());
    }

    [Fact]
    public void GrpoAdvantagesAreStandardized()
        => Check.Close([-0.70704f, 0.70704f], ReinforcementLearning.GrpoAdvantages(Check.Of([1, 3], 2)));

    [Fact]
    public void GrpoLossIgnoresMaskedTokens() {
        var logProbabilities = Check.Of([0, 9], 1, 2);
        var loss = ReinforcementLearning.GrpoLoss(logProbabilities, logProbabilities, logProbabilities, Check.Of([2], 1), Check.Of([1, 0], 1, 2));
        Check.Close(-2, loss.Item());
    }

    [Fact]
    public void RewardLossAtEqualScores()
        => Check.Close(Math.Log(2), ReinforcementLearning.RewardLoss(Tensor.Zeros(2), Tensor.Zeros(2)).Item());
}

public class ParallelismTests {
    [Fact]
    public void GradientsAreAveraged() {
        Parameter[][] replicas = [[Check.Param([0], [1], 1)], [Check.Param([0], [3], 1)]];
        Parallelism.AverageGradients(replicas);
        Check.Close([2], replicas[0][0].Grad);
        Check.Close([2], replicas[1][0].Grad);
    }

    static Tensor MakeInput() => Check.Of([1, 2], 1, 2);

    [Fact]
    public void ColumnSplitConcatenates()
        => Check.Close([1, 2], [1, 2], Parallelism.ColumnParallel(MakeInput(), [Check.Of([1, 0], 2, 1), Check.Of([0, 1], 2, 1)]));

    [Fact]
    public void RowSplitSums()
        => Check.Close([1, 1], [11], Parallelism.RowParallel(
            [Check.Of([1], 1, 1), Check.Of([2], 1, 1)], [Check.Of([3], 1, 1), Check.Of([4], 1, 1)]));

    [Fact] public void Bubble() => Check.Close(0.2, Parallelism.Bubble(3, 8));

    [Theory]
    [InlineData(1, 700)]
    [InlineData(2, 550)]
    [InlineData(3, 400)]
    public void ShardedBytesPerGpu(int stage, double expected)
        => Check.Close(expected, Parallelism.ZeroBytesPerGpu(100, 4, stage));
}
