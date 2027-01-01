namespace Grove.Train.Tests;

/// <summary>Tests for low-rank adapters.</summary>
public class LoraTests {
    /// <summary>The adapter output is added to the base output.</summary>
    [Fact]
    public void AddsLowRankTermToTheBase() {
        Tensor output = Lora.Dense(Check.Of([1, 2], 1, 2), Check.Of([1, 1], 1, 2), Check.Of([1], 1),
                           Check.Of([1, 0], 1, 2), Check.Of([3], 1, 1), alpha: 2, rank: 1);
        Check.Close([1, 1], [10], output);
    }

    /// <summary>A value maps to the closest table entry.</summary>
    [Fact] public void NearestCode() => Assert.Equal((byte) 2, Quantization.NearestCode(0.4f, [-1, 0, 0.5f, 1]));
}

/// <summary>Tests for integer quantization.</summary>
public class QuantizationTests {
    /// <summary>Symmetric quantization.</summary>
    [Fact]
    public void Symmetric() {
        (int[]? codes, float scale) = Quantization.QuantSym([-1, 0.5f, 1], 8);
        Assert.Equal([-127, 64, 127], codes);
        Check.Close(1.0 / 127, scale);
    }

    /// <summary>All zeros give a scale of 1.</summary>
    [Fact] public void SymmetricZeros() => Check.Close(1, Quantization.QuantSym([0, 0], 4).Scale);

    /// <summary>Quantization with a zero point.</summary>
    [Fact]
    public void Asymmetric() {
        (int[]? codes, float scale, int zeroPoint) = Quantization.QuantAsym([-1, 0, 2], 8);
        Assert.Equal([0, 85, 255], codes);
        Assert.Equal(85, zeroPoint);
        Check.Close(3.0 / 255, scale);
    }
}

/// <summary>Tests for distillation and pruning.</summary>
public class DistillationAndPruningTests {
    /// <summary>A student equal to the teacher adds no distillation loss.</summary>
    [Fact]
    public void MatchingTeacherLeavesOnlyCrossEntropy() {
        Tensor logits = Tensor.Zeros(1, 2);
        Check.Close(0.5 * Math.Log(2), Distillation.Loss(logits, logits, Check.Of([0], 1)).Item());
    }

    /// <summary>The smallest weights are masked.</summary>
    [Fact]
    public void PruneDropsTheSmallest()
        => Check.Close([0, 1, 0, 1], Pruning.Mask(Check.Of([0.1f, -3, 0.2f, 4], 4), 0.5f));

    /// <summary>Sparsity 0 removes nothing.</summary>
    [Fact] public void ZeroSparsityKeepsAll() => Check.Close([1, 1], Pruning.Mask(Check.Of([0, 1], 2), 0));
}

/// <summary>Tests for mixed precision loss scaling.</summary>
public class LossScalerTests {
    /// <summary>Finite gradients are unscaled and the factor grows.</summary>
    [Fact]
    public void UnscalesAndGrows() {
        LossScaler scaler = new() { Scale = 4 };
        Parameter parameter = Check.Param([0], [8], 1);
        Assert.True(scaler.Unscale([parameter], growthInterval: 1));
        Check.Close([2], parameter.Grad);
        Check.Close(8, scaler.Scale);
    }

    /// <summary>A weight without a gradient is left alone.</summary>
    [Fact]
    public void SkipsWeightsWithoutGradient() {
        Parameter idle = new() { Value = Tensor.Ones(1) };
        Assert.True(new LossScaler().Unscale([idle, Check.Param([0], [8], 1)]));
        Assert.Null(idle.Grad);
    }

    /// <summary>Infinite gradients skip the step and shrink the factor.</summary>
    [Fact]
    public void OverflowSkipsAndShrinks() {
        LossScaler scaler = new() { Scale = 4 };
        Assert.False(scaler.Unscale([Check.Param([0], [float.PositiveInfinity], 1)]));
        Check.Close(2, scaler.Scale);
    }
}

/// <summary>Tests for reinforcement learning formulas.</summary>
public class ReinforcementLearningTests {
    /// <summary>Discounted returns.</summary>
    [Fact] public void Returns() => Check.Close([1.75f, 1.5f, 1], ReinforcementLearning.Returns([1, 1, 1], 0.5f));

    /// <summary>Policy gradient loss.</summary>
    [Fact]
    public void ReinforceLoss()
        => Check.Close(2.5, ReinforcementLearning.ReinforceLoss(Check.Of([-1, -2], 2), Check.Of([1, 2], 2)).Item());

    /// <summary>One Q-learning update.</summary>
    [Fact]
    public void QUpdate() {
        float[,] qTable = new float[,] { { 0, 0 }, { 1, 2 } };
        ReinforcementLearning.QUpdate(qTable, 0, 1, 1, 1, done: false, learningRate: 0.5f, discount: 0.5f);
        Check.Close(1, qTable[0, 1]);
    }

    /// <summary>A finished episode has no future value.</summary>
    [Fact]
    public void QUpdateIgnoresFutureWhenDone() {
        float[,] qTable = new float[,] { { 0, 0 }, { 1, 2 } };
        ReinforcementLearning.QUpdate(qTable, 0, 0, 1, 1, done: true, learningRate: 0.5f);
        Check.Close(0.5, qTable[0, 0]);
    }

    /// <summary>Generalized advantage estimation.</summary>
    [Fact]
    public void Gae()
        => Check.Close([1.5f, 1], ReinforcementLearning.Gae([1, 1], [0, 0], 0, discount: 0.5f, smoothing: 1));

    /// <summary>Large policy changes are clipped.</summary>
    [Fact]
    public void PpoClipsTheRatio() {
        Tensor loss = ReinforcementLearning.PpoLoss(Check.Of([MathF.Log(2)], 1), Tensor.Zeros(1), Tensor.Ones(1));
        Check.Close(-1.2, loss.Item());
    }

    /// <summary>Advantages have mean 0 and deviation 1.</summary>
    [Fact]
    public void GrpoAdvantagesAreStandardized()
        => Check.Close([-0.70704f, 0.70704f], ReinforcementLearning.GrpoAdvantages(Check.Of([1, 3], 2)));

    /// <summary>Masked tokens do not count.</summary>
    [Fact]
    public void GrpoLossIgnoresMaskedTokens() {
        Tensor logProbabilities = Check.Of([0, 9], 1, 2);
        Tensor loss = ReinforcementLearning.GrpoLoss(logProbabilities, logProbabilities, logProbabilities, Check.Of([2], 1), Check.Of([1, 0], 1, 2));
        Check.Close(-2, loss.Item());
    }

    /// <summary>Reward loss when both answers score the same.</summary>
    [Fact]
    public void RewardLossAtEqualScores()
        => Check.Close(Math.Log(2), ReinforcementLearning.RewardLoss(Tensor.Zeros(2), Tensor.Zeros(2)).Item());
}

/// <summary>Tests for data and model parallel math.</summary>
public class ParallelismTests {
    /// <summary>Gradients from several workers are averaged.</summary>
    [Fact]
    public void GradientsAreAveraged() {
        Parameter[][] replicas = [[Check.Param([0], [1], 1)], [Check.Param([0], [3], 1)]];
        Parallelism.AverageGradients(replicas);
        Check.Close([2], replicas[0][0].Grad);
        Check.Close([2], replicas[1][0].Grad);
    }

    /// <summary>A copy without a gradient counts as 0, and a weight without any stays as it is.</summary>
    [Fact]
    public void MissingGradientsCountAsZero() {
        Parameter idle = new() { Value = Tensor.Ones(1) }, unused = new() { Value = Tensor.Ones(1) };
        Parallelism.AverageGradients([[idle, unused], [Check.Param([0], [3], 1), unused]]);
        Check.Close([1.5f], idle.Grad);
        Assert.Null(unused.Grad);
    }

    /// <summary>Sample input shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor MakeInput() => Check.Of([1, 2], 1, 2);

    /// <summary>Splitting output columns gives the full result.</summary>
    [Fact]
    public void ColumnSplitConcatenates()
        => Check.Close([1, 2], [1, 2], Parallelism.ColumnParallel(MakeInput(), [Check.Of([1, 0], 2, 1), Check.Of([0, 1], 2, 1)]));

    /// <summary>Splitting input rows gives the full result.</summary>
    [Fact]
    public void RowSplitSums()
        => Check.Close([1, 1], [11], Parallelism.RowParallel(
            [Check.Of([1], 1, 1), Check.Of([2], 1, 1)], [Check.Of([3], 1, 1), Check.Of([4], 1, 1)]));

    /// <summary>Idle share of a pipeline.</summary>
    [Fact] public void Bubble() => Check.Close(0.2, Parallelism.Bubble(3, 8));

    /// <summary>Memory per GPU for each sharding stage.</summary>
    /// <param name="stage">Sharding stage.</param>
    /// <param name="expected">Wanted bytes per GPU.</param>
    [Theory]
    [InlineData(1, 700)]
    [InlineData(2, 550)]
    [InlineData(3, 400)]
    public void ShardedBytesPerGpu(int stage, double expected)
        => Check.Close(expected, Parallelism.ZeroBytesPerGpu(100, 4, stage));
}
