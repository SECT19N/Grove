namespace Grove.Nn.Tests;

public class LayerTests {
    [Fact]
    public void Dense()
        => Check.Close([1, 1], [12], Layers.Dense(Check.Of([1, 2], 1, 2), Check.Of([3, 4], 1, 2), Check.Of([1], 1)));

    [Fact]
    public void Embedding()
        => Check.Close([1, 2, 2], [3, 4, 1, 2], Layers.Embedding(Check.Of([1, 0], 1, 2), Check.Of([1, 2, 3, 4], 2, 2)));

    [Fact]
    public void GlobalAvgPool()
        => Check.Close([1, 1], [2.5f], Layers.GlobalAvgPool(Check.Of([1, 2, 3, 4], 1, 1, 2, 2)));

    [Fact]
    public void GcnOfOneIsolatedNodeIsReluOfLinear()
        => Check.Close([1, 1], [6], Graph.GcnLayer(Tensor.Zeros(1, 1), Check.Of([2], 1, 1), Check.Of([3], 1, 1)));
}

public class ActivationTests {
    static Tensor MakeInput() => Check.Of([-1, 0, 2], 3);

    [Fact] public void Relu() => Check.Close([0, 0, 2], Activations.Relu(MakeInput()));
    [Fact] public void LeakyRelu() => Check.Close([-0.1f, 0, 2], Activations.LeakyRelu(MakeInput(), 0.1f));
    [Fact] public void Gelu() => Check.Close([-0.158655f, 0, 1.954500f], Activations.Gelu(MakeInput()));
    [Fact] public void GeluTanh() => Check.Close([-0.158808f, 0, 1.954598f], Activations.GeluTanh(MakeInput()), 1e-3);
    [Fact] public void Silu() => Check.Close([-0.268941f, 0, 1.761594f], Activations.Silu(MakeInput()));
    [Fact] public void Sigmoid() => Check.Close([0.268941f, 0.5f, 0.880797f], Activations.Sigmoid(MakeInput()));
    [Fact] public void Tanh() => Check.Close([-0.761594f, 0, 0.964028f], Activations.Tanh(MakeInput()));

    [Fact] public void SoftmaxDoesNotOverflow() => Check.Close([0.5f, 0.5f], Activations.Softmax(Check.Of([1000, 1000], 2)));
    [Fact] public void LogSoftmax() => Check.Close([-0.693147f, -0.693147f], Activations.LogSoftmax(Check.Of([5, 5], 2)));

    [Fact]
    public void SoftmaxBackward()
        => Check.Close([0.25f, -0.25f], Activations.SoftmaxBackward(Check.Of([0.5f, 0.5f], 2), Check.Of([1, 0], 2)));
}

public class NormTests {
    static Tensor MakeInput() => Check.Of([1, 3], 1, 2, 1, 1);

    [Fact]
    public void LayerNorm()
        => Check.Close([-1, 1], Norms.LayerNorm(Check.Of([1, 3], 1, 2), Tensor.Ones(2), Tensor.Zeros(2)));

    [Fact]
    public void RmsNorm()
        => Check.Close([0.848528f, 1.131371f], Norms.RmsNorm(Check.Of([3, 4], 1, 2), Tensor.Ones(2)));

    [Fact]
    public void GroupNorm()
        => Check.Close([-1, 1], Norms.GroupNorm(MakeInput(), 1, Tensor.Ones(1, 2, 1, 1), Tensor.Zeros(1, 2, 1, 1)));

    [Fact]
    public void InstanceNormOfOnePixelIsZero()
        => Check.Close([0, 0], Norms.InstanceNorm(MakeInput(), Tensor.Ones(1, 2, 1, 1), Tensor.Zeros(1, 2, 1, 1)));

    [Fact]
    public void BatchNormTrainingUpdatesRunningStats() {
        var input = Check.Of([1, 3], 2, 1, 1, 1);
        var mean = Tensor.Zeros(1, 1, 1, 1); var variance = Tensor.Ones(1, 1, 1, 1);
        var output = Norms.BatchNorm2d(input, Tensor.Ones(1, 1, 1, 1), Tensor.Zeros(1, 1, 1, 1), ref mean, ref variance, training: true);
        Check.Close([-1, 1], output);
        Check.Close([0.2f], mean);
        Check.Close([1.1f], variance);
    }

    [Fact]
    public void BatchNormEvalUsesRunningStats() {
        var mean = Check.Of([1], 1, 1, 1, 1); var variance = Check.Of([4], 1, 1, 1, 1);
        var output = Norms.BatchNorm2d(Check.Of([5], 1, 1, 1, 1), Tensor.Ones(1, 1, 1, 1), Tensor.Zeros(1, 1, 1, 1),
                                  ref mean, ref variance, training: false);
        Check.Close([2], output);
    }
}

public class RegularizationTests {
    [Fact]
    public void DropoutIsIdentityInEval() {
        var input = Tensor.Ones(4);
        Assert.Same(input, Regularization.Dropout(input, 0.5f, training: false));
    }

    [Fact]
    public void DropoutScalesKeptValues() {
        var output = Regularization.Dropout(Tensor.Ones(10_000), 0.5f, training: true).ToArray();
        Assert.All(output, value => Assert.True(value == 0 || value == 2));
        Check.Close(1, output.Average(), 0.06);
    }

    [Fact]
    public void DropPathDropsWholeSamples() {
        var output = Regularization.DropPath(Tensor.Ones(64, 3), 0.5f, training: true).ToArray();
        for (int sample = 0; sample < 64; sample++) Assert.True(output[3 * sample] == output[3 * sample + 1] && output[3 * sample] == output[3 * sample + 2]);
    }
}

public class RecurrentTests {
    static Tensor Zeros(int rows, int columns) => Tensor.Zeros(rows, columns);

    [Fact]
    public void RnnCell() {
        var hidden = Recurrent.RnnCell(Check.Of([1], 1, 1), Zeros(1, 1), Check.Of([1], 1, 1), Tensor.Zeros(1), Zeros(1, 1), Tensor.Zeros(1));
        Check.Close([0.761594f], hidden);
    }

    [Fact]
    public void LstmCellWithZeroWeightsHalvesTheCell() {
        var (hidden, columns) = Recurrent.LstmCell(Zeros(1, 1), Zeros(1, 1), Check.Of([2], 1, 1), Zeros(4, 1), Zeros(4, 1), Tensor.Zeros(4));
        Check.Close([1], columns);
        Check.Close([0.380797f], hidden);
    }

    [Fact]
    public void GruCellWithZeroWeightsHalvesTheState() {
        var hidden = Recurrent.GruCell(Zeros(1, 1), Check.Of([2], 1, 1), Zeros(3, 1), Tensor.Zeros(3), Zeros(3, 1), Tensor.Zeros(3));
        Check.Close([1], hidden);
    }
}

public class AttentionTests {
    [Fact]
    public void EqualScoresAverageTheValues() {
        var output = Attention.ScaledDotProduct(Tensor.Zeros(1, 2), Tensor.Zeros(2, 2), Check.Of([1, 3, 5, 7], 2, 2));
        Check.Close([1, 2], [3, 5], output);
    }

    [Fact]
    public void CausalMask() {
        float blocked = float.NegativeInfinity;
        Check.Close([3, 3], [0, blocked, blocked, 0, 0, blocked, 0, 0, 0], Attention.CausalMask(3));
        Check.Close([3, 3], [0, blocked, blocked, 0, 0, blocked, blocked, 0, 0], Attention.CausalMask(3, window: 2));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void MultiHeadKeepsShape(int groups) {
        var input = Tensor.Randn(2, 3, 8);
        var output = Attention.MultiHead(input, Tensor.Eye(8), Tensor.Zeros(8, groups * 2), Tensor.Zeros(8, groups * 2), Tensor.Eye(8),
                                    queryHeads: 4, keyValueHeads: groups);
        Assert.Equal(new[] { 2, 3, 8 }, output.Shape);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    public void OnlineSoftmaxMatchesPlainAttention(int blockSize) {
        var queries = Check.Of([1, 0, 0, 1], 2, 2);
        var keys = Check.Of([1, 0, 0, 1, 1, 1, 2, 0, 0, 2], 5, 2);
        var values = Check.Of([1, 2, 3, 4, 5], 5, 1);
        Check.Close(Attention.ScaledDotProduct(queries, keys, values).ToArray(), Attention.OnlineSoftmax(queries, keys, values, blockSize));
    }
}

public class PositionTests {
    [Fact]
    public void Sinusoidal() {
        var encoding = Positions.Sinusoidal(2, 4);
        Check.Close(0, encoding[0, 0]); Check.Close(1, encoding[0, 1]);
        Check.Close(Math.Sin(1), encoding[1, 0]); Check.Close(Math.Cos(1), encoding[1, 1]);
        Check.Close(Math.Sin(0.01), encoding[1, 2]);
    }

    [Fact]
    public void AddLearned()
        => Check.Close([1, 1, 2], [11, 22], Positions.AddLearned(Check.Of([1, 2], 1, 1, 2), Check.Of([10, 20, 30, 40], 2, 2)));

    [Fact]
    public void RopeRotatesByPosition() {
        var output = Positions.Rope(Check.Of([1, 0, 1, 0], 1, 1, 2, 2));
        Check.Close([1, 0, 0.540302f, 0.841471f], output);
    }

    [Fact]
    public void RopeOffsetShiftsPositions()
        => Check.Close([0.540302f, 0.841471f], Positions.Rope(Check.Of([1, 0], 1, 1, 1, 2), offset: 1));

    [Fact]
    public void AlibiPenalizesByDistance() {
        var bias = Positions.AlibiBias(2, 2);
        Assert.Equal(new[] { 2, 2, 2 }, bias.Shape);
        Check.Close([0, 0.0625f, -0.0625f, 0, 0, 0.00390625f, -0.00390625f, 0], bias);
    }
}

public class SequenceModelTests {
    [Fact]
    public void SelectiveScanAccumulatesWithZeroDecay() {
        var output = SequenceModels.SelectiveScan(new float[,] { { 1 }, { 1 } }, new float[,] { { 1 }, { 1 } },
            new float[,] { { 0 } }, new float[,] { { 1 }, { 1 } }, new float[,] { { 1 }, { 1 } }, [0]);
        Check.Close(1, output[0, 0]); Check.Close(2, output[1, 0]);
    }

    [Fact] public void WkvIsAWeightedAverage() => Check.Close([2, 3], SequenceModels.Wkv([0, 0], [2, 4], decay: 0, currentBonus: 0));

    [Fact]
    public void RetentionDecaysPastTokens() {
        var one = Tensor.Ones(2, 1);
        Check.Close([2, 1], [1, 1.5f], SequenceModels.Retention(one, one, one, 0.5f));
    }

    [Fact]
    public void MlstmStep() {
        var (memory, normalizer, hidden) = SequenceModels.MlstmStep(Tensor.Zeros(1, 1), Tensor.Zeros(1, 1),
            Check.Of([1], 1, 1), Check.Of([2], 1, 1), Check.Of([3], 1, 1), inputGate: 1, forgetGate: 0.5f, Tensor.Ones(1, 1));
        Check.Close([6], memory); Check.Close([2], normalizer); Check.Close([3], hidden);
    }
}

public class ExpertAndBlockTests {
    static readonly Func<Tensor, Tensor> Same = input => input, Twice = input => input * 2;

    [Fact]
    public void MoeWithOneExpertPerTokenAndEvenRouter() {
        var (output, auxiliaryLoss) = Experts.MoE(Tensor.Ones(2, 2), Tensor.Zeros(2, 2), [Same, Same], topCount: 1);
        Check.Close([2, 2], [1, 1, 1, 1], output);
        Check.Close(0.01, auxiliaryLoss.Item());
    }

    [Fact] public void Residual() => Check.Close([3], Blocks.Residual(Tensor.Ones(1), Twice));

    [Fact]
    public void FeedForwards() {
        var input = Check.Of([1], 1, 1); var weights = Tensor.Ones(1, 1);
        Check.Close([0.841345f], Blocks.Mlp(input, weights, weights));
        Check.Close([0.731059f], Blocks.SwiGlu(input, weights, weights, weights));
        Check.Close([0.841345f], Blocks.GeGlu(input, weights, weights, weights));
    }

    [Fact] public void EncoderLayer() => Check.Close([6], Blocks.EncoderLayer(Tensor.Ones(1), Same, Twice, Same, Same));

    [Fact]
    public void DecoderLayer()
        => Check.Close([10], Blocks.DecoderLayer(Tensor.Ones(1), Tensor.Full(3, 1), Same, (hidden, context) => context, Same, Same, Same, Same));

    [Fact] public void ConvBlock() => Check.Close([0], Blocks.ConvBlock(Tensor.Ones(1), Twice, input => -input));

    [Fact]
    public void ResBlock() {
        Check.Close([2], Blocks.ResBlock(Tensor.Ones(1), Same, Same, Same, Same));
        Check.Close([3], Blocks.ResBlock(Tensor.Ones(1), Same, Same, Same, Same, Twice));
    }

    [Fact]
    public void SeBlockScalesChannels()
        => Check.Close([1, 1, 1, 1], [1], Blocks.SeBlock(Check.Of([2], 1, 1, 1, 1), Tensor.Zeros(1, 1), Tensor.Zeros(1, 1)));

    [Fact]
    public void InceptionAndUnetConcatenateChannels() {
        var input = Tensor.Ones(1, 1);
        Check.Close([1, 2], [1, 2], Blocks.Inception(input, Same, Twice));
        Check.Close([1, 2], [2, 1], Blocks.UnetUp(input, input, Twice, Same));
    }

    [Fact] public void Conformer() => Check.Close([9], Blocks.Conformer(Tensor.Ones(1), Same, Same, Same, Same, Same));

    [Fact]
    public void MambaBlockGatesTheStateSpaceOutput() {
        var output = Blocks.MambaBlock(Check.Of([1], 1, 1, 1), Check.Of([1, 0], 1, 2), Tensor.Ones(1, 1), Same, Same);
        Check.Close([0], output);
    }

    [Fact]
    public void DitBlockWithZeroConditioningIsIdentity() {
        var output = Blocks.DitBlock(Tensor.Ones(1, 2, 3), Tensor.Zeros(1, 4), context => Tensor.Zeros(1, 18), Same, Same, Same);
        Check.Close([1, 1, 1, 1, 1, 1], output);
    }
}

public class BridgeTests {
    static Tensor Image() => Tensor.Arange(16).Reshape(1, 1, 4, 4);

    [Fact]
    public void Patchify() {
        var patches = Bridges.Patchify(Image(), 2);
        Check.Close([1, 4, 4], [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15], patches);
    }

    [Fact]
    public void UnpatchifyInvertsPatchify()
        => Check.Close(Image().ToArray(), Bridges.Unpatchify(Bridges.Patchify(Image(), 2), 1, 4, 4, 2));

    [Fact]
    public void SequenceAndImage() {
        var images = Tensor.Arange(8).Reshape(1, 2, 2, 2);
        var sequence = Bridges.ToSequence(images);
        Check.Close([1, 4, 2], [0, 4, 1, 5, 2, 6, 3, 7], sequence);
        Check.Close(images.ToArray(), Bridges.ToImage(sequence, 2, 2));
    }

    [Fact]
    public void MaskedMeanSkipsPadding()
        => Check.Close([1, 1], [2], Bridges.MaskedMeanOverTime(Check.Of([2, 100], 1, 2, 1), Check.Of([1, 0], 1, 2)));

    [Fact]
    public void Fuse()
        => Check.Close([1, 1], [21], Bridges.Fuse(Check.Of([1], 1, 1), Check.Of([2], 1, 1), Check.Of([1, 10], 2, 1)));
}
