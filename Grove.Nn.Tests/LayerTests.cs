namespace Grove.Nn.Tests;

/// <summary>Tests for stateless layer math.</summary>
public class LayerTests {
    /// <summary>Weighted sum plus bias.</summary>
    [Fact]
    public void Dense()
        => Check.Close([1, 1], [12], Layers.Dense(Check.Of([1, 2], 1, 2), Check.Of([3, 4], 1, 2), Check.Of([1], 1)));

    /// <summary>Rows are looked up by id.</summary>
    [Fact]
    public void Embedding()
        => Check.Close([1, 2, 2], [3, 4, 1, 2], Layers.Embedding(Check.Of([1, 0], 1, 2), Check.Of([1, 2, 3, 4], 2, 2)));

    /// <summary>Averages over all positions.</summary>
    [Fact]
    public void GlobalAvgPool()
        => Check.Close([1, 1], [2.5f], Layers.GlobalAvgPool(Check.Of([1, 2, 3, 4], 1, 1, 2, 2)));

    /// <summary>A lone node only transforms itself.</summary>
    [Fact]
    public void GcnOfOneIsolatedNodeIsReluOfLinear()
        => Check.Close([1, 1], [6], Graph.GcnLayer(Tensor.Zeros(1, 1), Check.Of([2], 1, 1), Check.Of([3], 1, 1)));

    /// <summary>With 8 groups, distances up to 2 have a group of their own. Longer ones share one, and those from the farthest on are in the last, which only the lower side has.</summary>
    [Fact]
    public void DistancesHaveGroupsAroundTheMiddle() {
        Tensor groups = Positions.CenteredDistanceGroups(9, groups: 8, farthest: 6);
        Assert.Equal([9, 9], groups.Shape);
        Assert.Equal([4, 3, 2, 1, 1, 1, 0, 0, 0], groups.Slice(0, 0, 1).ToArray()[..9].Select(group => (int) group));
        Assert.Equal([4, 5, 6, 7, 7, 7, 7, 7, 7], groups.Slice(1, 0, 1).ToArray()[..9].Select(group => (int) group));
    }

    /// <summary>Contents are compared with distances in both directions.</summary>
    [Fact]
    public void DistanceScoresMatchTheFormula() {
        Tensor.Seed(3);
        Tensor queries = Tensor.Randn(2, 2, 4, 3), keys = Tensor.Randn(2, 2, 4, 3), distanceQueries = Tensor.Randn(1, 2, 8, 3), distanceKeys = Tensor.Randn(1, 2, 8, 3), groups = Positions.CenteredDistanceGroups(4, 8, 6);
        float[] expected = new float[2 * 2 * 4 * 4];
        for (int i = 0; i < expected.Length; i++) {
            (int batch, int head, int query, int key) = (i / 32, i / 16 % 2, i / 4 % 4, i % 4);
            int group = (int) groups.ToArray()[query * 4 + key];
            for (int f = 0; f < 3; f++) {
                expected[i] += At(queries, batch, head, query, f) * At(distanceKeys, 0, head, group, f) + At(distanceQueries, 0, head, group, f) * At(keys, batch, head, key, f);
            }
        }
        Check.Close(expected, Attention.DistanceScores(queries, keys, distanceQueries, distanceKeys, groups));

        static float At(Tensor values, int batch, int head, int time, int feature) => values.ToArray()[((batch * values.Size(1) + head) * values.Size(2) + time) * values.Size(3) + feature];
    }
}

/// <summary>Tests for activation functions.</summary>
public class ActivationTests {
    /// <summary>Sample input shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor MakeInput() => Check.Of([-1, 0, 2], 3);

    /// <summary>ReLU values.</summary>
    [Fact] public void Relu() => Check.Close([0, 0, 2], Activations.Relu(MakeInput()));

    /// <summary>Leaky ReLU values.</summary>
    [Fact] public void LeakyRelu() => Check.Close([-0.1f, 0, 2], Activations.LeakyRelu(MakeInput(), 0.1f));

    /// <summary>GELU values.</summary>
    [Fact] public void Gelu() => Check.Close([-0.158655f, 0, 1.954500f], Activations.Gelu(MakeInput()));

    /// <summary>The tanh form of GELU.</summary>
    [Fact] public void GeluTanh() => Check.Close([-0.158808f, 0, 1.954598f], Activations.GeluTanh(MakeInput()), 1e-3);

    /// <summary>SiLU values.</summary>
    [Fact] public void Silu() => Check.Close([-0.268941f, 0, 1.761594f], Activations.Silu(MakeInput()));

    /// <summary>Sigmoid values.</summary>
    [Fact] public void Sigmoid() => Check.Close([0.268941f, 0.5f, 0.880797f], Activations.Sigmoid(MakeInput()));

    /// <summary>Tanh values.</summary>
    [Fact] public void Tanh() => Check.Close([-0.761594f, 0, 0.964028f], Activations.Tanh(MakeInput()));

    /// <summary>Large logits stay finite.</summary>
    [Fact] public void SoftmaxDoesNotOverflow() => Check.Close([0.5f, 0.5f], Activations.Softmax(Check.Of([1000, 1000], 2)));

    /// <summary>Log-probabilities.</summary>
    [Fact] public void LogSoftmax() => Check.Close([-0.693147f, -0.693147f], Activations.LogSoftmax(Check.Of([5, 5], 2)));

    /// <summary>The fast way over the last dimension gives the same values and gradients as the single steps, also with masked scores.</summary>
    /// <param name="size">Number of scores in a row.</param>
    [Theory]
    [InlineData(1)] [InlineData(5)] [InlineData(8)] [InlineData(19)] [InlineData(700)]
    public void SoftmaxMatchesItsSteps(int size) {
        Tensor.Seed(size);
        Tensor scores = 3 * Tensor.Randn(40, size), wanted = Tensor.Randn(40, size);
        if (size > 2) {
            scores = scores.MaskedFill(Tensor.Arange(size).Eq(1f), float.NegativeInfinity);
        }
        Tensor fast = scores.TrackGradient(), turned = scores.T.TrackGradient();
        Tensor output = Activations.Softmax(fast), other = Activations.Softmax(turned, 0);
        output.Backward(wanted);
        other.Backward(wanted.T);
        Check.Close(other.T.ToArray(), output, 1e-5);
        Check.Close(turned.Grad!.T.ToArray(), fast.Grad!, 1e-5);

        scores = 3 * Tensor.Randn(40, size);
        fast = scores.TrackGradient();
        turned = scores.T.TrackGradient();
        output = Activations.LogSoftmax(fast);
        other = Activations.LogSoftmax(turned, 0);
        output.Backward(wanted);
        other.Backward(wanted.T);
        Check.Close(other.T.ToArray(), output, 1e-4);
        Check.Close(turned.Grad!.T.ToArray(), fast.Grad!, 1e-4);
    }

    /// <summary>SiLU is one step. It must agree with its formula, forwards and backwards.</summary>
    [Theory]
    [InlineData(1)] [InlineData(7)] [InlineData(8)] [InlineData(100_003)]
    public void SiluMatchesItsSteps(int size) {
        Tensor.Seed(size);
        Tensor fast = (5 * Tensor.Randn(size)).TrackGradient(), slow = fast.Detach().TrackGradient(), wanted = Tensor.Randn(size);
        Tensor output = Activations.Silu(fast), expected = slow * slow.Sigmoid();
        output.Backward(wanted);
        expected.Backward(wanted);
        Check.Close(expected.ToArray(), output, 1e-5);
        Check.Close(slow.Grad!.ToArray(), fast.Grad!, 1e-5);
        Check.Gradient(Activations.Silu, Check.Of([-3, -1, 0, 0.5f, 2, 6], 6));
    }

    /// <summary>Gradient of softmax.</summary>
    [Fact]
    public void SoftmaxBackward()
        => Check.Close([0.25f, -0.25f], Activations.SoftmaxBackward(Check.Of([0.5f, 0.5f], 2), Check.Of([1, 0], 2)));
}

/// <summary>Tests for normalization functions.</summary>
public class NormTests {
    /// <summary>The norms are one step each. They must agree with the formula written out, forwards and backwards.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(37)]
    [InlineData(5000)]
    public void NormsInOneStepEqualTheirFormula(int size) {
        Tensor.Seed(23);
        Tensor values = 3 * Tensor.Randn(4, 6, size) + 2, scale = Tensor.Randn(size), shift = Tensor.Randn(size), perChannel = Tensor.Randn(1, 6, 1), channelShift = Tensor.Randn(1, 6, 1);
        Same(input => Norms.LayerNorm(input, scale, shift, 1e-5f), input => Centered(input) * scale + shift);
        Same(input => Norms.RmsNorm(input, scale, 1e-5f), input => input / (input.Square().Mean(-1, keepDim: true) + 1e-5f).Sqrt() * scale);
        foreach (int groups in new[] { 1, 2, 6 }) {
            Same(input => Norms.GroupNorm(input, groups, perChannel, channelShift, 1e-5f), input => Centered(input.Reshape(4, groups, -1)).Reshape(4, 6, size) * perChannel + channelShift);
        }

        static Tensor Centered(Tensor input) {
            Tensor distance = input - input.Mean(-1, keepDim: true);
            return distance / (distance.Square().Mean(-1, keepDim: true) + 1e-5f).Sqrt();
        }

        void Same(Func<Tensor, Tensor> norm, Func<Tensor, Tensor> formula) {
            (float[] output, float[] gradient) = Compute(norm);
            (float[] expected, float[] expectedGradient) = Compute(formula);
            float largest = expectedGradient.Max(Math.Abs);
            for (int i = 0; i < output.Length; i++) {
                Assert.Equal(expected[i], output[i], 1e-4f);
                Assert.Equal(expectedGradient[i] / largest, gradient[i] / largest, 1e-4f);
            }
        }

        (float[] Output, float[] Gradient) Compute(Func<Tensor, Tensor> norm) {
            Tensor input = Tensor.FromArray(values.ToArray(), 4, 6, size).TrackGradient(), output = norm(input);
            output.Backward(Tensor.Arange(4 * 6 * size).Reshape(4, 6, size).Sin());
            return (output.ToArray(), input.Grad!.ToArray());
        }
    }

    /// <summary>Sample input shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor MakeInput() => Check.Of([1, 3], 1, 2, 1, 1);

    /// <summary>Layer normalization.</summary>
    [Fact]
    public void LayerNorm()
        => Check.Close([-1, 1], Norms.LayerNorm(Check.Of([1, 3], 1, 2), Tensor.Ones(2), Tensor.Zeros(2)));

    /// <summary>Root mean square normalization.</summary>
    [Fact]
    public void RmsNorm()
        => Check.Close([0.848528f, 1.131371f], Norms.RmsNorm(Check.Of([3, 4], 1, 2), Tensor.Ones(2)));

    /// <summary>Group normalization.</summary>
    [Fact]
    public void GroupNorm()
        => Check.Close([-1, 1], Norms.GroupNorm(MakeInput(), 1, Tensor.Ones(1, 2, 1, 1), Tensor.Zeros(1, 2, 1, 1)));

    /// <summary>One value minus its own mean is 0.</summary>
    [Fact]
    public void InstanceNormOfOnePixelIsZero()
        => Check.Close([0, 0], Norms.InstanceNorm(MakeInput(), Tensor.Ones(1, 2, 1, 1), Tensor.Zeros(1, 2, 1, 1)));

    /// <summary>Training moves the running statistics.</summary>
    [Fact]
    public void BatchNormTrainingUpdatesRunningStats() {
        Tensor input = Check.Of([1, 3], 2, 1, 1, 1);
        Tensor mean = Tensor.Zeros(1, 1, 1, 1); Tensor variance = Tensor.Ones(1, 1, 1, 1);
        Tensor output = Norms.BatchNorm2d(input, Tensor.Ones(1, 1, 1, 1), Tensor.Zeros(1, 1, 1, 1), ref mean, ref variance, training: true);
        Check.Close([-1, 1], output);
        Check.Close([0.2f], mean);
        Check.Close([1.1f], variance);
    }

    /// <summary>Evaluation uses the stored statistics.</summary>
    [Fact]
    public void BatchNormEvalUsesRunningStats() {
        Tensor mean = Check.Of([1], 1, 1, 1, 1); Tensor variance = Check.Of([4], 1, 1, 1, 1);
        Tensor output = Norms.BatchNorm2d(Check.Of([5], 1, 1, 1, 1), Tensor.Ones(1, 1, 1, 1), Tensor.Zeros(1, 1, 1, 1),
                                  ref mean, ref variance, training: false);
        Check.Close([2], output);
    }
}

/// <summary>Tests for dropout.</summary>
public class RegularizationTests {
    /// <summary>Evaluation leaves the input unchanged.</summary>
    [Fact]
    public void DropoutIsIdentityInEval() {
        Tensor input = Tensor.Ones(4);
        Assert.Same(input, Regularization.Dropout(input, 0.5f, training: false));
    }

    /// <summary>Kept values are scaled up.</summary>
    [Fact]
    public void DropoutScalesKeptValues() {
        float[] output = Regularization.Dropout(Tensor.Ones(10_000), 0.5f, training: true).ToArray();
        Assert.All(output, value => Assert.True(value is 0 or 2));
        Check.Close(1, output.Average(), 0.06);
    }

    /// <summary>A sample is kept or dropped as a whole.</summary>
    [Fact]
    public void DropPathDropsWholeSamples() {
        float[] output = Regularization.DropPath(Tensor.Ones(64, 3), 0.5f, training: true).ToArray();
        for (int sample = 0; sample < 64; sample++) {
            Assert.True(output[3 * sample] == output[3 * sample + 1] && output[3 * sample] == output[3 * sample + 2]);
        }
    }
}

/// <summary>Tests for recurrent cells.</summary>
public class RecurrentTests {
    /// <summary>A matrix of zeros.</summary>
    /// <returns>The tensor.</returns>
    /// <param name="rows">Number of rows.</param>
    /// <param name="columns">Number of columns.</param>
    static Tensor Zeros(int rows, int columns) => Tensor.Zeros(rows, columns);

    /// <summary>One plain recurrent step.</summary>
    [Fact]
    public void RnnCell() {
        Tensor hidden = Recurrent.RnnCell(Check.Of([1], 1, 1), Zeros(1, 1), Check.Of([1], 1, 1), Tensor.Zeros(1), Zeros(1, 1), Tensor.Zeros(1));
        Check.Close([0.761594f], hidden);
    }

    /// <summary>Gates at one half keep half the cell.</summary>
    [Fact]
    public void LstmCellWithZeroWeightsHalvesTheCell() {
        (Tensor? hidden, Tensor? columns) = Recurrent.LstmCell(Zeros(1, 1), Zeros(1, 1), Check.Of([2], 1, 1), Zeros(4, 1), Zeros(4, 1), Tensor.Zeros(4));
        Check.Close([1], columns);
        Check.Close([0.380797f], hidden);
    }

    /// <summary>Gates at one half keep half the state.</summary>
    [Fact]
    public void GruCellWithZeroWeightsHalvesTheState() {
        Tensor hidden = Recurrent.GruCell(Zeros(1, 1), Check.Of([2], 1, 1), Zeros(3, 1), Tensor.Zeros(3), Zeros(3, 1), Tensor.Zeros(3));
        Check.Close([1], hidden);
    }
}

/// <summary>Tests for attention.</summary>
public class AttentionTests {
    /// <summary>Equal scores give the average value.</summary>
    [Fact]
    public void EqualScoresAverageTheValues() {
        Tensor output = Attention.ScaledDotProduct(Tensor.Zeros(1, 2), Tensor.Zeros(2, 2), Check.Of([1, 3, 5, 7], 2, 2));
        Check.Close([1, 2], [3, 5], output);
    }

    /// <summary>Watchers see the shares of the attention, until they stop.</summary>
    [Fact]
    public void WatchedWeights() {
        MultiHeadAttention layer = new(8, 4, causal: true, keyValueHeads: 2);
        Tensor input = Tensor.Randn(2, 3, 8), before = layer.Forward(input);
        List<Tensor> seen = [];
        using (layer.WatchWeights(seen.Add)) {
            Check.Close(before.ToArray(), layer.Forward(input));
        }
        layer.Forward(input);
        Tensor weights = Assert.Single(seen);
        Assert.Equal([2, 4, 3, 3], weights.Shape);
        Assert.All(weights.Sum(-1).ToArray(), sum => Check.Close(1, sum));
        Assert.Equal(0, weights.ToArray()[1]);                              // the first position cannot see the second
    }

    /// <summary>Later positions are blocked.</summary>
    [Fact]
    public void CausalMask() {
        float blocked = float.NegativeInfinity;
        Check.Close([3, 3], [0, blocked, blocked, 0, 0, blocked, 0, 0, 0], Attention.CausalMask(3));
        Check.Close([3, 3], [0, blocked, blocked, 0, 0, blocked, blocked, 0, 0], Attention.CausalMask(3, window: 2));
    }

    /// <summary>The output has the shape of the input.</summary>
    /// <param name="groups">Number of key and value heads.</param>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void MultiHeadKeepsShape(int groups) {
        Tensor input = Tensor.Randn(2, 3, 8);
        Tensor output = Attention.MultiHead(input, Tensor.Eye(8), Tensor.Zeros(8, groups * 2), Tensor.Zeros(8, groups * 2), Tensor.Eye(8),
                                    queryHeads: 4, keyValueHeads: groups);
        Assert.Equal([2, 3, 8], output.Shape);
    }

    /// <summary>Reading keys in blocks gives the same result.</summary>
    /// <param name="blockSize">Number of keys read at a time.</param>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    public void OnlineSoftmaxMatchesPlainAttention(int blockSize) {
        Tensor queries = Check.Of([1, 0, 0, 1], 2, 2);
        Tensor keys = Check.Of([1, 0, 0, 1, 1, 1, 2, 0, 0, 2], 5, 2);
        Tensor values = Check.Of([1, 2, 3, 4, 5], 5, 1);
        Check.Close(Attention.ScaledDotProduct(queries, keys, values).ToArray(), Attention.OnlineSoftmax(queries, keys, values, blockSize));
    }
}

/// <summary>Tests for position information.</summary>
public class PositionTests {
    /// <summary>Sine and cosine position table.</summary>
    [Fact]
    public void Sinusoidal() {
        float[,] encoding = Positions.Sinusoidal(2, 4);
        Check.Close(0, encoding[0, 0]); Check.Close(1, encoding[0, 1]);
        Check.Close(Math.Sin(1), encoding[1, 0]); Check.Close(Math.Cos(1), encoding[1, 1]);
        Check.Close(Math.Sin(0.01), encoding[1, 2]);
    }

    /// <summary>Learned positions are added.</summary>
    [Fact]
    public void AddLearned()
        => Check.Close([1, 1, 2], [11, 22], Positions.AddLearned(Check.Of([1, 2], 1, 1, 2), Check.Of([10, 20, 30, 40], 2, 2)));

    /// <summary>Turning is one step. It must agree with its formula, also with stretched positions and if only a part is turned.</summary>
    [Fact]
    public void RopeMatchesItsSteps() {
        Tensor.Seed(4);
        LongRopeScaling scaling = new([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6], [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]) { OriginalLength = 30, SizeFactor = 1.3f };
        foreach ((int half, RotaryScaling? recipe, int? turned) in new (int, RotaryScaling?, int?)[] { (1, null, null), (11, null, null), (11, scaling, null), (16, null, 22) }) {
            int size = 2 * half, pairs = (turned ?? size) / 2;
            Tensor fast = Tensor.Randn(3, 4, 21, size).TrackGradient(), slow = fast.Detach().TrackGradient(), wanted = Tensor.Randn(3, 4, 21, size);
            Tensor output = Positions.Rope(fast, 1000, 5, recipe, turned);
            float[] factors = recipe?.Factors(new RotaryHead(2 * pairs, 1000), 26) ?? [.. Enumerable.Repeat(1f, pairs)];
            Tensor speeds = Tensor.FromArray([.. factors.Select((factor, pair) => factor * MathF.Pow(1000, -(float) pair / pairs))], pairs);
            Tensor angles = (Tensor.Arange(21) + 5f).Unsqueeze(1) * speeds, first = slow.Slice(-1, 0, pairs), second = slow.Slice(-1, pairs, 2 * pairs);
            Tensor expected = Tensor.Cat(-1, first * angles.Cos() - second * angles.Sin(), second * angles.Cos() + first * angles.Sin()) * (recipe?.Growth(26) ?? 1);
            expected = turned is null ? expected : Tensor.Cat(-1, expected, slow.Slice(-1, 2 * pairs, size));
            output.Backward(wanted);
            expected.Backward(wanted);
            Check.Close(expected.ToArray(), output, 1e-4);
            Check.Close(slow.Grad!.ToArray(), fast.Grad!, 1e-4);
        }
    }

    /// <summary>The rotation grows with position.</summary>
    [Fact]
    public void RopeRotatesByPosition() {
        Tensor output = Positions.Rope(Check.Of([1, 0, 1, 0], 1, 1, 2, 2));
        Check.Close([1, 0, 0.540302f, 0.841471f], output);
    }

    /// <summary>An offset starts later in the sequence.</summary>
    [Fact]
    public void RopeOffsetShiftsPositions()
        => Check.Close([0.540302f, 0.841471f], Positions.Rope(Check.Of([1, 0], 1, 1, 1, 2), offset: 1));

    /// <summary>Farther positions get a larger penalty.</summary>
    [Fact]
    public void AlibiPenalizesByDistance() {
        Tensor bias = Positions.AlibiBias(2, 2);
        Assert.Equal([2, 2, 2], bias.Shape);
        Check.Close([0, 0.0625f, -0.0625f, 0, 0, 0.00390625f, -0.00390625f, 0], bias);
    }
}

/// <summary>Tests for state space and related models.</summary>
public class SequenceModelTests {
    /// <summary>Without decay the state adds up.</summary>
    [Fact]
    public void SelectiveScanAccumulatesWithZeroDecay() {
        float[,] output = SequenceModels.SelectiveScan(new float[,] { { 1 }, { 1 } }, new float[,] { { 1 }, { 1 } },
            new float[,] { { 0 } }, new float[,] { { 1 }, { 1 } }, new float[,] { { 1 }, { 1 } }, [0]);
        Check.Close(1, output[0, 0]); Check.Close(2, output[1, 0]);
    }

    /// <summary>The result is a weighted average of past values.</summary>
    [Fact] public void WkvIsAWeightedAverage() => Check.Close([2, 3], SequenceModels.Wkv([0, 0], [2, 4], decay: 0, currentBonus: 0));

    /// <summary>Older tokens count less.</summary>
    [Fact]
    public void RetentionDecaysPastTokens() {
        Tensor one = Tensor.Ones(2, 1);
        Check.Close([2, 1], [1, 1.5f], SequenceModels.Retention(one, one, one, 0.5f));
    }

    /// <summary>One matrix memory step.</summary>
    [Fact]
    public void MlstmStep() {
        (Tensor? memory, Tensor? normalizer, Tensor? hidden) = SequenceModels.MlstmStep(Tensor.Zeros(1, 1), Tensor.Zeros(1, 1),
            Check.Of([1], 1, 1), Check.Of([2], 1, 1), Check.Of([3], 1, 1), inputGate: 1, forgetGate: 0.5f, Tensor.Ones(1, 1));
        Check.Close([6], memory); Check.Close([2], normalizer); Check.Close([3], hidden);
    }
}

/// <summary>Tests for attention over long sequences.</summary>
public class LongAttentionTests {
    /// <summary>Without gradients, long sequences are calculated head by head to save memory. The result is the same, with and without a window, a mask for each head, and places that see each other.</summary>
    [Fact]
    public void HeadByHeadGivesTheSame() {
        const int Time = 1030, Heads = 2;
        Tensor.Seed(8);
        MultiHeadAttention layer = new(8, Heads, causal: true, keyValueHeads: 1, rotary: true, window: 20);
        Tensor input = Tensor.Randn(1, Time, 8), mask = Tensor.Randn(1, Heads, Time, Time), together = Tensor.Zeros(Time, Time).Eq(Tensor.Arange(Time).Lt(40));
        foreach ((Tensor? ownMask, Tensor? pairs) in new (Tensor?, Tensor?)[] { (null, null), (mask, together) }) {
            Tensor whole = layer.Forward(input, null, ownMask, together: pairs);
            using IDisposable pause = Autograd.NoGrad();
            Check.Close(whole.ToArray(), layer.Forward(input, null, ownMask, together: pairs), 1e-5);
        }
    }
}

/// <summary>Tests for mixture of experts and blocks.</summary>
public class ExpertAndBlockTests {
    static readonly Func<Tensor, Tensor> Same = input => input, Twice = input => input * 2;

    /// <summary>An even router gives the expected balance loss.</summary>
    [Fact]
    public void MoeWithOneExpertPerTokenAndEvenRouter() {
        (Tensor? output, Tensor? auxiliaryLoss) = Experts.MoE(Tensor.Ones(2, 2), Tensor.Zeros(2, 2), [Same, Same], topCount: 1);
        Check.Close([2, 2], [1, 1, 1, 1], output);
        Check.Close(0.01, auxiliaryLoss.Item());
    }

    /// <summary>Running only the chosen experts gives the same as running all of them, also for the gradients.</summary>
    [Theory]
    [InlineData(1, true), InlineData(2, true), InlineData(2, false), InlineData(5, false)]
    public void ChosenExpertsAreEnough(int topCount, bool sharesAddToOne) {
        const int Count = 5, Tokens = 12, Size = 4;
        Tensor.Seed(5);
        Tensor input = Tensor.Randn(Tokens, Size), router = Tensor.Randn(Size, Count), target = Tensor.Randn(Tokens, Size);
        Tensor[] weights = [.. Enumerable.Range(0, Count).Select(_ => Tensor.Randn(Size, Size))];
        int[] rows = new int[Count];
        (Tensor[] all, _) = Run(Experts.MoE);
        Assert.All(rows, count => Assert.Equal(Tokens, count));
        (Tensor[] few, float[] chosen) = Run(Experts.SparseMoE);
        Assert.Equal(Tokens * topCount, rows.Sum());
        Assert.Equal(chosen, rows.Select(count => (float) count));
        foreach ((Tensor expected, Tensor found) in all.Zip(few)) {
            Check.Close(expected.ToArray(), found, 1e-5);
        }

        (Tensor[], float[]) Run(Func<Tensor, Tensor, Func<Tensor, Tensor>[], int, float, bool, (Tensor, Tensor)> mix) {
            Array.Clear(rows);
            Parameter[] leaves = [.. new[] { input, router }.Concat(weights).Select(value => new Parameter { Value = value })];
            Func<Tensor, Tensor>[] experts = [.. Enumerable.Range(0, Count).Select(i => (Func<Tensor, Tensor>) (part => {
                rows[i] += part.Size(0);
                return part.MatMul(leaves[i + 2].Value).Tanh();
            }))];
            (Tensor output, Tensor loss) = mix(leaves[0].Value, leaves[1].Value, experts, topCount, 0.1f, sharesAddToOne);
            ((output * target).Sum() + loss).Backward();
            (_, Tensor picked) = input.MatMul(router).TopK(topCount, -1);
            float[] counts = [.. Enumerable.Range(0, Count).Select(i => (float) picked.ToArray().Count(expert => (int) expert == i))];
            return ([output, loss, .. leaves.Select(leaf => leaf.Grad ?? Tensor.Zeros(leaf.Value.Shape))], counts);
        }
    }

    /// <summary>Experts that no token chose have weights from the first run on, and training goes on without a gradient for them.</summary>
    [Fact]
    public void IdleExpertsAreReadyAndLeftAlone() {
        Tensor.Seed(6);
        MixtureOfExperts layer = new(8, 1, () => new Dense(4));
        Tensor output = layer.Forward(Tensor.Randn(1, 1, 4));
        Assert.Equal(1 + 8 * 2, layer.Parameters().Count());
        output.Sum().Backward();
        Assert.Equal(7 * 2, layer.Parameters().Count(parameter => parameter.Grad is null));
        Assert.Throws<ArgumentOutOfRangeException>(() => new MixtureOfExperts(4, 5, () => new Dense(4)));
    }

    /// <summary>The input is added to the layer output.</summary>
    [Fact] public void Residual() => Check.Close([3], Blocks.Residual(Tensor.Ones(1), Twice));

    /// <summary>The feed-forward variants.</summary>
    [Fact]
    public void FeedForwards() {
        Tensor input = Check.Of([1], 1, 1); Tensor weights = Tensor.Ones(1, 1);
        Check.Close([0.841345f], Blocks.Mlp(input, weights, weights));
        Check.Close([0.731059f], Blocks.SwiGlu(input, weights, weights, weights));
        Check.Close([0.841345f], Blocks.GeGlu(input, weights, weights, weights));
    }

    /// <summary>Attention then feed-forward, each with a residual.</summary>
    [Fact] public void EncoderLayer() => Check.Close([6], Blocks.EncoderLayer(Tensor.Ones(1), Same, Twice, Same, Same));

    /// <summary>Self-attention, cross-attention and feed-forward.</summary>
    [Fact]
    public void DecoderLayer()
        => Check.Close([10], Blocks.DecoderLayer(Tensor.Ones(1), Tensor.Full(3, 1), Same, (hidden, context) => context, Same, Same, Same, Same));

    /// <summary>Convolution, norm and activation.</summary>
    [Fact] public void ConvBlock() => Check.Close([0], Blocks.ConvBlock(Tensor.Ones(1), Twice, input => -input));

    /// <summary>Two convolutions with a shortcut.</summary>
    [Fact]
    public void ResBlock() {
        Check.Close([2], Blocks.ResBlock(Tensor.Ones(1), Same, Same, Same, Same));
        Check.Close([3], Blocks.ResBlock(Tensor.Ones(1), Same, Same, Same, Same, Twice));
    }

    /// <summary>Each channel is rescaled.</summary>
    [Fact]
    public void SeBlockScalesChannels()
        => Check.Close([1, 1, 1, 1], [1], Blocks.SeBlock(Check.Of([2], 1, 1, 1, 1), Tensor.Zeros(1, 1), Tensor.Zeros(1, 1)));

    /// <summary>Branches are joined along the channels.</summary>
    [Fact]
    public void InceptionAndUnetConcatenateChannels() {
        Tensor input = Tensor.Ones(1, 1);
        Check.Close([1, 2], [1, 2], Blocks.Inception(input, Same, Twice));
        Check.Close([1, 2], [2, 1], Blocks.UnetUp(input, input, Twice, Same));
    }

    /// <summary>Order of the conformer parts.</summary>
    [Fact] public void Conformer() => Check.Close([9], Blocks.Conformer(Tensor.Ones(1), Same, Same, Same, Same, Same));

    /// <summary>The gate multiplies the state space output.</summary>
    [Fact]
    public void MambaBlockGatesTheStateSpaceOutput() {
        Tensor output = Blocks.MambaBlock(Check.Of([1], 1, 1, 1), Check.Of([1, 0], 1, 2), Tensor.Ones(1, 1), Same, Same);
        Check.Close([0], output);
    }

    /// <summary>Zero gates pass the input through.</summary>
    [Fact]
    public void DitBlockWithZeroConditioningIsIdentity() {
        Tensor output = Blocks.DitBlock(Tensor.Ones(1, 2, 3), Tensor.Zeros(1, 4), context => Tensor.Zeros(1, 18), Same, Same, Same);
        Check.Close([1, 1, 1, 1, 1, 1], output);
    }
}

/// <summary>Tests for reshaping between data layouts.</summary>
public class BridgeTests {
    /// <summary>Sample image shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor Image() => Tensor.Arange(16).Reshape(1, 1, 4, 4);

    /// <summary>An image is cut into patches.</summary>
    [Fact]
    public void Patchify() {
        Tensor patches = Bridges.Patchify(Image(), 2);
        Check.Close([1, 4, 4], [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15], patches);
    }

    /// <summary>Patches rebuild the image.</summary>
    [Fact]
    public void UnpatchifyInvertsPatchify()
        => Check.Close(Image().ToArray(), Bridges.Unpatchify(Bridges.Patchify(Image(), 2), 1, 4, 4, 2));

    /// <summary>Converting to a sequence and back.</summary>
    [Fact]
    public void SequenceAndImage() {
        Tensor images = Tensor.Arange(8).Reshape(1, 2, 2, 2);
        Tensor sequence = Bridges.ToSequence(images);
        Check.Close([1, 4, 2], [0, 4, 1, 5, 2, 6, 3, 7], sequence);
        Check.Close(images.ToArray(), Bridges.ToImage(sequence, 2, 2));
    }

    /// <summary>Padding does not enter the average.</summary>
    [Fact]
    public void MaskedMeanSkipsPadding()
        => Check.Close([1, 1], [2], Bridges.MaskedMeanOverTime(Check.Of([2, 100], 1, 2, 1), Check.Of([1, 0], 1, 2)));

    /// <summary>Two feature sets are combined.</summary>
    [Fact]
    public void Fuse()
        => Check.Close([1, 1], [21], Bridges.Fuse(Check.Of([1], 1, 1), Check.Of([2], 1, 1), Check.Of([1, 10], 2, 1)));
}
