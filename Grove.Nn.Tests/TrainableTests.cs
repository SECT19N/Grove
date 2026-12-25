namespace Grove.Nn.Tests;

/// <summary>Tests that gradients reach the input and every weight of each layer.</summary>
public class LayerGradientTests {
    static readonly Tensor Adjacency = Check.Of([0, 1, 0, 1, 0, 1, 0, 1, 0], 3, 3);

    /// <summary>Layers by name, with the input shape each one is tried on.</summary>
    static readonly Dictionary<string, (Func<Module> Create, int[] Shape)> Layers = new() {
        ["dense"] = (() => new Dense(3), [2, 4]), ["conv1"] = (() => new Conv1D(3, 3, 2, 1), [2, 2, 5]), ["conv2"] = (() => new Conv2D(2, 3, padding: 1, dilation: 2), [1, 2, 5, 5]),
        ["grouped"] = (() => new Conv2D(4, 2, groups: 2), [1, 4, 3, 3]), ["transposed"] = (() => new ConvTranspose2D(2, 2, 2), [1, 2, 2, 3]),
        ["separable"] = (() => new DepthwiseSeparableConv(3, 3, padding: 1), [1, 2, 4, 4]), ["squeeze"] = (() => new SqueezeExcite(2), [1, 4, 3, 3]),
        ["residual"] = (() => new ResidualBlock(3, 2), [2, 2, 4, 4]), ["avg pool"] = (() => new AvgPool2D(2), [1, 1, 4, 4]), ["max pool"] = (() => new MaxPool2D(2), [1, 1, 4, 4]),
        ["adaptive avg"] = (() => new AdaptiveAvgPool(2, 3), [1, 1, 5, 4]), ["adaptive max"] = (() => new AdaptiveMaxPool(2, 2), [1, 1, 5, 4]),
        ["shuffle"] = (() => new PixelShuffle(2), [1, 4, 2, 2]), ["upsample"] = (() => new Upsample(2), [1, 1, 2, 2]), ["smooth"] = (() => new Upsample(2, smooth: true), [1, 1, 3, 3]),
        ["bottleneck"] = (() => new BottleneckBlock(2, 2, 2), [2, 2, 4, 4]), ["channel norm"] = (() => new ChannelNorm(), [2, 3, 2, 2]),
        ["inverted"] = (() => new InvertedResidual(3, 4, 3, 1, 2), [2, 3, 4, 4]), ["convnext"] = (() => new ConvNextBlock(3, 2, startScale: 1), [2, 3, 3, 3]),
        ["class token"] = (() => new ClassToken(), [2, 3, 4]), ["take token"] = (() => new TakeToken(1), [2, 3, 4]),
        ["pad"] = (() => new Pad(1, PadMode.Reflect), [1, 1, 3, 3]),
        ["batch norm"] = (() => new BatchNorm(), [4, 2, 3]), ["group norm"] = (() => new GroupNorm(2), [2, 4, 3]), ["layer norm"] = (() => new LayerNorm(), [2, 5]), ["rms norm"] = (() => new RmsNorm(), [2, 5]),
        ["rnn"] = (() => new Rnn(3), [2, 3, 2]), ["lstm"] = (() => new Lstm(3, bidirectional: true), [2, 3, 2]), ["gru"] = (() => new Gru(3, 2), [2, 3, 2]),
        ["attention"] = (() => new MultiHeadAttention(4, 2, causal: true, keyValueHeads: 1, rotary: true), [2, 3, 4]),
        ["encoder"] = (() => new TransformerEncoderLayer(4, 2), [1, 3, 4]), ["llama"] = (() => new TransformerEncoderLayer(4, 2, causal: true, gated: true, rotary: true), [1, 3, 4]),
        ["decoder"] = (() => new TransformerDecoderLayer(4, 2), [1, 3, 4]), ["positions"] = (() => new PositionalEmbedding(6), [1, 3, 4]), ["waves"] = (() => new SinusoidalEncoding(), [1, 3, 4]),
        ["pooling"] = (() => new AttentionPooling(4, 2), [2, 3, 4]), ["biased attention"] = (() => new MultiHeadAttention(4, 2, useBias: true), [2, 3, 4]),
        ["patches"] = (() => new PatchEmbedding(2, 3), [1, 1, 4, 4]), ["mamba"] = (() => new Mamba(3, 4, 2), [2, 4, 3]),
        ["bilinear"] = (() => new Bilinear(2), [2, 3]), ["maxout"] = (() => new Maxout(2, 3), [2, 3]), ["experts"] = (() => new MixtureOfExperts(3, 2, () => new FeedForward(4)), [2, 3, 4]),
        ["graph conv"] = (() => new GraphConv(4, Adjacency), [3, 2]), ["graph attention"] = (() => new GraphAttention(4, Adjacency), [3, 2]),
        ["weight norm"] = (() => new WeightNorm(new Conv2D(2, 2)), [1, 2, 3, 3]),
        ["swish"] = (() => new Swish(), [2, 3]), ["celu"] = (() => new Celu(0.5f), [2, 3]), ["softsign"] = (() => new Softsign(), [2, 3]), ["hard sigmoid"] = (() => new HardSigmoid(), [2, 3])
    };

    /// <summary>Names of the checked layers.</summary>
    public static TheoryData<string> Names => new(Layers.Keys);

    /// <summary>The backward pass agrees with measured slopes, for the input and for every weight.</summary>
    /// <param name="name">Layer to check.</param>
    [Theory]
    [MemberData(nameof(Names))]
    public void MatchesMeasuredSlope(string name) {
        Tensor.Seed(3);
        (Func<Module> create, int[] shape) = Layers[name];
        Module layer = create();
        Tensor input = Tensor.Randn(shape);
        layer.Build(input);
        Check.Gradient(layer.Forward, input, tol: 4e-2, step: 3e-3f);
        foreach ((_, Parameter parameter) in layer.NamedParameters()) {
            Check.Gradient(value => parameter.With(value, () => layer.Forward(input)), parameter.Value.Detach(), tol: 4e-2, step: 3e-3f);
        }
    }

    /// <summary>Spectral norm scales the weights so that nothing is stretched by more than 1.</summary>
    [Fact]
    public void SpectralNormLimitsStretch() {
        Dense dense = new(4, useBias: false);
        SpectralNorm layer = new(dense, iterations: 200);
        Tensor columns = layer.Forward(Tensor.Eye(5));
        Check.Close(1, Linalg.Svd(columns).S.ToArray()[0], 1e-2);
        columns.Sum().Backward();
        Assert.NotNull(dense.Parameters().Single().Grad);
    }

    /// <summary>A small network learns XOR.</summary>
    [Fact]
    public void LearnsXor() {
        Tensor.Seed(1);
        Tensor input = Check.Of([0, 0, 0, 1, 1, 0, 1, 1], 4, 2), target = Check.Of([0, 1, 1, 0], 4, 1);
        Sequential model = new(new Dense(8), new Tanh(), new Dense(1));
        float loss = 1;
        for (int step = 0; step < 1500; step++) {
            model.ZeroGrad();
            Tensor error = Losses.BceWithLogits(model.Forward(input), target);
            error.Backward();
            foreach (Parameter parameter in model.Parameters()) {
                parameter.Value = parameter.Value - 0.5f * parameter.Grad;
            }
            loss = error.Item();
        }
        Assert.True(loss < 0.05f, $"loss stayed at {loss}");
    }
}

/// <summary>Tests for the behaviour of transformer layers.</summary>
public class TransformerTests {
    /// <summary>A minimal cache.</summary>
    sealed class Cache : IKeyValueCache {
        Tensor? keys, values;

        /// <inheritdoc/>
        public int Length => keys?.Size(2) ?? 0;

        /// <inheritdoc/>
        public (Tensor Keys, Tensor Values) Append(Tensor newKeys, Tensor newValues) {
            keys = keys is null ? newKeys : Tensor.Cat(2, keys, newKeys);
            values = values is null ? newValues : Tensor.Cat(2, values, newValues);
            return (keys, values);
        }
    }

    /// <summary>Feeding tokens one by one with a cache gives the same output as all at once.</summary>
    /// <param name="gated">Use the Llama variant.</param>
    [Theory]
    [InlineData(false)] [InlineData(true)]
    public void CacheMatchesFullRun(bool gated) {
        TransformerEncoderLayer layer = new(8, 4, causal: true, gated: gated, rotary: true, keyValueHeads: 2);
        Tensor input = Tensor.Randn(2, 5, 8), full = layer.Forward(input);
        Cache cache = new();
        Tensor[] parts = [layer.Forward(input.Slice(1, 0, 3), null, cache), layer.Forward(input.Slice(1, 3, 4), null, cache), layer.Forward(input.Slice(1, 4, 5), null, cache)];
        Check.Close(full.ToArray(), Tensor.Cat(1, parts));
    }

    /// <summary>Padded tokens do not change the result for real ones.</summary>
    [Fact]
    public void PaddingMaskHidesTokens() {
        TransformerEncoderLayer layer = new(4, 2);
        Tensor real = Tensor.Randn(1, 3, 4), padded = Tensor.Cat(1, real, Tensor.Randn(1, 2, 4));
        Tensor output = layer.Forward(padded, Attention.PaddingMask(Check.Of([1, 1, 1, 0, 0], 1, 5)));
        Check.Close(layer.Forward(real).ToArray(), output.Slice(1, 0, 3));
    }

    /// <summary>Cross-attention accepts a context of another length and size.</summary>
    [Fact]
    public void CrossAttentionShapes()
        => Assert.Equal([2, 3, 8], new MultiHeadAttention(8, 2).Forward(Tensor.Randn(2, 3, 8), Tensor.Randn(2, 7, 5)).Shape);
}

/// <summary>Tests for names, buffers, freezing and building.</summary>
public class ModuleSystemTests {
    /// <summary>Names follow the nesting, and shared weights appear once.</summary>
    [Fact]
    public void NamesFollowNesting() {
        Dense shared = new(2);
        Sequential model = new(shared, new Sequential(new BatchNorm()), shared);
        model.Build(Tensor.Ones(3, 2));
        Assert.Equal(["0.weights", "0.bias", "1.0.scale", "1.0.shift"], model.NamedParameters().Select(entry => entry.Name));
        Assert.Equal(["1.0.runningMean", "1.0.runningVariance"], model.NamedBuffers().Select(entry => entry.Name));
    }

    /// <summary>Building restores the mode, also of modules that were added on the way.</summary>
    [Fact]
    public void BuildKeepsTrainingMode() {
        ResidualBlock block = new(4, 2);
        block.Build(Tensor.Ones(1, 2, 4, 4));
        Assert.Equal(3, block.Children.Count);
        Assert.All(block.Children, child => Assert.True(child.Value.IsTraining));
        Check.Close(new float[4], block.NamedBuffers().First().Value.Value);
    }

    /// <summary>Frozen modules get no gradients, even for weights created later.</summary>
    [Fact]
    public void FreezeStopsGradients() {
        Dense frozen = new(3), head = new(1);
        frozen.Freeze();
        head.Forward(frozen.Forward(Tensor.Ones(2, 2))).Sum().Backward();
        Assert.All(frozen.Parameters(), parameter => Assert.Null(parameter.Grad));
        Assert.All(head.Parameters(), parameter => Assert.NotNull(parameter.Grad));
        frozen.Freeze(false);
        frozen.Forward(Tensor.Ones(2, 2)).Sum().Backward();
        Assert.All(frozen.Parameters(), parameter => Assert.NotNull(parameter.Grad));
    }
}

/// <summary>Tests for losses that train.</summary>
public class LossGradientTests {
    static readonly Tensor Target = Check.Of([1, 0, 1, 0, 1, 1], 2, 3);
    static readonly Tensor Classes = Check.Of([2, 0], 2);
    static readonly Tensor Boxes = Check.Of([0, 0, 2, 2, 1, 1, 4, 3], 2, 4);

    /// <summary>Losses by name, with the prediction each one is tried on.</summary>
    static readonly Dictionary<string, (Func<Tensor, Tensor> Loss, Tensor Input)> Cases = new() {
        ["mse"] = (x => Losses.Mse(x, Target), Points(2, 3)), ["huber"] = (x => Losses.Huber(x, Target), Points(2, 3)), ["cross entropy"] = (x => Losses.CrossEntropy(x, Classes), Points(2, 3)),
        ["bce"] = (x => Losses.BceWithLogits(x, Target), Points(2, 3)), ["bce at zero"] = (x => Losses.BceWithLogits(x, Target), Tensor.Zeros(2, 3)),
        ["focal"] = (x => Losses.FocalBinary(x, Target), Points(2, 3)), ["smoothed"] = (x => Losses.SmoothedCrossEntropy(x, Classes), Points(2, 3)), ["masked"] = (x => Losses.MaskedCrossEntropy(x, Check.Of([2, -100], 2)), Points(2, 3)),
        ["infonce"] = (x => Losses.InfoNce(x, Target + 0.1f, 0.5f), Points(2, 3)), ["log cosh"] = (x => Losses.LogCosh(x, Target), Points(2, 3)),
        ["tversky"] = (x => MetricLosses.Tversky(x.Sigmoid(), Target), Points(2, 3)), ["quantile"] = (x => MetricLosses.Quantile(x, Target, 0.9f), Points(2, 3)),
        ["arcface"] = (x => MetricLosses.ArcFace(x, Points(4, 3), Classes, scale: 4), Points(2, 3) + 0.3f), ["supcon"] = (x => MetricLosses.SupervisedContrastive(x, Check.Of([0, 1, 0, 1], 4), 0.5f), Points(4, 3)),
        ["vae"] = (x => MetricLosses.VaeKl(x, x * 0.5f), Points(2, 3)), ["wasserstein"] = (x => MetricLosses.WassersteinCritic(x, x.Square()) + MetricLosses.WassersteinGenerator(x), Points(2, 3)),
        ["giou"] = (x => MetricLosses.Box(x, Boxes, BoxOverlap.Generalized), Check.Of([0.5f, 0.3f, 2.4f, 2.7f, 5, 5, 6.5f, 7], 2, 4)), ["diou"] = (x => MetricLosses.Box(x, Boxes, BoxOverlap.Distance), Check.Of([0.5f, 0.3f, 2.4f, 2.7f, 5, 5, 6.5f, 7], 2, 4)),
        ["ctc"] = (x => SequenceLosses.Ctc(Activations.LogSoftmax(x), [1, 1, 2]), Points(6, 3)), ["rnnt"] = (x => SequenceLosses.Rnnt(x, x.Slice(1, 0, 2) * 0.5f), Points(4, 3))
    };

    static Tensor Points(int rows, int columns)
        => Check.Of([.. Enumerable.Range(1, rows * columns).Select(i => 1.2f * MathF.Sin(i * 2.3f))], rows, columns);

    /// <summary>Names of the checked losses.</summary>
    public static TheoryData<string> Names => new(Cases.Keys);

    /// <summary>The backward pass agrees with measured slopes.</summary>
    /// <param name="name">Loss to check.</param>
    [Theory]
    [MemberData(nameof(Names))]
    public void MatchesMeasuredSlope(string name) => Check.Gradient(Cases[name].Loss, Cases[name].Input);

    /// <summary>The trainable sequence losses agree with the plain ones.</summary>
    [Fact]
    public void SequenceLossesMatchReference() {
        Tensor scores = Activations.LogSoftmax(Points(6, 3));
        float[,] table = Table(scores);
        foreach (int[] labels in new int[][] { [], [1], [1, 2], [2, 2, 1] }) {
            Check.Close(Losses.CtcLoss(table, labels), SequenceLosses.Ctc(scores, labels).Item());
        }
        Tensor blank = Points(4, 3), emit = Points(4, 2);
        Check.Close(Losses.RnntLoss(Table(blank), Table(emit)), SequenceLosses.Rnnt(blank, emit).Item());
    }

    /// <summary>The trainable scan agrees with the plain one.</summary>
    [Fact]
    public void SelectiveScanMatchesReference() {
        Tensor input = Points(4, 2), step = Points(4, 2).Abs(), decay = -Points(2, 3).Abs(), enter = Points(4, 3), read = Points(4, 3) + 0.1f;
        float[,] expected = SequenceModels.SelectiveScan(Table(input), Table(step), Table(decay), Table(enter), Table(read), [0.5f, 1]);
        Tensor actual = SequenceModels.SelectiveScan(input.Unsqueeze(0), step.Unsqueeze(0), decay, enter.Unsqueeze(0), read.Unsqueeze(0), Check.Of([0.5f, 1], 2));
        Check.Close([.. expected.Cast<float>()], actual);
    }

    /// <summary>Equal boxes cost nothing, and padded labels are ignored.</summary>
    [Fact]
    public void LossObjects() {
        Check.Close(0, new BoxLoss().Compute(Boxes, Boxes).Item());
        Tensor scores = Activations.LogSoftmax(Points(6, 3)).Unsqueeze(0);
        Check.Close(new CtcLoss().Compute(scores, Check.Of([1, 2], 1, 2)).Item(), new CtcLoss().Compute(scores, Check.Of([1, 2, -1], 1, 3)).Item());
    }

    /// <summary>Large inputs give finite gradients.</summary>
    [Fact]
    public void LargeInputsStayFinite() {
        foreach (Func<Tensor, Tensor> function in new Func<Tensor, Tensor>[] { x => Activations.Elu(x), Activations.Selu, Activations.Sigmoid, Activations.Softplus, x => Losses.Dpo(x, -x, x * 0f, x * 0f, 5) }) {
            Tensor input = Check.Of([-500, 500], 2).TrackGradient();
            function(input).Sum().Backward();
            Assert.All(input.Grad!.ToArray(), slope => Assert.True(float.IsFinite(slope)));
        }
    }

    /// <summary>Hard choices are exactly 0 or 1 and still pass gradients on.</summary>
    [Fact]
    public void GumbelSoftmaxPicksOne() {
        Tensor logits = Points(5, 4).TrackGradient(), choice = Activations.GumbelSoftmax(logits, hard: true);
        Check.Close([1, 1, 1, 1, 1], choice.Sum(1));
        Check.Close([1, 1, 1, 1, 1], choice.Max(1));
        (choice * Points(5, 4)).Sum().Backward();
        Assert.Contains(logits.Grad!.ToArray(), slope => slope is not 0);
    }

    static float[,] Table(Tensor tensor) {
        float[,] table = new float[tensor.Size(0), tensor.Size(1)];
        System.Buffer.BlockCopy(tensor.ToArray(), 0, table, 0, table.Length * sizeof(float));
        return table;
    }
}
