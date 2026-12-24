namespace Grove.Nn.Tests;

/// <summary>Tests for the window position tables. These run without the tensor engine.</summary>
public class WindowIndexTests {
    // Index 4 stands for "outside the input", which reads as zero.
    /// <summary>Padded positions point past the input.</summary>
    [Fact] public void PaddingPointsOutside()
        => Assert.Equal([4, 0, 0, 1, 1, 2, 2, 3, 3, 4], Convolution.WindowIndices([4], [2], [5], 1, 1, 1));

    /// <summary>Dilation leaves gaps between positions.</summary>
    [Fact] public void DilationSkips()
        => Assert.Equal([0, 2, 1, 3], Convolution.WindowIndices([4], [2], [2], 1, 0, 2));

    /// <summary>Two-dimensional windows are listed row by row.</summary>
    [Fact] public void TwoDimensionsAreRowMajor()
        => Assert.Equal([0, 1, 3, 4], Convolution.WindowIndices([3, 3], [2, 2], [1, 1], 1, 0, 1));

    /// <summary>The table of a transposed convolution.</summary>
    [Fact] public void TransposedScatters()
        => Assert.Equal([0, 2, 2, 0, 1, 2, 2, 1], Convolution.TransposedWindowIndices([2], [2], [4], 2, 0, 1));
}

/// <summary>Tests for convolution and pooling on tensors.</summary>
public class ConvolutionFunctionTests {
    /// <summary>Each output is the window sum plus the bias.</summary>
    [Fact] public void Conv2dSumsTheWindow() {
        Tensor input = Check.Of([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 1, 3, 3);
        Tensor output = Convolution.Conv(input, Tensor.Ones(1, 1, 2, 2), Check.Of([1], 1));
        Check.Close([1, 1, 2, 2], [13, 17, 25, 29], output);
    }

    /// <summary>One group per channel.</summary>
    [Fact] public void Depthwise() {
        Tensor output = Convolution.Conv(Check.Of([2, 3], 1, 2, 1), Check.Of([10, 100], 2, 1, 1), null, groups: 2);
        Check.Close([1, 2, 1], [20, 300], output);
    }

    /// <summary>Transposed convolution with a stride.</summary>
    [Fact] public void Transposed()
        => Check.Close([1, 1, 4], [1, 1, 2, 2],
                       Convolution.ConvTranspose(Check.Of([1, 2], 1, 1, 2), Tensor.Ones(1, 1, 2), null, stride: 2));

    /// <summary>Max and average pooling.</summary>
    [Fact] public void Pooling() {
        Tensor input = Check.Of([1, 2, 3, 4], 1, 1, 4);
        Check.Close([1, 1, 2], [2, 4], Convolution.MaxPool(input, 2, 2));
        Check.Close([1, 1, 2], [1.5f, 3.5f], Convolution.AvgPool(input, 2, 2));
    }
}

/// <summary>Tests for layer objects.</summary>
public class ModuleTests {
    /// <summary>Weights are created on the first call.</summary>
    [Fact] public void DenseWorksOutItsInputSize() {
        Dense dense = new(3);
        Assert.Empty(dense.Parameters());
        Assert.Equal([2, 3], dense.Forward(Tensor.Ones(2, 5)).Shape);
        Assert.Equal(2, dense.Parameters().Count());
    }

    /// <summary>A chain runs in order and exposes all weights.</summary>
    [Fact] public void SequentialChainsAndCollectsParameters() {
        Sequential model = new(new Dense(4), new Relu(), new Dense(2));
        Assert.Equal([1, 2], model.Forward(Tensor.Ones(1, 3)).Shape);
        Assert.Equal(4, model.Parameters().Count());
    }

    /// <summary>Switching mode affects inner modules.</summary>
    [Fact] public void TrainingModeReachesChildren() {
        Dropout dropout = new(0.5f);
        Sequential model = new(new Residual(dropout));
        model.SetTraining(false);
        Assert.False(dropout.IsTraining);
        Tensor input = Tensor.Ones(3);
        Assert.Same(input, dropout.Forward(input));
    }

    /// <summary>Residual, concatenation and repetition.</summary>
    [Fact] public void Composition() {
        Tensor input = Tensor.Ones(1, 1);
        Check.Close([0], new Residual(new Sequential(new Negate())).Forward(input));
        Check.Close([1, 2], [1, -1], new Concatenate(new Relu(), new Negate()).Forward(input));
        Check.Close([-1], new Repeat(3, () => new Negate()).Forward(input));
    }

    /// <summary>Dimensions after the batch are joined.</summary>
    [Fact] public void Flatten()
        => Assert.Equal([2, 12], new Flatten().Forward(Tensor.Zeros(2, 3, 4)).Shape);

    /// <summary>Output shapes in one, two and three dimensions.</summary>
    /// <param name="dimensions">Number of spatial dimensions.</param>
    [Theory]
    [InlineData(1)] [InlineData(2)] [InlineData(3)]
    public void ConvolutionLayers(int dimensions) {
        int[] shape = [2, 3, .. Enumerable.Repeat(4, dimensions)];
        Module convolution = dimensions is 1 ? new Conv1D(5, 3) : dimensions is 2 ? new Conv2D(5, 3) : new Conv3D(5, 3);
        int[] expected = [2, 5, .. Enumerable.Repeat(2, dimensions)];
        Assert.Equal(expected, convolution.Forward(Tensor.Ones(shape)).Shape);
    }

    /// <summary>Output shapes of transposed and pooling layers.</summary>
    [Fact] public void TransposedAndPoolingLayers() {
        Assert.Equal([1, 2, 8, 8], new ConvTranspose2D(2, 2, stride: 2).Forward(Tensor.Ones(1, 3, 4, 4)).Shape);
        Assert.Equal([1, 3, 2, 2], new MaxPool2D(2).Forward(Tensor.Ones(1, 3, 4, 4)).Shape);
        Assert.Equal([1, 3], new GlobalAvgPool().Forward(Tensor.Ones(1, 3, 4, 4)).Shape);
    }

    /// <summary>Output shapes of the recurrent layers.</summary>
    /// <param name="bidirectional">Read the sequence both ways.</param>
    /// <param name="outputSize">Wanted number of output features.</param>
    [Theory]
    [InlineData(false, 6)] [InlineData(true, 12)]
    public void RecurrentLayers(bool bidirectional, int outputSize) {
        Tensor input = Tensor.Ones(2, 5, 4);
        int[] expected = [2, 5, outputSize];
        Assert.Equal(expected, new Rnn(6, 2, bidirectional).Forward(input).Shape);
        Assert.Equal(expected, new Lstm(6, 2, bidirectional).Forward(input).Shape);
        Assert.Equal(expected, new Gru(6, 2, bidirectional).Forward(input).Shape);
    }

    /// <summary>Output shapes of embedding and attention.</summary>
    [Fact] public void EmbeddingAndAttention() {
        Tensor embedded = new Embedding(10, 8).Forward(Check.Of([1, 2, 3], 1, 3));
        Assert.Equal([1, 3, 8], embedded.Shape);
        Assert.Equal([1, 3, 8], new MultiHeadAttention(8, 2, causal: true).Forward(embedded).Shape);
    }

    /// <summary>Normalization layers keep the shape.</summary>
    [Fact] public void Norms() {
        Tensor input = Tensor.Randn(2, 4, 3, 3);
        foreach (Module norm in new Module[] { new BatchNorm(), new GroupNorm(2), new InstanceNorm() }) {
            Assert.Equal(input.Shape, norm.Forward(input).Shape);
        }
        Assert.Equal(input.Shape, new LayerNorm().Forward(input).Shape);
        Assert.Equal(input.Shape, new RmsNorm().Forward(input).Shape);
    }

    /// <summary>A loss object computes the loss.</summary>
    [Fact] public void LossObjects() {
        Loss loss = new MseLoss();
        Check.Close(1, loss.Compute(Tensor.Ones(2), Tensor.Zeros(2)).Item());
    }

    /// <summary>Watchers hear every run once, inner modules first, also of layers that are created on the way and of extra versions of Forward.</summary>
    [Fact]
    public void Watching() {
        List<string> names = [];
        Module block = new ResidualBlock(4, stride: 2);
        IDisposable watch = block.Watch(call => names.Add(call.Name));
        block.Forward(Tensor.Randn(1, 2, 8, 8));
        Assert.Equal(["first.0", "first.1", "first", "shortcut.0", "shortcut.1", "shortcut", "second.0", "second.1", "second", ""], names);
        watch.Dispose();
        block.Forward(Tensor.Randn(1, 2, 8, 8));
        Assert.Equal(10, names.Count);

        TransformerEncoderLayer layer = new(8, 2);
        int attention = 0;
        using IDisposable other = layer.Watch(call => attention += call.Module is MultiHeadAttention ? 1 : 0);
        layer.Forward(Tensor.Randn(1, 3, 8));
        layer.Forward(Tensor.Randn(1, 3, 8), Tensor.Zeros(3, 3));
        Assert.Equal(2, attention);
    }

    /// <summary>A small user-defined module that flips the sign.</summary>
    sealed class Negate : Module {
        /// <inheritdoc/>
        protected override Tensor Run(Tensor input) => -input;
    }
}
