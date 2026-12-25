using Grove.Core;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Ready-made networks. All of them return raw scores, so train classifiers with <see cref="CrossEntropyLoss"/>.</summary>
public static class Networks {
    /// <summary>Plain fully connected network for tables. Inputs of more dimensions are flattened.</summary>
    /// <param name="hidden">Size of each hidden layer.</param>
    /// <param name="outputs">Number of classes, or of predicted values.</param>
    /// <param name="activation">Creates the function between layers, or null for ReLU.</param>
    /// <param name="dropout">Chance of dropping each hidden value while training.</param>
    /// <param name="normalize">Add batch normalization, which speeds up deep networks.</param>
    /// <returns>The network.</returns>
    public static Sequential Mlp(int[] hidden, int outputs, Func<Module>? activation = null, float dropout = 0, bool normalize = false) {
        List<Module> layers = [new Flatten()];
        foreach (int size in hidden) {
            layers.Add(new Dense(size, useBias: !normalize));
            if (normalize) {
                layers.Add(new BatchNorm());
            }
            layers.Add(activation?.Invoke() ?? new Relu());
            if (dropout > 0) {
                layers.Add(new Dropout(dropout));
            }
        }
        return new Sequential([.. layers, new Dense(outputs)]);
    }

    /// <summary>The classic LeNet-5 for small gray images, with ReLU and max pooling.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <returns>The network.</returns>
    public static Sequential LeNet(int classCount) => new(
        new Conv2D(6, 5, padding: 2), new Relu(), new MaxPool2D(2),
        new Conv2D(16, 5), new Relu(), new MaxPool2D(2),
        new Flatten(), new Dense(120), new Relu(), new Dense(84), new Relu(), new Dense(classCount));

    /// <summary>A modern small CNN. Good first choice for your own images. It works with any image size.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="filters">Channels of each stage. Every stage halves the height and width.</param>
    /// <param name="dropout">Chance of dropping each value before the last layer.</param>
    /// <returns>The network.</returns>
    public static Sequential Cnn(int classCount, int[]? filters = null, float dropout = 0.2f) {
        List<Module> layers = [];
        foreach (int count in filters ?? [16, 32, 64]) {
            layers.AddRange([new Conv2D(count, 3, padding: 1, useBias: false), new BatchNorm(), new Relu(), new MaxPool2D(2)]);
        }
        return new Sequential([.. layers, new GlobalAvgPool(), new Dropout(dropout), new Dense(classCount)]);
    }

    /// <summary>ResNet, a network with shortcuts.</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="blocks">Residual blocks per stage. [2, 2, 2, 2] is ResNet-18 and [3, 4, 6, 3] is ResNet-34.</param>
    /// <param name="filters">Channels of the first stage. They double at every later stage.</param>
    /// <param name="smallImages">Keep the full size at the start. Use it for images below about 100 pixels.</param>
    /// <param name="bottleneck">Use blocks of three convolutions with four times more output channels. With [3, 4, 6, 3] this is ResNet-50.</param>
    /// <returns>The network.</returns>
    public static Sequential ResNet(int classCount, int[]? blocks = null, int filters = 64, bool smallImages = true, bool bottleneck = false) {
        List<Module> layers = smallImages
            ? [new Conv2D(filters, 3, padding: 1, useBias: false), new BatchNorm(), new Relu()]
            : [new Conv2D(filters, 7, stride: 2, padding: 3, useBias: false), new BatchNorm(), new Relu(), new MaxPool2D(3, 2, 1)];
        foreach ((int stage, int count) in (blocks ?? [2, 2, 2, 2]).Index()) {
            for (int block = 0; block < count; block++) {
                int size = filters << stage, stride = block is 0 && stage > 0 ? 2 : 1;
                layers.Add(bottleneck ? new BottleneckBlock(size, stride) : new ResidualBlock(size, stride));
            }
        }
        return new Sequential([.. layers, new GlobalAvgPool(), new Dense(classCount)]);
    }
}

/// <summary>Finds a class for every pixel. It shrinks the image, grows it back, and reuses fine details from the way down.</summary>
public sealed class UNet : Module {
    private readonly Module[] down;
    private readonly Module[] grow;
    private readonly Module[] up;
    private readonly Module bottom;
    private readonly Module head;
    private readonly MaxPool2D pool = new(2);

    /// <summary>Creates the network.</summary>
    /// <param name="classCount">Output channels: scores per class for <see cref="PixelCrossEntropyLoss"/>, or 1 for a yes-or-no mask.</param>
    /// <param name="filters">Channels of the first level. They double at every level.</param>
    /// <param name="depth">How often the image is halved.</param>
    public UNet(int classCount, int filters = 32, int depth = 4) {
        Remember(new { classCount, filters, depth });
        down = new Module[depth];
        grow = new Module[depth];
        up = new Module[depth];
        for (int level = 0; level < depth; level++) {
            down[level] = AddChild(Block(filters << level), $"down{level}");
            grow[level] = AddChild(new ConvTranspose2D(filters << level, 2, stride: 2), $"grow{level}");
            up[level] = AddChild(Block(filters << level), $"up{level}");
        }
        bottom = AddChild(Block(filters << depth), "bottom");
        head = AddChild(new Conv2D(classCount, 1), "head");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        int unit = 1 << down.Length;
        if (input.Size(2) % unit is not 0 || input.Size(3) % unit is not 0) {
            throw new ArgumentException($"Height and width must be multiples of {unit}. Resize or pad the images first.", nameof(input));
        }
        Tensor[] details = new Tensor[down.Length];
        for (int level = 0; level < down.Length; level++) {
            details[level] = down[level].Forward(input);
            input = pool.Forward(details[level]);
        }
        input = bottom.Forward(input);
        for (int level = down.Length - 1; level >= 0; level--) {
            input = up[level].Forward(Tensor.Cat(1, details[level], grow[level].Forward(input)));
        }
        return head.Forward(input);
    }

    private static Sequential Block(int filters) => new(
        new Conv2D(filters, 3, padding: 1, useBias: false), new BatchNorm(), new Relu(),
        new Conv2D(filters, 3, padding: 1, useBias: false), new BatchNorm(), new Relu());
}

/// <summary>Squeezes the input through a small code and rebuilds it. Train it with the input as target.</summary>
public sealed class Autoencoder : Module {
    private readonly Module encoder;
    private readonly Module decoder;

    /// <summary>Creates the network.</summary>
    /// <param name="encoder">Turns an input into its code.</param>
    /// <param name="decoder">Turns a code into an output shaped like the input.</param>
    public Autoencoder(Module encoder, Module decoder) {
        this.encoder = AddChild(encoder, "encoder");
        this.decoder = AddChild(decoder, "decoder");
    }

    /// <summary>Computes the code.</summary>
    /// <param name="input">Input batch.</param>
    /// <returns>The code.</returns>
    public Tensor Encode(Tensor input) => encoder.Forward(input);

    /// <summary>Rebuilds inputs from their code.</summary>
    /// <param name="code">Output of <see cref="Encode"/>.</param>
    /// <returns>The rebuilt inputs.</returns>
    public Tensor Decode(Tensor code) => decoder.Forward(code);

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Decode(Encode(input));
}

/// <summary>Autoencoder whose codes follow a normal distribution, so new samples can be made from random codes. Train it with <see cref="VaeLoss"/>.</summary>
public sealed class Vae : Module {
    private readonly int codeSize;
    private readonly Module encoder;
    private readonly Module decoder;

    /// <summary>Creates the network.</summary>
    /// <param name="encoder">Returns twice the code size: means first, then log-variances. Shaped [batch, 2 * codeSize].</param>
    /// <param name="decoder">Turns codes [batch, codeSize] into outputs shaped like the input.</param>
    /// <param name="codeSize">Numbers per code.</param>
    public Vae(Module encoder, Module decoder, int codeSize) {
        this.encoder = AddChild(encoder, "encoder");
        this.decoder = AddChild(decoder, "decoder");
        this.codeSize = codeSize;
    }

    /// <summary>Means and log-variances of the last batch, for the loss.</summary>
    internal (Tensor Mean, Tensor LogVariance)? Last { get; private set; }

    /// <summary>Finds the distribution of the code.</summary>
    /// <param name="input">Input batch.</param>
    /// <returns>Means and log-variances, both [batch, codeSize].</returns>
    public (Tensor Mean, Tensor LogVariance) Encode(Tensor input) {
        Tensor[] halves = encoder.Forward(input).Split(1, codeSize, codeSize);
        return (halves[0], halves[1].Clamp(-20, 20));           // keeps the exponential finite
    }

    /// <summary>Makes new samples.</summary>
    /// <param name="count">Number of samples.</param>
    /// <returns>Decoder outputs.</returns>
    public Tensor Sample(int count) => decoder.Forward(Tensor.Randn(count, codeSize));

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        (Tensor mean, Tensor logVariance) = Encode(input);
        Last = (mean, logVariance);
        return decoder.Forward(IsTraining ? mean + (0.5f * logVariance).Exp() * Tensor.Randn(mean.Shape) : mean);
    }
}

/// <summary>Squared error per sample plus the pull of the codes toward a normal distribution.</summary>
public sealed class VaeLoss : Loss {
    private readonly Vae model;
    private readonly float beta;

    /// <summary>Creates the loss.</summary>
    /// <param name="model">The trained model. The loss uses the codes of its last batch.</param>
    /// <param name="beta">Strength of the pull.</param>
    public VaeLoss(Vae model, float beta = 1) {
        this.model = model;
        this.beta = beta;
    }

    /// <inheritdoc/>
    public override Tensor Compute(Tensor prediction, Tensor target) {
        (Tensor mean, Tensor logVariance) = model.Last ?? throw new InvalidOperationException("Run the model before its loss.");
        return (prediction - target).Square().Sum() / prediction.Size(0) + beta * MetricLosses.VaeKl(mean, logVariance);
    }
}
