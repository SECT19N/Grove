using Grove.Core;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Ready-made networks. All of them return raw scores, so train classifiers with <see cref="CrossEntropyLoss"/>.</summary>
/// <remarks>Start here. <c>Mlp</c> is for tables, <c>Cnn</c> for small images, <c>AudioCnn</c> for sounds. With fewer than a few thousand photos, use <see cref="Pretrained"/>. More in the <see href="https://sect19n.github.io/Grove/guides/getting-started.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Networks" /></example>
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

    /// <summary>A CNN for sounds and spoken commands, on pictures of their pitches over time as LogMel makes them, [batch, 1, bands, times].</summary>
    /// <param name="classCount">Number of classes.</param>
    /// <param name="filters">Channels of each stage. Every stage halves both sides.</param>
    /// <param name="dropout">Chance of dropping each value before the last layer.</param>
    /// <returns>The network.</returns>
    public static Sequential AudioCnn(int classCount, int[]? filters = null, float dropout = 0.3f) {
        List<Module> layers = [];
        foreach (int count in filters ?? [24, 48, 96]) {
            layers.AddRange([new Conv2D(count, 3, padding: 1, useBias: false), new BatchNorm(), new Relu(), new Conv2D(count, 3, padding: 1, useBias: false), new BatchNorm(), new Relu(), new MaxPool2D(2)]);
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
/// <remarks>Use it if every pixel needs an answer. With few photos, <c>UNet.On</c> starts from a pretrained network. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="UNet" /></example>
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
    /// <param name="groupNorm">Norm each image on its own instead of the whole batch. Needed for diffusion, where the images of a batch have different amounts of noise. The filters must divide by 8.</param>
    public UNet(int classCount, int filters = 32, int depth = 4, bool groupNorm = false) {
        Remember(new { classCount, filters, depth, groupNorm });
        down = new Module[depth];
        grow = new Module[depth];
        up = new Module[depth];
        for (int level = 0; level < depth; level++) {
            down[level] = AddChild(Block(filters << level, groupNorm), $"down{level}");
            grow[level] = AddChild(new ConvTranspose2D(filters << level, 2, stride: 2), $"grow{level}");
            up[level] = AddChild(Block(filters << level, groupNorm), $"up{level}");
        }
        bottom = AddChild(Block(filters << depth, groupNorm), "bottom");
        head = AddChild(new Conv2D(classCount, 1), "head");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        int unit = 1 << down.Length, height = input.Size(2), width = input.Size(3);
        // Odd sizes are filled up by repeating the edge, and cut off again at the end.
        input = input.Pad(2, 0, (unit - height % unit) % unit, PadMode.Replicate).Pad(3, 0, (unit - width % unit) % unit, PadMode.Replicate);
        Tensor[] details = new Tensor[down.Length];
        for (int level = 0; level < down.Length; level++) {
            details[level] = down[level].Forward(input);
            input = pool.Forward(details[level]);
        }
        input = bottom.Forward(input);
        for (int level = down.Length - 1; level >= 0; level--) {
            input = up[level].Forward(Tensor.Cat(1, details[level], grow[level].Forward(input)));
        }
        return head.Forward(input).Slice(2, 0, height).Slice(3, 0, width);
    }

    /// <summary>A U-Net whose way down is a pretrained network, such as Pretrained.ResNet18(head: false). It needs far fewer images than one that starts from nothing.</summary>
    /// <param name="backbone">Convolutional network that makes the image smaller step by step.</param>
    /// <param name="classCount">Scores per pixel.</param>
    /// <returns>The network. Images of any size from 32 pixels work.</returns>
    public static BackboneUNet On(Sequential backbone, int classCount) => new(backbone, classCount);

    internal static Sequential Block(int filters, bool groupNorm = false) {
        const int Groups = 8;
        return new(new Conv2D(filters, 3, padding: 1, useBias: false), Norm(), new Relu(), new Conv2D(filters, 3, padding: 1, useBias: false), Norm(), new Relu());

        Module Norm() => groupNorm ? new GroupNorm(Groups) : new BatchNorm();
    }
}

/// <summary>Segmentation network on top of another network, made by <see cref="UNet.On"/>. The backbone looks at the image in smaller and smaller sizes, and this network joins them again from coarse to fine.</summary>
public sealed class BackboneUNet : Module {
    private readonly Sequential backbone;
    private readonly int classCount;
    private readonly int[] filters;
    private readonly List<Module> up = [];
    private readonly Module head;

    /// <summary>Creates the network.</summary>
    /// <param name="backbone">Convolutional network that makes the image smaller step by step. Its last layers for classes are not used.</param>
    /// <param name="classCount">Scores per pixel.</param>
    /// <param name="filters">Channels of each step on the way up, from coarse to fine, or null for 128, 64, 48, 32 and 16. If there are more steps, the last number is used again.</param>
    public BackboneUNet(Sequential backbone, int classCount, int[]? filters = null) {
        this.classCount = classCount;
        this.filters = filters ?? [128, 64, 48, 32, 16];
        this.backbone = AddChild(backbone, "backbone");
        head = AddChild(new Conv2D(this.classCount, 1), "head");
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        List<Tensor> levels = Levels(backbone, input);
        Tensor hidden = levels[^1];
        for (int level = levels.Count - 2, step = 0; level >= 0; level--) {
            // A backbone may skip a size. Then the way up still takes one step at a time.
            while (hidden.Size(2) * 3 < levels[level].Size(2)) {
                hidden = Up(step++, Grow(hidden, hidden.Size(2) * 2, hidden.Size(3) * 2));
            }
            hidden = Up(step++, Tensor.Cat(1, levels[level], Grow(hidden, levels[level].Size(2), levels[level].Size(3))));
        }
        return head.Forward(hidden);
    }

    private Tensor Up(int step, Tensor input) {
        if (step == up.Count) {
            up.Add(AddChild(UNet.Block(filters[Math.Min(step, filters.Length - 1)]), $"up{step}"));
        }
        return up[step].Forward(input);
    }

    static Tensor Grow(Tensor input, int height, int width) => Resampling.Nearest(Resampling.Nearest(input, 2, height), 3, width);

    /// <summary>Runs a network and keeps the last result of every image size, from fine to coarse. The first one is the image itself.</summary>
    /// <param name="backbone">Convolutional network that makes the image smaller step by step.</param>
    /// <param name="input">Images shaped [batch, channels, height, width].</param>
    /// <returns>One tensor for each size.</returns>
    internal static List<Tensor> Levels(Sequential backbone, Tensor input) {
        List<Tensor> levels = [input];
        foreach ((string name, Module layer) in backbone.Children) {
            Tensor output = layer.Forward(levels[^1]);
            if (output.Rank is not 4) {
                break;                                          // from here on, the network is about whole images
            }
            if (output.Size(2) == levels[^1].Size(2)) {
                levels[^1] = output;
            } else {
                levels.Add(output);
            }
        }
        return levels.Count > 1 ? levels : throw new ArgumentException("The backbone never makes the image smaller. Use a convolutional network, such as Pretrained.ResNet18(head: false).", nameof(backbone));
    }
}

/// <summary>Squeezes the input through a small code and rebuilds it. Train it with the input as target.</summary>
/// <remarks>Use it to make data smaller, or to find unusual samples: those are rebuilt badly.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Autoencoder" /></example>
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
/// <remarks>Use it if you want new samples and a smooth space of codes. For sharp images, use <see cref="Diffusion"/>. More in the <see href="https://sect19n.github.io/Grove/guides/drawing-images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Vae" /></example>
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
