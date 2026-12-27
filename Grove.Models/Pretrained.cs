using Grove.Core;
using Grove.IO;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Networks that have already learned from 1.3 million photos (ImageNet). They use the network only when asked to download.</summary>
/// <remarks>
/// <para>Use it for photos, above all if you have only a few hundred. <c>ConvNextAtto</c> and <c>MobileNetV3</c> are small, <c>ResNet18</c> is a solid middle.</para>
/// <para>The parts are called colors, stem, stage1 to stage4, pool and head, and some networks have a few more. Use them with <see cref="Sequential.Until"/> and <see cref="Sequential.FreezeUntil"/>.
/// Give them color images with values from 0 to 1. Around 224 by 224 pixels works best, and 32 is the smallest size. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/ModelExamples.cs" region="Pretrained" /></example>
public static class Pretrained {
    /// <summary>ResNet-18, small and fast. The weights come from torchvision and are free to use (BSD license).</summary>
    /// <param name="head">Keep the last layer, which knows 1000 kinds of objects. Without it, the network returns 512 features per image for your own last layer.</param>
    /// <param name="folder">Where the weights are kept, or null for the usual place.</param>
    /// <param name="download">Fetch the weights if they are missing (47 MB).</param>
    /// <returns>The network.</returns>
    public static Sequential ResNet18(bool head = true, string? folder = null, bool download = false)
        => ResNet([2, 2, 2, 2], head, Fetch(18, "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81", folder, download));

    /// <summary>ResNet-34, more accurate and about twice as slow as ResNet-18.</summary>
    /// <param name="head">Keep the last layer, which knows 1000 kinds of objects. Without it, the network returns 512 features per image for your own last layer.</param>
    /// <param name="folder">Where the weights are kept, or null for the usual place.</param>
    /// <param name="download">Fetch the weights if they are missing (87 MB).</param>
    /// <returns>The network.</returns>
    public static Sequential ResNet34(bool head = true, string? folder = null, bool download = false)
        => ResNet([3, 4, 6, 3], head, Fetch(34, "0bb82595a564991a9d424708b33f5d843f5aaed7f6c0886ff10849ff97022235", folder, download));

    /// <summary>ResNet-50, larger and more accurate than ResNet-34. The weights come from torchvision and are free to use (BSD license).</summary>
    /// <param name="head">Keep the last layer, which knows 1000 kinds of objects. Without it, the network returns 2048 features per image for your own last layer.</param>
    /// <param name="folder">Where the weights are kept, or null for the usual place.</param>
    /// <param name="download">Fetch the weights if they are missing (102 MB).</param>
    /// <returns>The network.</returns>
    public static Sequential ResNet50(bool head = true, string? folder = null, bool download = false)
        => ResNet([3, 4, 6, 3], head, Fetch(50, "5d061a3c593d795bfe682d9b152bafbcf550579873492def3515b46db1189888", folder, download), bottleneck: true);

    /// <summary>EfficientNet-B0: as accurate as ResNet-50 with a fifth of the weights. The parts between stem and pool are stage1 to stage7 and final. The weights come from timm (Apache license).</summary>
    /// <param name="head">Keep the last layer, which knows 1000 kinds of objects. Without it, the network returns 1280 features per image for your own last layer.</param>
    /// <param name="folder">Where the weights are kept, or null for the usual place.</param>
    /// <param name="download">Fetch the weights if they are missing (21 MB).</param>
    /// <returns>The network.</returns>
    public static Sequential EfficientNetB0(bool head = true, string? folder = null, bool download = false)
        => EfficientNet(head, Fetch("efficientnet_b0", "ra_in1k", "d569899762ea9b1384ee07f4af64805cf8caa1c55f9253ebb1080dc40e87a2cd", folder, download));

    /// <summary>MobileNetV3 Large, made for phones and other slow computers. The parts between stem and pool are stage1 to stage6 and final. The part neck follows pool. The weights come from timm (Apache license).</summary>
    /// <param name="head">Keep the last layer, which knows 1000 kinds of objects. Without it, the network returns 1280 features per image for your own last layer.</param>
    /// <param name="folder">Where the weights are kept, or null for the usual place.</param>
    /// <param name="download">Fetch the weights if they are missing (22 MB).</param>
    /// <returns>The network.</returns>
    public static Sequential MobileNetV3(bool head = true, string? folder = null, bool download = false)
        => MobileNet(head, Fetch("mobilenetv3_large_100", "ra_in1k", "f425af34cc1cead2b5d6211f789a1f30b94835dc32f9c0fcc5a916e4fd2dde85", folder, download));

    /// <summary>ConvNeXt Atto, a small modern network without batch norm, so it also trains well with very small batches. The part norm follows pool. The weights come from timm (Apache license).</summary>
    /// <param name="head">Keep the last layer, which knows 1000 kinds of objects. Without it, the network returns 320 features per image for your own last layer.</param>
    /// <param name="folder">Where the weights are kept, or null for the usual place.</param>
    /// <param name="download">Fetch the weights if they are missing (15 MB).</param>
    /// <returns>The network.</returns>
    public static Sequential ConvNextAtto(bool head = true, string? folder = null, bool download = false)
        => ConvNext(head, Fetch("convnext_atto", "d2_in1k", "0f70bc49f1896c8c15af857d2d1d418abfaf097a62b4e29a35e6e65b752f5953", folder, download));

    /// <summary>A small vision transformer that first learned from 14 million photos. Each stage is three of its layers, and the part norm comes before pool. The weights come from timm (Apache license).</summary>
    /// <param name="head">Keep the last layer, which knows 1000 kinds of objects. Without it, the network returns 192 features per image for your own last layer.</param>
    /// <param name="imageSize">Height and width of your images, a multiple of 16. The network learned with 224. For other sizes, its positions are stretched or shrunk.</param>
    /// <param name="folder">Where the weights are kept, or null for the usual place.</param>
    /// <param name="download">Fetch the weights if they are missing (23 MB).</param>
    /// <returns>The network.</returns>
    public static Sequential VitTiny(bool head = true, int imageSize = 224, string? folder = null, bool download = false)
        => Vit(head, imageSize, Fetch("vit_tiny_patch16_224", "augreg_in21k_ft_in1k", "fecf81b492bd13ee7a5297cb74d1d417aac8bf7e1b7d96aed89c4691984587ed", folder, download));

    /// <summary>Names of the 1000 kinds of objects, in the order of the head's scores.</summary>
    /// <param name="folder">Where the list is kept, or null for the usual place.</param>
    /// <param name="download">Fetch the list if it is missing (10 KB).</param>
    /// <returns>The names.</returns>
    public static string[] ImageNetClasses(string? folder = null, bool download = false)
        => File.ReadAllLines(Download.Fetch(folder ?? Download.DefaultFolder("models"), "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt",
                                            "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5", download));

    static string Fetch(int layers, string checksum, string? folder, bool download)
        => Fetch($"resnet{layers}", "tv_in1k", checksum, folder, download);

    static string Fetch(string name, string version, string checksum, string? folder, bool download)
        => Download.Fetch(folder ?? Download.DefaultFolder("models"), $"https://huggingface.co/timm/{name}.{version}/resolve/main/model.safetensors", checksum, download, $"{name}.safetensors");

    /// <summary>Builds the network and fills it from a file with torchvision's names.</summary>
    internal static Sequential ResNet(int[] blocks, bool head, string path, int filters = 64, int classCount = 1000, bool bottleneck = false) {
        Sequential plain = Networks.ResNet(classCount, blocks, filters, smallImages: false, bottleneck);
        Module[] layers = [.. plain.Children.Select(child => child.Value)];
        const int StemLength = 4;
        List<(string Name, Module Layer)> parts = [("colors", ImageNetColors()), ("stem", new Sequential(layers[..StemLength]))];
        int next = StemLength;
        for (int stage = 0; stage < blocks.Length; stage++) {
            parts.Add(($"stage{stage + 1}", new Sequential(layers[next..(next + blocks[stage])])));
            next += blocks[stage];
        }
        parts.Add(("pool", layers[^2]));
        if (head) {
            parts.Add(("head", layers[^1]));
        }
        Sequential model = Sequential.Named([.. parts]);
        model.Build(Tensor.Zeros(1, 3, 32, 32));
        WeightMap.Load(path, model, WeightMap.Rules(
            ("num_batches_tracked", null), (head ? "^$" : "^fc\\.", null),
            ("^conv1\\.", "stem.0."), ("^bn1\\.", "stem.1."), ("^layer", "stage"), ("^fc\\.", "head."),
            ("\\.conv1\\.", ".first.0."), ("\\.bn1\\.", ".first.1."), ("\\.conv2\\.", ".second.0."), ("\\.bn2\\.", ".second.1."), ("\\.conv3\\.", ".third.0."), ("\\.bn3\\.", ".third.1."), ("\\.downsample\\.", ".shortcut."),
            ("(stem|first|second|third|shortcut)\\.1\\.weight$", "$1.1.scale"), ("(stem|first|second|third|shortcut)\\.1\\.bias$", "$1.1.shift"),
            ("running_mean$", "runningMean"), ("running_var$", "runningVariance"), ("weight$", "weights")));
        return model;
    }

    static Sequential EfficientNet(bool head, string path) {
        (int Count, int Filters, int Expansion, int KernelSize, int Stride)[] stages = [(1, 16, 1, 3, 1), (2, 24, 6, 3, 2), (2, 40, 6, 5, 2), (3, 80, 6, 3, 2), (3, 112, 6, 5, 1), (4, 192, 6, 5, 2), (1, 320, 6, 3, 1)];
        const int StemSize = 32, FinalSize = 1280;
        List<(string Name, Module Layer)> parts = [("stem", ConvNorm(StemSize, 3, 2, new Silu()))];
        int channels = StemSize;
        foreach ((int stage, (int count, int filters, int expansion, int kernelSize, int stride)) in stages.Index()) {
            List<Module> blocks = [];
            for (int block = 0; block < count; block++) {
                blocks.Add(new InvertedResidual(filters, channels * expansion, kernelSize, block is 0 ? stride : 1, channels / 4));
                channels = filters;
            }
            parts.Add(($"stage{stage + 1}", new Sequential([.. blocks])));
        }
        parts.AddRange([("final", ConvNorm(FinalSize, 1, 1, new Silu())), ("pool", new GlobalAvgPool())]);
        return Fill(parts, head, 32, Safetensors.Load(path).Tensors, path, "classifier", [("^conv_head\\.", "final.0."), ("^bn2\\.", "final.1."), .. InvertedNames]);
    }

    static Sequential MobileNet(bool head, string path) {
        // Kernel size, channels in between, output channels, squeezed size and stride of each block.
        (int KernelSize, int Hidden, int Filters, int Squeezed, int Stride)[][] stages = [
            [(3, 16, 16, 0, 1)], [(3, 64, 24, 0, 2), (3, 72, 24, 0, 1)], [(5, 72, 40, 24, 2), (5, 120, 40, 32, 1), (5, 120, 40, 32, 1)],
            [(3, 240, 80, 0, 2), (3, 200, 80, 0, 1), (3, 184, 80, 0, 1), (3, 184, 80, 0, 1)], [(3, 480, 112, 120, 1), (3, 672, 112, 168, 1)], [(5, 672, 160, 168, 2), (5, 960, 160, 240, 1), (5, 960, 160, 240, 1)]
        ];
        const int StagesWithRelu = 3;
        List<(string Name, Module Layer)> parts = [("stem", ConvNorm(16, 3, 2, new HardSwish()))];
        foreach ((int stage, (int KernelSize, int Hidden, int Filters, int Squeezed, int Stride)[] blocks) in stages.Index()) {
            parts.Add(($"stage{stage + 1}", new Sequential([.. blocks.Select(block => new InvertedResidual(block.Filters, block.Hidden, block.KernelSize, block.Stride, block.Squeezed,
                stage < StagesWithRelu ? Activations.Relu : Activations.HardSwish, Activations.Relu, Activations.HardSigmoid))])));
        }
        parts.AddRange([("final", ConvNorm(960, 1, 1, new HardSwish())), ("pool", new GlobalAvgPool()), ("neck", new Sequential(new Dense(1280), new HardSwish()))]);
        return Fill(parts, head, 32, Safetensors.Load(path).Tensors, path, "classifier", [("^conv_head\\.", "neck.0."), ("^blocks\\.6\\.0\\.conv\\.", "final.0."), ("^blocks\\.6\\.0\\.bn1\\.", "final.1."), .. InvertedNames]);
    }

    static Sequential ConvNext(bool head, string path) {
        List<(string Name, Module Layer)> parts = [("stem", new Sequential(new Conv2D(40, 4, stride: 4), new ChannelNorm()))];
        foreach ((int stage, int count) in ((int[]) [2, 2, 6, 2]).Index()) {
            Sequential blocks = new([.. Enumerable.Range(0, count).Select(_ => new ConvNextBlock())]);
            parts.Add(($"stage{stage + 1}", stage is 0 ? Sequential.Named(("blocks", blocks))
                : Sequential.Named(("shrink", new Sequential(new ChannelNorm(), new Conv2D(40 << stage, 2, stride: 2))), ("blocks", blocks))));
        }
        parts.AddRange([("pool", new GlobalAvgPool()), ("norm", new LayerNorm(1e-6f))]);
        return Fill(parts, head, 32, Safetensors.Load(path).Tensors, path, "head.fc", [
            .. StageNames("stages"), ("^head\\.norm\\.", "norm."), ("\\.downsample\\.", ".shrink."), ("\\.conv_dw\\.", ".depthwise."), ("\\.mlp\\.fc1\\.", ".widen."), ("\\.mlp\\.fc2\\.", ".narrow."), ("\\.gamma$", ".scale"),
            ("^stem\\.1\\.", "stem.1.norm."), ("\\.shrink\\.0\\.", ".shrink.0.norm."), ("norm\\.weight$", "norm.scale"), ("norm\\.bias$", "norm.shift")
        ]);
    }

    static Sequential Vit(bool head, int imageSize, string path) {
        const int PatchSize = 16, Features = 192, Heads = 3, LayersPerStage = 3, Stages = 4;
        const string Patches = "patch_embed.proj.weight", Positions = "pos_embed";
        if (imageSize < PatchSize || imageSize % PatchSize is not 0) {
            throw new ArgumentException($"The image size must be a multiple of {PatchSize}, not {imageSize}.", nameof(imageSize));
        }
        int side = imageSize / PatchSize;
        List<(string Name, Module Layer)> parts = [("stem", new Sequential(new PatchEmbedding(PatchSize, Features), new ClassToken(), new PositionalEmbedding(side * side + 1)))];
        for (int stage = 1; stage <= Stages; stage++) {
            parts.Add(($"stage{stage}", new Sequential([.. Enumerable.Range(0, LayersPerStage).Select(_ => new TransformerEncoderLayer(Features, Heads, attentionBias: true, epsilon: 1e-6f))])));
        }
        parts.AddRange([("norm", new LayerNorm(1e-6f)), ("pool", new TakeToken())]);

        Dictionary<string, Tensor> tensors = WeightMap.Split(Safetensors.Load(path).Tensors, "\\.qkv\\.(weight|bias)$", ".query.$1", ".key.$1", ".value.$1");
        if (tensors.TryGetValue(Patches, out Tensor? kernels)) {
            tensors[Patches] = kernels.Reshape(kernels.Size(0), -1);                    // stored as a convolution, with the numbers in the same order
        }
        if (tensors.TryGetValue(Positions, out Tensor? positions)) {
            tensors[Positions] = ResizePositions(positions, side);
        }
        return Fill(parts, head, imageSize, tensors, path, "head", [
            .. Enumerable.Range(0, Stages * LayersPerStage).Reverse().Select(layer => ($"^blocks\\.{layer}\\.", (string?) $"stage{layer / LayersPerStage + 1}.{layer % LayersPerStage}.")),
            ("^patch_embed\\.proj\\.", "stem.0.projection."), ("^cls_token$", "stem.1.token"), ("^pos_embed$", "stem.2.table"), ("\\.norm1\\.", ".attentionNorm."), ("\\.norm2\\.", ".feedForwardNorm."),
            ("\\.attn\\.(query|key|value)\\.", ".attention.$1_"), ("\\.attn\\.proj\\.", ".attention.output_"), ("_weight$", "Weights"), ("_bias$", "Bias"),
            ("\\.mlp\\.fc1\\.", ".feedForward.layers.0."), ("\\.mlp\\.fc2\\.", ".feedForward.layers.1."), ("([nN]orm)\\.weight$", "$1.scale"), ("([nN]orm)\\.bias$", "$1.shift")
        ], new NormalizeChannels([0.5f, 0.5f, 0.5f], [0.5f, 0.5f, 0.5f]));
    }

    /// <summary>Stretches or shrinks learned positions to another grid. The first one belongs to the class token and stays.</summary>
    internal static Tensor ResizePositions(Tensor positions, int side) {
        int features = positions.Size(-1), learned = (int) Math.Round(Math.Sqrt(positions.Size(1) - 1));
        if (learned == side) {
            return positions.Reshape(-1, features);
        }
        Tensor grid = positions.Slice(1, 1, positions.Size(1)).Reshape(1, learned, learned, features);
        grid = Resampling.Linear(Resampling.Linear(grid, 1, side), 2, side);
        return Tensor.Cat(0, positions.Slice(1, 0, 1).Reshape(1, features), grid.Reshape(-1, features));
    }

    static Sequential ConvNorm(int filters, int kernelSize, int stride, Module activation) => new(new Conv2D(filters, kernelSize, stride, kernelSize / 2, useBias: false), new BatchNorm(), activation);

    /// <summary>The file counts stages from 0, and we count from 1.</summary>
    static IEnumerable<(string, string?)> StageNames(string foreign) => Enumerable.Range(0, 7).Select(stage => ($"^{foreign}\\.{stage}\\.", (string?) $"stage{stage + 1}."));

    /// <summary>timm's names inside EfficientNet and MobileNet. The first block does not widen, so its parts are numbered differently.</summary>
    static IEnumerable<(string, string?)> InvertedNames => [
        ("^conv_stem\\.", "stem.0."), ("^bn1\\.", "stem.1."),
        ("^blocks\\.0\\.0\\.conv_dw\\.", "stage1.0.depthwise.0."), ("^blocks\\.0\\.0\\.bn1\\.", "stage1.0.depthwise.1."), ("^blocks\\.0\\.0\\.conv_pw\\.", "stage1.0.project.0."), ("^blocks\\.0\\.0\\.bn2\\.", "stage1.0.project.1."),
        .. StageNames("blocks"), ("\\.conv_pw\\.", ".expand.0."), ("\\.bn1\\.", ".expand.1."), ("\\.conv_dw\\.", ".depthwise.0."), ("\\.bn2\\.", ".depthwise.1."), ("\\.conv_pwl\\.", ".project.0."), ("\\.bn3\\.", ".project.1."),
        ("\\.se\\.conv_reduce\\.", ".reduce."), ("\\.se\\.conv_expand\\.", ".restore."), ("(stem|expand|depthwise|project|final)\\.1\\.weight$", "$1.1.scale"), ("(stem|expand|depthwise|project|final)\\.1\\.bias$", "$1.1.shift")
    ];

    /// <summary>Adds colors and head, and fills the network with weights.</summary>
    static Sequential Fill(List<(string Name, Module Layer)> parts, bool head, int imageSize, IReadOnlyDictionary<string, Tensor> tensors, string path, string headName, IEnumerable<(string, string?)> names, Module? colors = null) {
        const int ClassCount = 1000;
        Sequential model = Sequential.Named([("colors", colors ?? ImageNetColors()), .. parts, .. head ? ((string, Module)[]) [("head", new Dense(ClassCount))] : []]);
        model.Build(Tensor.Zeros(1, 3, imageSize, imageSize));
        string foreignHead = $"^{headName.Replace(".", "\\.")}\\.";
        WeightMap.Load(tensors, model, WeightMap.Rules([
            ("num_batches_tracked", null), head ? (foreignHead, "head.") : (foreignHead, null), .. names,
            ("running_mean$", "runningMean"), ("running_var$", "runningVariance"), ("\\.weight$", ".weights")
        ]), path, outputsFirst: true);
        return model;
    }

    /// <summary>The networks were trained on colors shifted and scaled like this. As a layer, it cannot be forgotten.</summary>
    static NormalizeChannels ImageNetColors() => new([0.485f, 0.456f, 0.406f], [0.229f, 0.224f, 0.225f]);
}
