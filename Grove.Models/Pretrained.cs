using Grove.Core;
using Grove.IO;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Networks that have already learned from 1.3 million photos (ImageNet). They use the network only when asked to download.</summary>
/// <remarks>The parts are called colors, stem, stage1 to stage4, pool and head. Use them with <see cref="Sequential.Until"/> and <see cref="Sequential.FreezeUntil"/>.
/// Give them color images with values from 0 to 1. Around 224 by 224 pixels works best, and 32 is the smallest size.</remarks>
public static class Pretrained {
    const string TorchvisionAddress = "https://huggingface.co/timm/resnet{0}.tv_in1k/resolve/main/model.safetensors";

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

    /// <summary>Names of the 1000 kinds of objects, in the order of the head's scores.</summary>
    /// <param name="folder">Where the list is kept, or null for the usual place.</param>
    /// <param name="download">Fetch the list if it is missing (10 KB).</param>
    /// <returns>The names.</returns>
    public static string[] ImageNetClasses(string? folder = null, bool download = false)
        => File.ReadAllLines(Download.Fetch(folder ?? Download.DefaultFolder("models"), "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt",
                                            "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5", download));

    static string Fetch(int layers, string checksum, string? folder, bool download)
        => Download.Fetch(folder ?? Download.DefaultFolder("models"), string.Format(TorchvisionAddress, layers), checksum, download, $"resnet{layers}.safetensors");

    /// <summary>Builds the network and fills it from a file with torchvision's names.</summary>
    internal static Sequential ResNet(int[] blocks, bool head, string path, int filters = 64, int classCount = 1000) {
        // The network was trained on colors shifted and scaled like this. As a layer, it cannot be forgotten.
        Tensor mean = Tensor.FromArray([0.485f, 0.456f, 0.406f], 3, 1, 1), deviation = Tensor.FromArray([0.229f, 0.224f, 0.225f], 3, 1, 1);
        Sequential plain = Networks.ResNet(classCount, blocks, filters, smallImages: false);
        Module[] layers = [.. plain.Children.Select(child => child.Value)];
        const int StemLength = 4;
        List<(string Name, Module Layer)> parts = [("colors", new Lambda(input => (input - mean) / deviation)), ("stem", new Sequential(layers[..StemLength]))];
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
            ("\\.conv1\\.", ".first.0."), ("\\.bn1\\.", ".first.1."), ("\\.conv2\\.", ".second.0."), ("\\.bn2\\.", ".second.1."), ("\\.downsample\\.", ".shortcut."),
            ("(stem|first|second|shortcut)\\.1\\.weight$", "$1.1.scale"), ("(stem|first|second|shortcut)\\.1\\.bias$", "$1.1.shift"),
            ("running_mean$", "runningMean"), ("running_var$", "runningVariance"), ("weight$", "weights")));
        return model;
    }
}
