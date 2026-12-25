using System.IO.Compression;

namespace Grove.Data.Tests;

/// <summary>Tests for photos with masks.</summary>
public sealed class MaskTests : IDisposable {
    private readonly TemporaryFolder folder = new();

    /// <inheritdoc/>
    public void Dispose() => folder.Dispose();

    private string At(string name) {
        string path = folder.File(name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        return path;
    }

    /// <summary>A PNG file with 8 bits per pixel that holds exactly these numbers, in gray or with a palette.</summary>
    private static byte[] Png(byte[] numbers, int height, int width, bool palette) {
        byte[] file = ImageFile.EncodePng(Tensor.FromArray([.. numbers.Select(value => value / 255f)], 1, height, width));
        if (!palette) {
            return file;
        }
        file[25] = 3;                                                    // color type in the header
        byte[] colors = [.. Enumerable.Range(0, 256 * 3).Select(i => (byte) (i * 7))];
        return [.. file[..29], .. Crc(file[12..29]), .. BitConverter.GetBytes(colors.Length).Reverse(), .. "PLTE"u8, .. colors, .. Crc([.. "PLTE"u8, .. colors]), .. file[33..]];

        static byte[] Crc(byte[] bytes) {
            uint crc = uint.MaxValue;
            foreach (byte value in bytes) {
                crc ^= value;
                for (int bit = 0; bit < 8; bit++) {
                    crc = (crc & 1) is 0 ? crc >> 1 : (crc >> 1) ^ 0xEDB88320;
                }
            }
            return [.. BitConverter.GetBytes(~crc).Reverse()];
        }
    }

    /// <summary>Numbers are read as they are, and each kind of mask turns them into classes.</summary>
    [Fact]
    public void ReadsEveryKind() {
        Tensor photo = Tensor.Rand(3, 2, 3);
        foreach (string name in new[] { "a", "deep/b", "lonely" }) {
            ImageFile.WritePng(At($"photos/{name}.png"), photo);
        }
        File.WriteAllBytes(At("masks/a_mask.png"), Png([0, 1, 2, 255, 1, 0], 2, 3, palette: false));
        File.WriteAllBytes(At("masks/deep/b_mask.png"), Png([3, 0, 0, 0, 0, 7], 2, 3, palette: true));
        Assert.Equal([3, 0, 0, 0, 0, 7], ImageFile.ReadNumbers(At("masks/deep/b_mask.png")).ToArray());

        MaskFolder numbers = new(folder.File("photos"), folder.File("masks"), maskEnding: "_mask");
        Assert.Equal(2, numbers.Count);
        Assert.Equal([Path.GetFullPath(At("photos/lonely.png"))], numbers.Skipped.Select(Path.GetFullPath));
        Assert.Equal([3, 2, 3], numbers[0].Input.Shape);
        Assert.Equal([0, 1, 2, MaskFolder.Ignored, 1, 0], numbers[0].Target.ToArray());
        Assert.Equal([2, 3], numbers[0].Target.Shape);
        Assert.Equal([1, 0, 0, 0, 0, 1], new MaskFolder(folder.File("photos"), folder.File("masks"), MaskKind.ObjectNumbers, "_mask")[1].Target.ToArray());
        Assert.NotEqual(numbers.Version, new MaskFolder(folder.File("photos"), folder.File("masks"), MaskKind.ObjectNumbers, "_mask").Version);
        Assert.Contains("maskEnding", Assert.Throws<ArgumentException>(() => new MaskFolder(folder.File("photos"), folder.File("masks"))).Message);
        Assert.Throws<ArgumentException>(() => new MaskFolder(folder.File("photos"), folder.File("masks"), MaskKind.Colors, "_mask"));

        ImageFile.WritePng(At("colors/a.png"), Check.Of([1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], 3, 2, 3));
        MaskFolder colors = new(folder.File("photos"), folder.File("colors"), MaskKind.Colors, colors: [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]);
        Assert.Equal([1, 3, 1, 0, 2, 1], colors[0].Target.ToArray());
        MaskFolder unknown = new(folder.File("photos"), folder.File("colors"), MaskKind.Colors, colors: [(0, 0, 0), (255, 0, 0)]);
        Assert.Contains("(0, 0, 255) at column 1, row 0", Assert.Throws<InvalidDataException>(() => unknown[0]).Message);
        Assert.Throws<InvalidDataException>(() => ImageFile.ReadNumbers(At("colors/a.png")));

        ImageFile.WritePng(At("wrong/a.png"), Tensor.Zeros(1, 3, 3));
        Assert.Contains("its mask", Assert.Throws<InvalidDataException>(() => new MaskFolder(folder.File("photos"), folder.File("wrong"))[0]).Message);
    }

    /// <summary>A mask moves with its photo, stays exact, and survives a packed file.</summary>
    [Fact]
    public void MasksFollowThePhoto() {
        byte[] numbers = [.. Enumerable.Range(0, 80).Select(i => (byte) (i % 10 < 4 ? 1 : i / 10 > 5 ? 2 : 0))];
        ImageFile.WritePng(At("photos/a.png"), Tensor.FromArray([.. numbers.Select(value => value / 2f)], 1, 8, 10));
        File.WriteAllBytes(At("masks/a.png"), Png(numbers, 8, 10, palette: false));
        MaskFolder photos = new(folder.File("photos"), folder.File("masks"), channels: 1);
        ITransform transform = new Compose(new RandomHorizontalFlip(1), new CenterCrop(6, 6), new ColorJitter(Brightness: 0));
        Sample changed = transform.OnMask()(photos[0], new Random(1));
        Assert.Equal([1, 6, 6], changed.Input.Shape);
        Assert.Equal([6, 6], changed.Target.Shape);
        Check.Close(changed.Target.ToArray(), [.. changed.Input.ToArray().Select(value => value * 2)], 0.02);

        using PackedDataset packed = PackedDataset.Create(At("m.pack"), photos, new Resize(4, 5).OnMask(), compact: true);
        Assert.Equal([4, 5], packed[0].Target.Shape);
        Assert.All(packed[0].Target.ToArray(), value => Assert.Contains(value, (float[]) [0, 1, 2]));
    }
}
