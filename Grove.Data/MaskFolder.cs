using System.Globalization;
using Grove.Core;

namespace Grove.Data;

/// <summary>How the pixels of a mask image name their class.</summary>
public enum MaskKind {
    /// <summary>The number of each pixel is its class: gray value 2 means class 2. Files with a palette count too.</summary>
    ClassNumbers,

    /// <summary>0 is background, and every object has a number of its own. All objects become class 1.</summary>
    ObjectNumbers,

    /// <summary>Every class has a color.</summary>
    Colors
}

/// <summary>Photos and mask images that belong together by name. The input of each sample is the photo, and the target holds one class per pixel, [height, width].</summary>
/// <remarks>
/// <para>Use it for segmentation, where every pixel gets a class. Train a <c>UNet</c> on it.</para>
/// <para>Use <see cref="TransformExtensions.OnMask"/> to resize and augment, so that the mask moves along. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="MaskFolder" /></example>
public sealed class MaskFolder : IDataset<Sample>, IVersioned {
    /// <summary>Marks pixels that no loss and no metric looks at.</summary>
    public const int Ignored = -100;

    private readonly (string Image, string Mask)[] files;
    private readonly int channels;
    private readonly MaskKind kind;
    private readonly int? ignoredNumber;
    private readonly Dictionary<int, int> classOfColor = [];

    /// <summary>Finds the pairs. The files are read when they are used.</summary>
    /// <param name="images">Folder with the photos. It may have folders inside.</param>
    /// <param name="masks">Folder with the masks, arranged in the same way.</param>
    /// <param name="kind">What the pixels of a mask mean.</param>
    /// <param name="maskEnding">What the name of a mask has more than that of its photo, such as "_mask" for street.jpg and street_mask.png.</param>
    /// <param name="colors">For <see cref="MaskKind.Colors"/>: the color of each class, in order.</param>
    /// <param name="ignoredNumber">For <see cref="MaskKind.ClassNumbers"/>: pixels with this number do not count, or null. Many datasets use 255 for unclear edges.</param>
    /// <param name="channels">1 for gray photos, 3 for color.</param>
    public MaskFolder(string images, string masks, MaskKind kind = MaskKind.ClassNumbers, string maskEnding = "", IReadOnlyList<(byte Red, byte Green, byte Blue)>? colors = null, int? ignoredNumber = 255, int channels = 3) {
        if (colors is null == kind is MaskKind.Colors) {
            throw new ArgumentException("Give a list of colors for masks in color, and only for those.", nameof(colors));
        }
        foreach ((int index, (byte red, byte green, byte blue)) in (colors ?? []).Index()) {
            classOfColor.Add(red << 16 | green << 8 | blue, index);
        }
        this.kind = kind;
        this.ignoredNumber = ignoredNumber;
        this.channels = channels;
        Dictionary<string, string> found = Find(images), foundMasks = Find(masks);
        files = [.. found.Where(entry => foundMasks.ContainsKey(entry.Key + maskEnding)).Select(entry => (entry.Value, foundMasks[entry.Key + maskEnding])).OrderBy(pair => pair.Value, StringComparer.Ordinal)];
        Skipped = [.. found.Where(entry => !foundMasks.ContainsKey(entry.Key + maskEnding)).Select(entry => entry.Value)];
        if (files.Length is 0) {
            throw new ArgumentException($"No photo in {images} ({found.Count} images) has a mask in {masks} ({foundMasks.Count} images). The names must be the same, apart from the file ending and maskEnding.", nameof(masks));
        }
    }

    /// <summary>Photos without a mask. They are not used.</summary>
    public IReadOnlyList<string> Skipped { get; }

    /// <inheritdoc/>
    public int Count => files.Length;

    /// <inheritdoc/>
    public Sample this[int index] {
        get {
            (string image, string mask) = files[index];
            Tensor photo = ImageFile.Read(image, channels), classes = ReadMask(mask);
            return photo.Size(1) == classes.Size(0) && photo.Size(2) == classes.Size(1) ? new Sample(photo, classes)
                : throw new InvalidDataException($"{image} has {photo.Size(2)} by {photo.Size(1)} pixels, but its mask {mask} has {classes.Size(1)} by {classes.Size(0)}.");
        }
    }

    /// <inheritdoc/>
    public string Version => $"masks|{channels}|{kind}|{ignoredNumber}|{string.Join(',', classOfColor)}|" + string.Join('|', files.SelectMany(pair => new[] { pair.Image, pair.Mask }).Select(path => {
        FileInfo info = new(path);
        return $"{path}:{info.Length}:{info.LastWriteTimeUtc.Ticks}";
    }));

    static Dictionary<string, string> Find(string folder) {
        Dictionary<string, string> found = new(StringComparer.OrdinalIgnoreCase);
        foreach (string path in Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories).Where(path => ImageFile.Extensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase))) {
            string name = Path.ChangeExtension(Path.GetRelativePath(folder, path), null);
            if (!found.TryAdd(name, path)) {
                throw new ArgumentException($"{found[name]} and {path} differ only in their file ending.", nameof(folder));
            }
        }
        return found;
    }

    private Tensor ReadMask(string path) {
        if (kind is not MaskKind.Colors) {
            Tensor numbers = ImageFile.ReadNumbers(path);
            float[] values = numbers.ToArray();
            for (int i = 0; i < values.Length; i++) {
                values[i] = kind is MaskKind.ObjectNumbers ? Math.Min(values[i], 1) : values[i] == ignoredNumber ? Ignored : values[i];
            }
            return Tensor.FromArray(values, numbers.Shape);
        }
        Tensor image = ImageFile.Read(path, 3);
        float[] colors = image.ToArray(), classes = new float[colors.Length / 3];
        for (int i = 0; i < classes.Length; i++) {
            int red = ToByte(colors[i]), green = ToByte(colors[classes.Length + i]), blue = ToByte(colors[2 * classes.Length + i]);
            classes[i] = classOfColor.TryGetValue(red << 16 | green << 8 | blue, out int index) ? index
                : throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"{path} has the color ({red}, {green}, {blue}) at column {i % image.Size(2)}, row {i / image.Size(2)}, which is not in the list. JPEG files and smoothed edges blur the colors, so masks need to be PNG files without smoothing."));
        }
        return Tensor.FromArray(classes, image.Size(1), image.Size(2));

        static int ToByte(float value) => (int) MathF.Round(value * 255);
    }
}
