using System.Buffers.Binary;
using System.IO.Compression;
using Grove.Core;

namespace Grove.Data;

/// <summary>Reads JPEG, PNG, WebP, GIF, BMP, TIFF, Netpbm, QOI and TGA files and writes PNG files. Images are [channels, height, width] with values from 0 to 1.</summary>
/// <remarks>Use it for single images, for example to classify one photo. For a folder of training images, use <see cref="ImageFolder"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="ImageFile" /></example>
public static class ImageFile {
    /// <summary>File endings that can be read. Only folders look at the ending. A single file is recognised from its content.</summary>
    public static readonly string[] Extensions = [.. ImageFormat.All.SelectMany(format => format.Endings)];

    private static long mostPixels = 200_000_000;

    /// <summary>Images with more pixels than this are refused, because a small damaged or harmful file can claim to be huge and fill the memory. For animations, all chosen frames count together. Set it higher to read larger images from a source you trust.</summary>
    public static long MostPixels {
        get => mostPixels;
        set => mostPixels = value > 0 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "At least one pixel must be allowed.");
    }

    /// <summary>Reads an image file.</summary>
    /// <param name="path">A JPEG, PNG, WebP, GIF, BMP, TIFF, Netpbm, QOI or TGA file. Photos are turned the way the camera was held. Of an animation, this is the first picture.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null to keep what the file has. TIFF files can have any number of channels, such as infrared.</param>
    /// <param name="shortSide">For images that will be made smaller anyway: large JPEG files may be read at 1/2, 1/4 or 1/8 of their size, which is much faster. The shorter side keeps at least this many pixels.</param>
    /// <param name="page">Page of a TIFF file, from 0. Smaller copies of an image in the same file do not count as pages.</param>
    /// <returns>The image. Floats, as in some TIFF and in PFM files, stay as they are, so they can be outside 0 to 1. Signed numbers run from -1 to 1.</returns>
    public static Tensor Read(string path, int? channels = null, int? shortSide = null, int page = 0) => WithPath(path, file => Decode(file, channels, shortSide, page));

    /// <summary>Reads all pages of a TIFF file, such as the layers of a scan. Any other image gives one page.</summary>
    /// <param name="path">An image file. All pages must have the same size. Read others one by one with <see cref="Read"/>.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null to keep what the file has.</param>
    /// <returns>The pages, [pages, channels, height, width].</returns>
    public static Tensor ReadPages(string path, int? channels = null) => WithPath(path, file => DecodePages(file, channels));

    /// <summary>Reads the plain numbers in a PNG, GIF, BMP or TIFF file, as masks use them. Gray values are not scaled, and for files with a palette these are the numbers of the colors.</summary>
    /// <param name="path">A file in gray or with a palette. GIF and BMP files always have a palette.</param>
    /// <returns>Whole numbers shaped [height, width].</returns>
    public static Tensor ReadNumbers(string path) => WithPath(path, file => {
        Pixels pixels = Guard(() => (ImageFormat.Of(file).ReadNumbers ?? throw new InvalidDataException($"Only {ImageFormat.NamesWithNumbers} files keep exact numbers."))(file));
        return Tensor.FromArray(pixels.Values, pixels.Height, pixels.Width);
    });

    /// <summary>Reads the pictures of an animated GIF, PNG or WebP file. Any other image gives an animation with one picture.</summary>
    /// <param name="path">An image file.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null for 3, or 4 if any pixel is see-through. With 1 and 3, parts where nothing was drawn are black.</param>
    /// <param name="start">First picture to read.</param>
    /// <param name="count">Most pictures to read, or null for all. Long animations need much memory, see <see cref="MostPixels"/>.</param>
    /// <param name="every">2 reads every second picture, 3 every third, and so on.</param>
    /// <returns>The pictures and how long each one is shown.</returns>
    public static Animation ReadAnimation(string path, int? channels = null, int start = 0, int? count = null, int every = 1)
        => WithPath(path, file => DecodeAnimation(file, channels, start, count, every));

    /// <summary>Reads an image from memory.</summary>
    /// <param name="file">Contents of an image file.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null to keep what the file has.</param>
    /// <param name="shortSide">Allows reading large JPEG files at reduced size, as in <see cref="Read"/>.</param>
    /// <param name="page">Page of a TIFF file, from 0.</param>
    /// <returns>The image.</returns>
    public static Tensor Decode(byte[] file, int? channels = null, int? shortSide = null, int page = 0) {
        if (shortSide is < 1) {
            throw new ArgumentOutOfRangeException(nameof(shortSide), shortSide, "The shorter side needs at least one pixel.");
        }
        ArgumentOutOfRangeException.ThrowIfNegative(page);
        CheckChannels(channels);
        return ToTensor(Guard(() => {
            ImageFormat format = ImageFormat.Of(file);
            return page is 0 ? format.Read(file, shortSide) : format.ReadPage is not null ? format.ReadPage(file, page) : throw new InvalidDataException($"{format.Name} files have no pages.");
        }), channels);
    }

    /// <summary>Reads all pages of a TIFF file from memory, as <see cref="ReadPages"/>.</summary>
    /// <param name="file">Contents of an image file.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null to keep what the file has.</param>
    /// <returns>The pages, [pages, channels, height, width].</returns>
    public static Tensor DecodePages(byte[] file, int? channels = null) {
        CheckChannels(channels);
        return Guard(() => {
            ImageFormat format = ImageFormat.Of(file);
            Tensor[] pages = [.. (format.ReadPages is not null ? format.ReadPages(file) : [format.Read(file, null)]).Select(page => ToTensor(page, channels))];
            return pages.All(page => page.Size(0) == pages[0].Size(0)) ? Tensor.Stack(0, pages)
                : throw new InvalidDataException("The pages have different numbers of channels. Say how many you want with channels.");
        });
    }

    /// <summary>Reads an animation from memory, as <see cref="ReadAnimation"/>.</summary>
    /// <param name="file">Contents of an image file.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null for 3, or 4 if any pixel is see-through.</param>
    /// <param name="start">First picture to read.</param>
    /// <param name="count">Most pictures to read, or null for all.</param>
    /// <param name="every">2 reads every second picture, 3 every third, and so on.</param>
    /// <returns>The pictures and how long each one is shown.</returns>
    public static Animation DecodeAnimation(byte[] file, int? channels = null, int start = 0, int? count = null, int every = 1) {
        ArgumentOutOfRangeException.ThrowIfNegative(start);
        ArgumentOutOfRangeException.ThrowIfLessThan(every, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(count ?? 1, 1, nameof(count));
        CheckChannels(channels);
        FrameChoice choice = new(start, count, every);
        return Guard(() => {
            ImageFormat format = ImageFormat.Of(file);
            return format.ReadAnimation is not null ? format.ReadAnimation(file, choice, channels) : Still(format.Read(file, null), choice, channels);
        });
    }

    /// <summary>An animation of one picture.</summary>
    internal static Animation Still(Pixels pixels, FrameChoice choice, int? channels)
        => choice.Start is 0 ? new Animation(ToTensor(pixels, channels).Unsqueeze(0), [0], 1, 1) : throw new InvalidDataException("This is a single picture, not an animation.");

    static void CheckChannels(int? channels) {
        if (channels is not (null or 1 or 3 or 4)) {
            throw new ArgumentOutOfRangeException(nameof(channels), channels, "Use 1, 3 or 4 channels.");
        }
    }

    /// <summary>Refuses sizes that are impossible or too large. Every format calls it before it takes memory for the pixels.</summary>
    internal static void CheckSize(long width, long height) {
        if (width <= 0 || height <= 0) {
            throw new InvalidDataException("The image file is damaged: it has no width or no height.");
        }
        if (height > MostPixels / width) {
            throw new InvalidDataException($"The image says that it has {width} by {height} pixels, more than ImageFile.MostPixels allows ({MostPixels}). If you trust the file, set the limit higher.");
        }
    }

    /// <summary>Names the file in errors about its content.</summary>
    static T WithPath<T>(string path, Func<byte[], T> read) {
        try {
            return read(File.ReadAllBytes(path));
        } catch (Exception error) when (error is InvalidDataException or NotSupportedException) {
            throw new InvalidDataException($"{path}: {error.Message}", error);
        }
    }

    /// <summary>Damaged files lead decoders to places that do not exist. This turns such errors into a clear one.</summary>
    static T Guard<T>(Func<T> read) {
        try {
            return read();
        } catch (Exception error) when (error is ArgumentException or IndexOutOfRangeException or EndOfStreamException or OverflowException) {
            throw new InvalidDataException("The image file is damaged.", error);
        }
    }

    /// <summary>Writes a PNG file with 8 bits per channel.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="image">Image shaped [channels, height, width] with 1, 3 or 4 channels. Values outside 0..1 are cut off.</param>
    public static void WritePng(string path, Tensor image) => File.WriteAllBytes(path, EncodePng(image));

    /// <summary>Turns an image into the contents of a PNG file.</summary>
    /// <param name="image">Image shaped [channels, height, width] with 1, 3 or 4 channels.</param>
    /// <returns>The file contents.</returns>
    public static byte[] EncodePng(Tensor image) {
        if (image.Rank is not 3 || image.Size(0) is not (1 or 3 or 4)) {
            throw new ArgumentException("Expected [channels, height, width] with 1, 3 or 4 channels.", nameof(image));
        }
        int channels = image.Size(0), height = image.Size(1), width = image.Size(2);
        float[] values = image.ToArray();
        byte[] rows = new byte[height * (1 + width * channels)];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                for (int channel = 0; channel < channels; channel++) {
                    float value = Math.Clamp(values[(channel * height + y) * width + x], 0, 1);
                    rows[y * (1 + width * channels) + 1 + x * channels + channel] = (byte) MathF.Round(value * 255);
                }
            }
        }
        using MemoryStream packed = new();
        using (ZLibStream compressor = new(packed, CompressionLevel.Optimal, leaveOpen: true)) {
            compressor.Write(rows);
        }
        byte[] header = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(header, width);
        BinaryPrimitives.WriteInt32BigEndian(header.AsSpan(4), height);
        header[8] = 8;
        header[9] = (byte) (channels is 1 ? 0 : channels is 3 ? 2 : 6);
        using MemoryStream file = new();
        file.Write(PngDecoder.Signature);
        WriteChunk(file, "IHDR"u8, header);
        WriteChunk(file, "IDAT"u8, packed.ToArray());
        WriteChunk(file, "IEND"u8, []);
        return file.ToArray();
    }

    /// <summary>Brightness of a color as the eye sees it.</summary>
    internal static float Gray(float red, float green, float blue) => 0.299f * red + 0.587f * green + 0.114f * blue;

    /// <summary>Turns pixels into [channels, height, width], with another number of channels if wanted.</summary>
    static Tensor ToTensor(Pixels pixels, int? wanted) {
        int channels = wanted ?? pixels.Channels, old = pixels.Channels, area = pixels.Height * pixels.Width;
        float[] values = pixels.Values, output = new float[checked(channels * area)];
        if (channels is 1 && old >= 3) {
            for (int i = 0, source = 0; i < area; i++, source += old) {
                output[i] = Gray(values[source], values[source + 1], values[source + 2]);
            }
        } else {
            for (int channel = 0; channel < channels; channel++) {
                Span<float> target = output.AsSpan(channel * area, area);
                if (channel is 3 && old < 4) {
                    // There is no opacity, so everything is solid.
                    target.Fill(1);
                    continue;
                }
                for (int i = 0, source = old < 3 && old < channels ? 0 : channel; i < target.Length; i++, source += old) {
                    target[i] = values[source];
                }
            }
        }
        return Tensor.FromArray(output, channels, pixels.Height, pixels.Width);
    }

    static void WriteChunk(Stream file, ReadOnlySpan<byte> type, ReadOnlySpan<byte> content) {
        Span<byte> number = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(number, content.Length);
        file.Write(number);
        byte[] body = [.. type, .. content];
        file.Write(body);
        BinaryPrimitives.WriteUInt32BigEndian(number, PngDecoder.Crc(body));
        file.Write(number);
    }
}

/// <summary>Images sorted into folders by class. The folder names are the class names.</summary>
/// <remarks>Use it if every image belongs to one class. For one class per pixel, use <see cref="MaskFolder"/>, and for boxes around objects <see cref="DetectionDataset"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="ImageFolder" /></example>
public sealed class ImageFolder : IDataset<Sample>, IVersioned {
    static readonly string[] OtherFormats = [".heic", ".heif", ".avif", ".jp2", ".jxl", ".ico", ".svg"];

    private readonly (string Path, int Class)[] files;
    private readonly int channels;
    private readonly int? shortSide;

    /// <summary>Finds the images. They are read when they are used.</summary>
    /// <param name="folder">Folder that holds the class folders. They may have folders inside.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity.</param>
    /// <param name="classOf">Gets the path of an image inside the folder, such as "animals/cats/1.png", and returns its class, or null to leave it out.
    /// Use <see cref="TopFolder"/>, <see cref="LastFolder"/>, <see cref="FolderPath"/> or your own function. Null means <see cref="TopFolder"/>.</param>
    /// <param name="classes">Known class names in the wanted order, or null to collect them. Pass the classes of the training images when validation images have their own folder.</param>
    /// <param name="shortSide">Allows reading large JPEG files at reduced size, as in <see cref="ImageFile.Read"/>. Pass at least the size that the transforms start from.</param>
    public ImageFolder(string folder, int channels = 3, Func<string, string?>? classOf = null, IReadOnlyList<string>? classes = null, int? shortSide = null) {
        this.channels = channels;
        this.shortSide = shortSide;
        (files, Classes, Skipped) = ClassFiles.Find(folder, ImageFile.Extensions, OtherFormats, $"{ImageFormat.Names} files", classOf, classes);
    }

    /// <summary>Class names. A target of 2 means the third name.</summary>
    public string[] Classes { get; }

    /// <summary>Images that are not used, because Grove cannot read their format or they have no class. Worth a look before training.</summary>
    public IReadOnlyList<string> Skipped { get; }

    /// <summary>Class of each image, for samplers.</summary>
    public int[] Labels => Array.ConvertAll(files, file => file.Class);

    /// <inheritdoc/>
    public int Count => files.Length;

    /// <inheritdoc/>
    public Sample this[int index] => new(ImageFile.Read(files[index].Path, channels, shortSide), Tensor.Full(files[index].Class));

    /// <inheritdoc/>
    public string Version => $"{channels}|{shortSide}|" + string.Join('|', files.Select(file => {
        FileInfo info = new(file.Path);
        return $"{file.Path}:{file.Class}:{info.Length}:{info.LastWriteTimeUtc.Ticks}";
    }));

    /// <summary>Uses the outermost folder: "animals/cats/1.png" is "animals".</summary>
    /// <param name="path">Path of an image, with / between the folders.</param>
    /// <returns>The class, or null for images outside any folder.</returns>
    public static string? TopFolder(string path) => path.Contains('/') ? path[..path.IndexOf('/')] : null;

    /// <summary>Uses the innermost folder: "animals/cats/1.png" is "cats". Folders with the same name become one class.</summary>
    /// <param name="path">Path of an image, with / between the folders.</param>
    /// <returns>The class, or null for images outside any folder.</returns>
    public static string? LastFolder(string path) => path.Split('/') is [.., string folder, _] ? folder : null;

    /// <summary>Uses all folders: "animals/cats/1.png" is "animals/cats".</summary>
    /// <param name="path">Path of an image, with / between the folders.</param>
    /// <returns>The class, or null for images outside any folder.</returns>
    public static string? FolderPath(string path) => path.Contains('/') ? path[..path.LastIndexOf('/')] : null;
}
