using System.Buffers.Binary;
using System.IO.Compression;
using Grove.Core;

namespace Grove.Data;

/// <summary>Reads JPEG, PNG and BMP files and writes PNG files. Images are [channels, height, width] with values from 0 to 1.</summary>
/// <remarks>Use it for single images, for example to classify one photo. For a folder of training images, use <see cref="ImageFolder"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="ImageFile" /></example>
public static class ImageFile {
    /// <summary>File endings that can be read.</summary>
    public static readonly string[] Extensions = [".jpg", ".jpeg", ".png", ".bmp"];

    static readonly byte[] PngSignature = [0x89, (byte) 'P', (byte) 'N', (byte) 'G', 0x0D, 0x0A, 0x1A, 0x0A];
    static readonly uint[] CrcTable = [.. Enumerable.Range(0, 256).Select(value => {
        uint crc = (uint) value;
        for (int bit = 0; bit < 8; bit++) {
            crc = (crc & 1) is 0 ? crc >> 1 : (crc >> 1) ^ 0xEDB88320;
        }
        return crc;
    })];

    /// <summary>Reads an image file.</summary>
    /// <param name="path">A JPEG, PNG or BMP file. JPEG photos are turned the way the camera was held.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null to keep what the file has.</param>
    /// <param name="shortSide">For images that will be made smaller anyway: large JPEG files may be read at 1/2, 1/4 or 1/8 of their size, which is much faster. The shorter side keeps at least this many pixels.</param>
    /// <returns>The image.</returns>
    public static Tensor Read(string path, int? channels = null, int? shortSide = null) {
        try {
            return Decode(File.ReadAllBytes(path), channels, shortSide);
        } catch (Exception error) when (error is InvalidDataException or NotSupportedException) {
            throw new InvalidDataException($"{path}: {error.Message}", error);
        }
    }

    /// <summary>Reads the plain numbers in a PNG file, as masks use them. Gray values are not scaled, and for files with a palette these are the numbers of the colors.</summary>
    /// <param name="path">A PNG file in gray or with a palette.</param>
    /// <returns>Whole numbers shaped [height, width].</returns>
    public static Tensor ReadNumbers(string path) {
        try {
            byte[] file = File.ReadAllBytes(path);
            Pixels pixels = file.AsSpan().StartsWith(PngSignature) ? DecodePng(file, asNumbers: true) : throw new InvalidDataException("Only PNG files keep exact numbers.");
            return Tensor.FromArray(pixels.Values, pixels.Height, pixels.Width);
        } catch (Exception error) when (error is InvalidDataException or NotSupportedException) {
            throw new InvalidDataException($"{path}: {error.Message}", error);
        } catch (Exception error) when (error is ArgumentException or IndexOutOfRangeException or EndOfStreamException or OverflowException) {
            throw new InvalidDataException($"{path}: The image file is damaged.", error);
        }
    }

    /// <summary>Reads an image from memory.</summary>
    /// <param name="file">Contents of a JPEG, PNG or BMP file.</param>
    /// <param name="channels">1 for gray, 3 for color, 4 for color with opacity, or null to keep what the file has.</param>
    /// <param name="shortSide">Allows reading large JPEG files at reduced size, as in <see cref="Read"/>.</param>
    /// <returns>The image.</returns>
    public static Tensor Decode(byte[] file, int? channels = null, int? shortSide = null) {
        if (shortSide is < 1) {
            throw new ArgumentOutOfRangeException(nameof(shortSide), shortSide, "The shorter side needs at least one pixel.");
        }
        Pixels pixels;
        try {
            pixels = file.AsSpan().StartsWith(PngSignature) ? DecodePng(file)
                   : file is [(byte) 'B', (byte) 'M', ..] ? DecodeBmp(file)
                   : file is [0xFF, 0xD8, ..] ? DecodeJpeg(file, shortSide)
                   : throw new InvalidDataException("This is not a JPEG, PNG or BMP file.");
        } catch (Exception error) when (error is ArgumentException or IndexOutOfRangeException or EndOfStreamException or OverflowException) {
            throw new InvalidDataException("The image file is damaged.", error);
        }
        return ToTensor(pixels, channels ?? pixels.Channels);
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
        file.Write(PngSignature);
        WriteChunk(file, "IHDR"u8, header);
        WriteChunk(file, "IDAT"u8, packed.ToArray());
        WriteChunk(file, "IEND"u8, []);
        return file.ToArray();
    }

    /// <summary>Decoded pixels, channel after channel for each pixel, from 0 to 1.</summary>
    readonly record struct Pixels(float[] Values, int Channels, int Height, int Width);

    static Tensor ToTensor(Pixels pixels, int channels) {
        if (channels is not (1 or 3 or 4)) {
            throw new ArgumentOutOfRangeException(nameof(channels), channels, "Use 1, 3 or 4 channels.");
        }
        int area = pixels.Height * pixels.Width, old = pixels.Channels;
        float[] output = new float[channels * area];
        for (int i = 0; i < area; i++) {
            ReadOnlySpan<float> pixel = pixels.Values.AsSpan(i * old, old);
            float red = pixel[0], green = old >= 3 ? pixel[1] : red, blue = old >= 3 ? pixel[2] : red;
            if (channels is 1) {
                output[i] = old >= 3 ? 0.299f * red + 0.587f * green + 0.114f * blue : red;
                continue;
            }
            output[i] = red;
            output[area + i] = green;
            output[2 * area + i] = blue;
            if (channels is 4) {
                output[3 * area + i] = old is 4 ? pixel[3] : 1;
            }
        }
        return Tensor.FromArray(output, channels, pixels.Height, pixels.Width);
    }

    static Pixels DecodeJpeg(byte[] file, int? shortSide) {
        (float[] values, int channels, int height, int width) = JpegDecoder.Decode(file, shortSide);
        return new Pixels(values, channels, height, width);
    }

    static Pixels DecodePng(byte[] file, bool asNumbers = false) {
        bool isInterlaced = false;
        int width = 0, height = 0, depth = 0, colorType = 0, position = PngSignature.Length;
        byte[] palette = [], opacity = [];
        using MemoryStream packed = new();
        while (true) {
            int length = BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(position));
            ReadOnlySpan<byte> type = file.AsSpan(position + 4, 4), content = file.AsSpan(position + 8, length);
            if (BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(position + 8 + length)) != Crc(file.AsSpan(position + 4, 4 + length))) {
                throw new InvalidDataException("The PNG file is damaged.");
            }
            position += 12 + length;
            if (type.SequenceEqual("IHDR"u8)) {
                width = BinaryPrimitives.ReadInt32BigEndian(content);
                height = BinaryPrimitives.ReadInt32BigEndian(content[4..]);
                depth = content[8];
                colorType = content[9];
                isInterlaced = content[12] is not 0;
            } else if (type.SequenceEqual("PLTE"u8)) {
                palette = content.ToArray();
            } else if (type.SequenceEqual("tRNS"u8)) {
                opacity = content.ToArray();
            } else if (type.SequenceEqual("IDAT"u8)) {
                packed.Write(content);
            } else if (type.SequenceEqual("IEND"u8)) {
                break;
            }
        }
        int samples = colorType switch { 0 or 3 => 1, 2 => 3, 4 => 2, 6 => 4, _ => throw new InvalidDataException("Unknown PNG color type.") };
        if (width <= 0 || height <= 0 || depth is not (1 or 2 or 4 or 8 or 16)) {
            throw new InvalidDataException("The PNG header is damaged.");
        }
        if (asNumbers && samples is not 1) {
            throw new InvalidDataException("The image is in color, so its pixels are not plain numbers.");
        }
        // An interlaced file holds seven small pictures, each with every so many pixels of the large one.
        PixelGrid[] grids = isInterlaced ? Interlaced : [new PixelGrid(0, 0, 1, 1)];
        int pixelBytes = Math.Max(1, samples * depth / 8), start = 0;
        int RowBytes(PixelGrid grid) => checked((int) (((long) grid.Columns(width) * samples * depth + 7) / 8));
        byte[] rows = new byte[grids.Where(grid => grid.Columns(width) > 0).Aggregate(0, (sum, grid) => checked(sum + grid.Rows(height) * (RowBytes(grid) + 1)))];
        packed.Position = 0;
        using (ZLibStream unpacker = new(packed, CompressionMode.Decompress)) {
            unpacker.ReadExactly(rows);
        }
        bool usesPalette = colorType is 3, hasOpacity = colorType is 4 or 6 || (usesPalette && opacity.Length > 0);
        int channels = asNumbers ? 1 : (colorType is 0 or 4 ? 1 : 3) + (hasOpacity ? 1 : 0);
        int outputChannels = channels is 2 ? 4 : channels;                      // gray with opacity becomes color with opacity
        float[] values = new float[checked(width * height * outputChannels)];
        Span<float> pixel = stackalloc float[4];
        foreach (PixelGrid grid in grids.Where(grid => grid.Columns(width) > 0)) {
            int rowBytes = RowBytes(grid);
            byte[] above = new byte[rowBytes];
            for (int y = grid.Top; y < height; y += grid.RowStep, start += rowBytes + 1) {
                byte[] row = rows[(start + 1)..(start + 1 + rowBytes)];
                Unfilter(rows[start], row, above, pixelBytes);
                above = row;
                ReadRow(row, grid, y, pixel);
            }
        }
        return new Pixels(values, outputChannels, height, width);

        void ReadRow(byte[] row, PixelGrid grid, int y, Span<float> pixel) {
            for (int x = grid.Left, place = 0; x < width; x += grid.ColumnStep, place++) {
                for (int sample = 0; sample < samples; sample++) {
                    pixel[sample] = ReadSample(row, place * samples + sample, depth, asIndex: usesPalette);
                }
                Span<float> target = values.AsSpan((y * width + x) * outputChannels, outputChannels);
                if (asNumbers) {
                    target[0] = usesPalette ? pixel[0] : MathF.Round(pixel[0] * ((1 << depth) - 1));
                } else if (usesPalette) {
                    int entry = (int) pixel[0];
                    for (int channel = 0; channel < 3; channel++) {
                        target[channel] = palette[entry * 3 + channel] / 255f;
                    }
                    if (hasOpacity) {
                        target[3] = entry < opacity.Length ? opacity[entry] / 255f : 1;
                    }
                } else if (colorType is 4) {
                    target[..3].Fill(pixel[0]);
                    target[3] = pixel[1];
                } else {
                    pixel[..outputChannels].CopyTo(target);
                }
            }
        }
    }

    /// <summary>The seven steps of an interlaced PNG.</summary>
    static readonly PixelGrid[] Interlaced = [new(0, 0, 8, 8), new(0, 4, 8, 8), new(4, 0, 8, 4), new(0, 2, 4, 4), new(2, 0, 4, 2), new(0, 1, 2, 2), new(1, 0, 2, 1)];

    /// <summary>Pixels at regular distances.</summary>
    readonly record struct PixelGrid(int Top, int Left, int RowStep, int ColumnStep) {
        public int Rows(int height) => (height - Top + RowStep - 1) / RowStep;

        public int Columns(int width) => (width - Left + ColumnStep - 1) / ColumnStep;
    }

    static float ReadSample(byte[] row, int index, int depth, bool asIndex) {
        if (depth is 16) {
            return (row[index * 2] * 256 + row[index * 2 + 1]) / 65535f;
        }
        int bit = index * depth, largest = (1 << depth) - 1;
        int value = (row[bit / 8] >> (8 - depth - bit % 8)) & largest;
        return asIndex ? value : (float) value / largest;
    }

    /// <summary>PNG stores each row as differences from its neighbours. This adds them back.</summary>
    static void Unfilter(byte filter, byte[] row, byte[] above, int pixelBytes) {
        for (int i = 0; i < row.Length; i++) {
            int left = i >= pixelBytes ? row[i - pixelBytes] : 0, up = above[i], corner = i >= pixelBytes ? above[i - pixelBytes] : 0;
            int guess = left + up - corner;
            int leftError = Math.Abs(guess - left), upError = Math.Abs(guess - up), cornerError = Math.Abs(guess - corner);
            row[i] += (byte) (filter switch {
                0 => 0,
                1 => left,
                2 => up,
                3 => (left + up) / 2,
                4 => leftError <= upError && leftError <= cornerError ? left : upError <= cornerError ? up : corner,
                _ => throw new InvalidDataException("Unknown PNG row filter.")
            });
        }
    }

    static Pixels DecodeBmp(byte[] file) {
        int start = BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(10)), headerSize = BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(14));
        int width = BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(18)), storedHeight = BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(22));
        int bits = BinaryPrimitives.ReadInt16LittleEndian(file.AsSpan(28)), compression = BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(30));
        if (bits is not (8 or 24 or 32) || compression is not (0 or 3)) {
            throw new NotSupportedException("Only uncompressed BMP files with 8, 24 or 32 bits are supported.");
        }
        int height = Math.Abs(storedHeight), rowBytes = checked((width * bits + 31) / 32 * 4), palette = 14 + headerSize;
        float[] values = new float[checked(width * height * 3)];
        for (int y = 0; y < height; y++) {
            int row = start + (storedHeight > 0 ? height - 1 - y : y) * rowBytes;       // rows normally run from bottom to top
            for (int x = 0; x < width; x++) {
                int source = bits is 8 ? palette + file[row + x] * 4 : row + x * bits / 8;
                for (int channel = 0; channel < 3; channel++) {
                    values[(y * width + x) * 3 + channel] = file[source + 2 - channel] / 255f;
                }
            }
        }
        return new Pixels(values, 3, height, width);
    }

    static void WriteChunk(Stream file, ReadOnlySpan<byte> type, ReadOnlySpan<byte> content) {
        Span<byte> number = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(number, content.Length);
        file.Write(number);
        byte[] body = [.. type, .. content];
        file.Write(body);
        BinaryPrimitives.WriteUInt32BigEndian(number, Crc(body));
        file.Write(number);
    }

    static uint Crc(ReadOnlySpan<byte> bytes) {
        uint crc = uint.MaxValue;
        foreach (byte value in bytes) {
            crc = CrcTable[(crc ^ value) & 0xFF] ^ (crc >> 8);
        }
        return ~crc;
    }
}

/// <summary>Images sorted into folders by class. The folder names are the class names.</summary>
/// <remarks>Use it if every image belongs to one class. For one class per pixel, use <see cref="MaskFolder"/>, and for boxes around objects <see cref="DetectionDataset"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="ImageFolder" /></example>
public sealed class ImageFolder : IDataset<Sample>, IVersioned {
    static readonly string[] OtherFormats = [".webp", ".gif", ".tif", ".tiff", ".heic", ".heif", ".avif", ".jfif", ".jp2", ".jxl", ".ico", ".svg"];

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
        (files, Classes, Skipped) = ClassFiles.Find(folder, ImageFile.Extensions, OtherFormats, "JPEG, PNG or BMP files", classOf, classes);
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
