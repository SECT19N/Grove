namespace Grove.Data;

/// <summary>Decoded pixels, channel after channel for each pixel, normally from 0 to 1. Images have 1, 3 or 4 channels, and some TIFF files any number.</summary>
readonly record struct Pixels(float[] Values, int Channels, int Height, int Width) {
    /// <summary>Every value of a byte, divided by 255.</summary>
    public static readonly float[] OfByte = [.. Enumerable.Range(0, 256).Select(value => value / 255f)];

    /// <summary>Turns and mirrors the image as the camera or scanner noted, so that it looks the same as in a viewer.</summary>
    /// <param name="orientation">1 for an upright image, and 2 to 8 for the other ways to hold it, as in photo data. Anything else counts as upright.</param>
    public Pixels Turn(int orientation) {
        if (orientation is < 2 or > 8) {
            return this;
        }
        bool swapped = orientation >= 5;
        int newWidth = swapped ? Height : Width, newHeight = swapped ? Width : Height;
        bool fromRight = orientation is 2 or 3 or 7 or 8, fromBottom = orientation is 3 or 4 or 6 or 7;
        float[] output = new float[Values.Length];
        for (int y = 0; y < newHeight; y++) {
            for (int x = 0; x < newWidth; x++) {
                (int column, int row) = swapped ? (y, x) : (x, y);
                column = fromRight ? Width - 1 - column : column;
                row = fromBottom ? Height - 1 - row : row;
                Values.AsSpan((row * Width + column) * Channels, Channels).CopyTo(output.AsSpan((y * newWidth + x) * Channels));
            }
        }
        return new Pixels(output, Channels, newHeight, newWidth);
    }
}

/// <summary>A kind of image file that can be read. The list of all of them decides what <see cref="ImageFile"/> and the folders accept.</summary>
/// <param name="Name">Name for messages.</param>
/// <param name="Endings">File endings in small letters. Only folders look at them.</param>
/// <param name="Matches">Recognises the format from the content of a file.</param>
/// <param name="Read">Reads the image, or the first one. The number is the wanted shorter side, for formats that can be read at reduced size.</param>
sealed record ImageFormat(string Name, string[] Endings, Func<byte[], bool> Matches, Func<byte[], int?, Pixels> Read) {
    /// <summary>Reads the numbers in the file as they are, or null if the format is not made for that.</summary>
    public Func<byte[], Pixels>? ReadNumbers { get; init; }

    /// <summary>Reads moving pictures, or null if the format has none.</summary>
    public Func<byte[], FrameChoice, int?, Animation>? ReadAnimation { get; init; }

    /// <summary>Reads one page, or null if the format has no pages.</summary>
    public Func<byte[], int, Pixels>? ReadPage { get; init; }

    /// <summary>Reads all pages, or null if the format has no pages.</summary>
    public Func<byte[], IEnumerable<Pixels>>? ReadPages { get; init; }

    /// <summary>All formats that can be read. TGA comes last, because its files have no mark at the start.</summary>
    public static readonly ImageFormat[] All = [
        new("JPEG", [".jpg", ".jpeg", ".jfif"], file => file is [0xFF, 0xD8, ..], (file, shortSide) => JpegDecoder.Decode(file, shortSide)),
        new("PNG", [".png"], file => file.AsSpan().StartsWith(PngDecoder.Signature), (file, _) => PngDecoder.Decode(file)) {
            ReadNumbers = PngDecoder.DecodeNumbers, ReadAnimation = PngDecoder.DecodeAnimation
        },
        new("WebP", [".webp"], WebpDecoder.Matches, (file, _) => WebpDecoder.Decode(file)) { ReadAnimation = WebpDecoder.DecodeAnimation },
        new("GIF", [".gif"], file => file.AsSpan().StartsWith("GIF8"u8), (file, _) => GifDecoder.Decode(file)) { ReadNumbers = GifDecoder.DecodeNumbers, ReadAnimation = GifDecoder.DecodeAnimation },
        new("BMP", [".bmp"], file => file.AsSpan().StartsWith("BM"u8), (file, _) => BmpDecoder.Decode(file)) { ReadNumbers = BmpDecoder.DecodeNumbers },
        new("TIFF", [".tif", ".tiff"], TiffDecoder.Matches, (file, _) => TiffDecoder.Decode(file, 0)) {
            ReadNumbers = TiffDecoder.DecodeNumbers, ReadPage = TiffDecoder.Decode, ReadPages = TiffDecoder.DecodePages
        },
        new("Netpbm", [".ppm", ".pgm", ".pbm", ".pnm", ".pfm"], NetpbmDecoder.Matches, (file, _) => NetpbmDecoder.Decode(file)),
        new("QOI", [".qoi"], file => file.AsSpan().StartsWith("qoif"u8), (file, _) => QoiDecoder.Decode(file)),
        new("TGA", [".tga"], TgaDecoder.Matches, (file, _) => TgaDecoder.Decode(file))
    ];

    /// <summary>The names of all formats, for messages.</summary>
    public static readonly string Names = Listed(All);

    /// <summary>The names of the formats that keep exact numbers.</summary>
    public static readonly string NamesWithNumbers = Listed(All.Where(format => format.ReadNumbers is not null));

    static string Listed(IEnumerable<ImageFormat> formats) {
        string[] names = [.. formats.Select(format => format.Name)];
        return names.Length is 1 ? names[0] : $"{string.Join(", ", names[..^1])} or {names[^1]}";
    }

    /// <summary>Finds the format of a file from its content.</summary>
    public static ImageFormat Of(byte[] file) => Array.Find(All, format => format.Matches(file)) ?? throw (OtherFormat(file) is string other
        ? new NotSupportedException($"This is {other} image, which cannot be read. Convert it to PNG or JPEG first, for example by opening it in an image program and saving it again.")
        : new InvalidDataException($"This is not a {Names} file."));

    /// <summary>Names formats that are known but cannot be read.</summary>
    static string? OtherFormat(ReadOnlySpan<byte> file) {
        if (file.Length >= 16 && file[4..].StartsWith("ftyp"u8)) {
            // The kind of picture stands in a list of short names. Both formats also use general names, so the whole list counts.
            int end = Math.Clamp((file[0] << 24) | (file[1] << 16) | (file[2] << 8) | file[3], 16, Math.Min(file.Length, 256));
            bool isHeic = false;
            for (int i = 8; i + 4 <= end; i += 4) {
                ReadOnlySpan<byte> name = file.Slice(i, 4);
                if (name.StartsWith("avi"u8)) {
                    return "an AVIF";
                }
                isHeic |= name.StartsWith("hei"u8) || name.StartsWith("hev"u8) || name.StartsWith("mif1"u8);
            }
            return isHeic ? "a HEIC" : null;
        }
        return file.StartsWith((ReadOnlySpan<byte>) [0xFF, 0x0A]) || file.StartsWith((ReadOnlySpan<byte>) [0, 0, 0, 12, (byte) 'J', (byte) 'X', (byte) 'L', (byte) ' ']) ? "a JPEG XL"
             : file.StartsWith((ReadOnlySpan<byte>) [0, 0, 0, 12, (byte) 'j', (byte) 'P', (byte) ' ', (byte) ' ']) ? "a JPEG 2000"
             : null;
    }
}
