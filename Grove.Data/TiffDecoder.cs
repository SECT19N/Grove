using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;

namespace Grove.Data;

/// <summary>Reads TIFF files, as microscopes, satellites and scanners write them. A file holds one or more pages, and each page is cut into strips or tiles.</summary>
sealed class TiffDecoder {
    const int SubfileType = 254, ImageWidth = 256, ImageLength = 257, BitsPerSample = 258, Compression = 259, Photometric = 262, FillOrder = 266, StripOffsets = 273, Orientation = 274,
              SamplesPerPixel = 277, RowsPerStrip = 278, StripByteCounts = 279, PlanarConfiguration = 284, Predictor = 317, ColorMap = 320, TileWidth = 322, TileLength = 323, TileOffsets = 324,
              TileByteCounts = 325, ExtraSamples = 338, SampleFormat = 339;

    const int NoCompression = 1, Lzw = 5, Deflate = 8, OldDeflate = 32946, PackBits = 32773;
    const int WhiteIsZero = 0, BlackIsZero = 1, Rgb = 2, Palette = 3;
    const int SignedNumbers = 2, Floats = 3;

    private readonly byte[] file;
    private readonly bool isLittle;

    /// <summary>The settings of each page.</summary>
    private readonly List<Dictionary<int, long[]>> pages = [];

    private TiffDecoder(byte[] file) {
        this.file = file;
        isLittle = file[0] is (byte) 'I';
        if (Short(2) is 43) {
            throw new NotSupportedException("BigTIFF files, which are made for more than 4 GB, are not supported. Save the image as a normal TIFF.");
        }
        HashSet<long> visited = [];
        List<Dictionary<int, long[]>> previews = [];
        for (long position = Long(4); position is not 0;) {
            if (!visited.Add(position)) {
                throw new InvalidDataException("The pages of the TIFF file form a circle.");
            }
            int count = Short(position);
            Dictionary<int, long[]> page = [];
            for (int i = 0; i < count; i++) {
                ReadEntry(position + 2 + 12L * i, page);
            }
            // Large images often bring smaller copies and masks of themselves, which are not pages.
            (page.TryGetValue(SubfileType, out long[]? kind) && (kind[0] & 5) is not 0 ? previews : pages).Add(page);
            position = Long(position + 2 + 12L * count);
        }
        pages = pages.Count > 0 ? pages : previews;
        if (pages.Count is 0) {
            throw new InvalidDataException("The TIFF file has no image.");
        }
    }

    /// <summary>TIFF files start with their byte order and the number 42, or 43 for very large files.</summary>
    public static bool Matches(byte[] file) => file is [(byte) 'I', (byte) 'I', 42 or 43, 0, ..] or [(byte) 'M', (byte) 'M', 0, 42 or 43, ..];

    /// <summary>Reads one page.</summary>
    public static Pixels Decode(byte[] file, int page) {
        TiffDecoder decoder = new(file);
        return page < decoder.pages.Count ? decoder.ReadPage(decoder.pages[page], asNumbers: false)
            : throw new InvalidDataException($"The file has {decoder.pages.Count} pages, so there is none with number {page}. The first one is 0.");
    }

    /// <summary>Reads the first page without scaling the numbers, and without looking up colors.</summary>
    public static Pixels DecodeNumbers(byte[] file) {
        TiffDecoder decoder = new(file);
        return decoder.ReadPage(decoder.pages[0], asNumbers: true);
    }

    /// <summary>Reads all pages, one at a time.</summary>
    public static IEnumerable<Pixels> DecodePages(byte[] file) {
        TiffDecoder decoder = new(file);
        (long width, long height) = (Single(decoder.pages[0], ImageWidth), Single(decoder.pages[0], ImageLength));
        ImageFile.CheckSize(width, height);
        if (width * height * decoder.pages.Count > ImageFile.MostPixels) {
            throw new InvalidDataException($"{decoder.pages.Count} pages of {width} by {height} pixels are more than ImageFile.MostPixels allows ({ImageFile.MostPixels}). Read them one by one, or set the limit higher.");
        }
        for (int i = 0; i < decoder.pages.Count; i++) {
            if (Single(decoder.pages[i], ImageWidth) != width || Single(decoder.pages[i], ImageLength) != height) {
                throw new InvalidDataException($"Page {i} has another size than page 0, so they do not fit into one tensor. Read them one by one with ImageFile.Read(path, page: {i}).");
            }
        }
        return decoder.pages.Select(page => decoder.ReadPage(page, asNumbers: false));
    }

    /// <summary>Counts the pages.</summary>
    public static int CountPages(byte[] file) => new TiffDecoder(file).pages.Count;

    private int Short(long position) => isLittle ? BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(checked((int) position))) : BinaryPrimitives.ReadUInt16BigEndian(file.AsSpan(checked((int) position)));

    private uint Long(long position) => isLittle ? BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(checked((int) position))) : BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(checked((int) position)));

    /// <summary>Reads one setting. Short lists stand in the entry itself, longer ones somewhere else.</summary>
    private void ReadEntry(long position, Dictionary<int, long[]> page) {
        int tag = Short(position), size = Short(position + 2) switch { 1 => 1, 3 => 2, 4 => 4, _ => 0 };
        long count = Long(position + 4);
        if (size is 0 || count is 0 || tag is not (SubfileType or >= ImageWidth and <= SampleFormat)) {
            return;                                                     // texts, fractions and others are not needed
        }
        long start = count * size <= 4 ? position + 8 : Long(position + 8);
        if (start + count * size > file.Length) {
            throw new InvalidDataException("The TIFF file ends too early.");
        }
        long[] values = new long[count];
        for (int i = 0; i < values.Length; i++) {
            values[i] = size switch { 1 => file[start + i], 2 => Short(start + 2L * i), _ => Long(start + 4L * i) };
        }
        page[tag] = values;
    }

    private static long Single(Dictionary<int, long[]> page, int tag, long? missing = null)
        => page.TryGetValue(tag, out long[]? values) ? values[0] : missing ?? throw new InvalidDataException($"The TIFF file does not say what setting {tag} is.");

    private Pixels ReadPage(Dictionary<int, long[]> page, bool asNumbers) {
        long longWidth = Single(page, ImageWidth), longHeight = Single(page, ImageLength);
        ImageFile.CheckSize(longWidth, longHeight);
        (int width, int height, int samples, long compression) = ((int) longWidth, (int) longHeight, (int) Single(page, SamplesPerPixel, 1), Single(page, Compression, NoCompression));
        long[] depths = page.GetValueOrDefault(BitsPerSample, [1]), formats = page.GetValueOrDefault(SampleFormat, [1]);
        (int bits, long format, long meaning) = ((int) depths[0], formats[0], Single(page, Photometric, samples >= 3 ? Rgb : BlackIsZero));
        if (format is 4) {
            format = 1;                                                 // "not known" is used for whole numbers
        }
        CheckKind(samples, bits, depths, formats, format, compression, meaning);
        if ((long) width * height * samples > 4 * ImageFile.MostPixels) {
            throw new InvalidDataException($"The image has {width} by {height} pixels with {samples} channels, more than ImageFile.MostPixels allows ({ImageFile.MostPixels}). If you trust the file, set the limit higher.");
        }
        if (asNumbers && (samples is not 1 || format is Floats)) {
            throw new InvalidDataException(samples is 1 ? "The image holds floats, not whole numbers. ImageFile.Read returns them as they are." : "The image has several channels, so its pixels are not plain numbers.");
        }
        float[] values = ReadBlocks(page, new Layout(width, height, samples, bits, (int) format, compression), scaled: !asNumbers && meaning is not Palette);
        Pixels pixels = new(values, samples, height, width);
        if (!asNumbers) {
            pixels = meaning is Palette ? LookUp(pixels, page.GetValueOrDefault(ColorMap) ?? throw new InvalidDataException("The TIFF file has no palette."), 1 << bits)
                   : WithColors(pixels, page, meaning, isWhole: format is not Floats);
        }
        return pixels.Turn((int) Single(page, Orientation, 1));
    }

    /// <summary>Names what is missing for the rarer kinds of TIFF.</summary>
    private static void CheckKind(int samples, int bits, long[] depths, long[] formats, long format, long compression, long meaning) {
        if (samples < 1 || depths.Any(depth => depth != depths[0]) || formats.Any(other => other != formats[0])) {
            throw new NotSupportedException("TIFF files whose channels have different numbers of bits are not supported.");
        }
        if (format is Floats ? bits is not (32 or 64) : format is SignedNumbers ? bits is not (8 or 16 or 32) : format is not 1 || bits is not (1 or 2 or 4 or 8 or 16 or 32)) {
            throw new NotSupportedException($"TIFF files with {bits} bits per value as {format switch { 1 => "whole numbers", SignedNumbers => "signed numbers", Floats => "floats", _ => "complex numbers" }} are not supported.");
        }
        if (compression is not (NoCompression or Lzw or Deflate or OldDeflate or PackBits)) {
            throw new NotSupportedException($"TIFF files with {compression switch {
                2 or 3 or 4 => "fax", 6 or 7 => "JPEG", 34712 => "JPEG 2000", 34887 => "LERC", 34925 => "LZMA", 50000 => "Zstandard", 50001 => "WebP", 50002 => "JPEG XL", _ => $"the unknown kind {compression} of"
            }} compression are not supported. Save the image with LZW, Deflate or no compression.");
        }
        if (meaning is not (WhiteIsZero or BlackIsZero or Rgb or Palette) || (meaning is Rgb && samples < 3) || (meaning is Palette && (samples is not 1 || bits > 16 || format is not 1))) {
            throw new NotSupportedException($"TIFF files with {meaning switch { 4 => "a mask as image", 5 => "CMYK", 6 => "YCbCr", 8 or 9 or 10 => "Lab", 32803 => "raw camera", 32844 or 32845 => "LogLuv", _ => "these" }} colors are not supported. Save the image in gray or RGB.");
        }
    }

    /// <summary>How the values of a page are stored.</summary>
    readonly record struct Layout(int Width, int Height, int Samples, int Bits, int Format, long Compression);

    /// <summary>Reads all strips or tiles.</summary>
    private float[] ReadBlocks(Dictionary<int, long[]> page, Layout layout, bool scaled) {
        (int width, int height, int samples, int bits, _, long compression) = layout;
        bool isTiled = page.ContainsKey(TileOffsets), isReversed = Single(page, FillOrder, 1) is 2;
        long blockWidth = isTiled ? Single(page, TileWidth) : width, blockHeight = isTiled ? Single(page, TileLength) : Math.Min(Single(page, RowsPerStrip, height), height);
        ImageFile.CheckSize(blockWidth, blockHeight);
        int across = (int) ((width + blockWidth - 1) / blockWidth), down = (int) ((height + blockHeight - 1) / blockHeight);
        ImageFile.CheckSize(across * blockWidth, down * blockHeight);
        // Channels are stored together, or each on its own.
        int planes = samples > 1 && Single(page, PlanarConfiguration, 1) is 2 ? samples : 1, together = samples / planes;
        int rowBytes = checked((int) ((blockWidth * together * bits + 7) / 8));
        long[] starts = page.GetValueOrDefault(isTiled ? TileOffsets : StripOffsets) ?? throw new InvalidDataException("The TIFF file does not say where the image is.");
        long[]? lengths = page.GetValueOrDefault(isTiled ? TileByteCounts : StripByteCounts);
        if (starts.Length < (long) across * down * planes || lengths?.Length < (long) across * down * planes) {
            throw new InvalidDataException("The TIFF file has fewer parts than its size needs.");
        }
        long predictor = compression is Lzw or Deflate or OldDeflate ? Single(page, Predictor, 1) : 1;
        if (predictor is not (1 or 2 or 3) || (predictor is 2 && bits is not (8 or 16 or 32)) || (predictor is 3 && layout.Format is not Floats)) {
            throw new NotSupportedException($"TIFF files with predictor {predictor} for {bits} bits are not supported.");
        }
        float[] values = new float[checked(width * height * samples)];
        byte[] block = new byte[checked(rowBytes * (int) blockHeight)];
        float[] row = new float[checked((int) blockWidth * together)];
        for (int plane = 0, index = 0; plane < planes; plane++) {
            for (int top = 0; top < height; top += (int) blockHeight) {
                // The last strip ends with the image, but tiles are always whole.
                int rows = Math.Min((int) blockHeight, height - top), stored = (isTiled ? (int) blockHeight : rows) * rowBytes;
                for (int left = 0; left < width; left += (int) blockWidth, index++) {
                    long start = starts[index], length = lengths?[index] ?? (compression is NoCompression ? stored : file.Length - start);
                    if (start is 0 && length is 0) {
                        continue;                                       // satellite images leave out empty tiles
                    }
                    Unpack(file.AsSpan(checked((int) start), checked((int) length)), block.AsSpan(0, stored), compression, isReversed);
                    int columns = Math.Min((int) blockWidth, width - left);
                    for (int y = 0; y < rows; y++) {
                        Span<byte> bytes = block.AsSpan(y * rowBytes, rowBytes);
                        if (predictor is 2) {
                            AddDifferences(bytes, together, bits);
                        } else if (predictor is 3) {
                            JoinFloats(bytes, together, bits / 8);
                        }
                        ReadValues(bytes, row.AsSpan(0, columns * together), layout, isLittle && predictor is not 3, scaled);
                        Span<float> target = values.AsSpan(((top + y) * width + left) * samples, columns * samples);
                        if (planes is 1) {
                            row.AsSpan(0, target.Length).CopyTo(target);
                        } else {
                            for (int x = 0; x < columns; x++) {
                                target[x * samples + plane] = row[x];
                            }
                        }
                    }
                }
            }
        }
        return values;
    }

    private static void Unpack(ReadOnlySpan<byte> packed, Span<byte> output, long compression, bool isReversed) {
        if (isReversed) {
            byte[] turned = packed.ToArray();
            for (int i = 0; i < turned.Length; i++) {
                int value = turned[i];
                value = (value & 0x0F) << 4 | value >> 4;
                value = (value & 0x33) << 2 | (value >> 2 & 0x33);
                turned[i] = (byte) ((value & 0x55) << 1 | (value >> 1 & 0x55));
            }
            packed = turned;
        }
        int written = 0;
        switch (compression) {
            case NoCompression:
                packed[..output.Length].CopyTo(output);
                return;
            case Lzw:
                if (packed is [0, _, ..] && (packed[1] & 1) is 1) {
                    throw new NotSupportedException("TIFF files with the LZW compression from before 1992 are not supported.");
                }
                written = LzwReader.Read(packed, 8, output, highBitFirst: true);
                break;
            case PackBits:
                for (int i = 0; written < output.Length && i < packed.Length;) {
                    int code = (sbyte) packed[i++];
                    if (code >= 0) {
                        int count = Math.Min(code + 1, output.Length - written);
                        packed.Slice(i, count).CopyTo(output[written..]);
                        written += count;
                        i += code + 1;
                    } else if (code > -128) {
                        int count = Math.Min(1 - code, output.Length - written);
                        output.Slice(written, count).Fill(packed[i++]);
                        written += count;
                    }
                }
                break;
            default:
                using (ZLibStream unpacker = new(new MemoryStream(packed.ToArray()), CompressionMode.Decompress)) {
                    written = unpacker.ReadAtLeast(output, output.Length, throwOnEndOfStream: false);
                }
                break;
        }
        if (written < output.Length) {
            throw new InvalidDataException("A part of the TIFF file ends too early.");
        }
    }

    /// <summary>Predictor 2 stores each value as the difference from the pixel on its left.</summary>
    private void AddDifferences(Span<byte> row, int samples, int bits) {
        if (bits is 8) {
            for (int i = samples; i < row.Length; i++) {
                row[i] += row[i - samples];
            }
        } else if (bits is 16) {
            Span<ushort> values = MemoryMarshal.Cast<byte, ushort>(row);
            bool isSwapped = isLittle != BitConverter.IsLittleEndian;
            for (int i = samples; i < values.Length; i++) {
                values[i] = isSwapped ? BinaryPrimitives.ReverseEndianness((ushort) (BinaryPrimitives.ReverseEndianness(values[i]) + BinaryPrimitives.ReverseEndianness(values[i - samples])))
                                      : (ushort) (values[i] + values[i - samples]);
            }
        } else {
            Span<uint> values = MemoryMarshal.Cast<byte, uint>(row);
            bool isSwapped = isLittle != BitConverter.IsLittleEndian;
            for (int i = samples; i < values.Length; i++) {
                values[i] = isSwapped ? BinaryPrimitives.ReverseEndianness(BinaryPrimitives.ReverseEndianness(values[i]) + BinaryPrimitives.ReverseEndianness(values[i - samples]))
                                      : values[i] + values[i - samples];
            }
        }
    }

    /// <summary>Predictor 3 stores the first bytes of all floats, then the second bytes, and so on, all as differences. The result has the highest byte first.</summary>
    private static void JoinFloats(Span<byte> row, int samples, int size) {
        for (int i = samples; i < row.Length; i++) {
            row[i] += row[i - samples];
        }
        byte[] parts = row.ToArray();
        int count = row.Length / size;
        for (int i = 0; i < count; i++) {
            for (int part = 0; part < size; part++) {
                row[i * size + part] = parts[part * count + i];
            }
        }
    }

    /// <summary>Reads the values of one row. Scaled whole numbers are divided by the largest one.</summary>
    private static void ReadValues(ReadOnlySpan<byte> row, Span<float> target, Layout layout, bool isLittle, bool scaled) {
        (int bits, int format) = (layout.Bits, layout.Format);
        bool isSigned = format is SignedNumbers;
        double largest = scaled ? Math.Pow(2, isSigned ? bits - 1 : bits) - 1 : 1;
        for (int i = 0; i < target.Length; i++) {
            if (bits < 8) {
                target[i] = (float) ((row[i * bits / 8] >> (8 - bits - i * bits % 8) & ((1 << bits) - 1)) / largest);
            } else if (bits is 8) {
                target[i] = isSigned ? (float) ((sbyte) row[i] / largest) : scaled ? Pixels.OfByte[row[i]] : row[i];
            } else if (bits is 16) {
                ushort value = isLittle ? BinaryPrimitives.ReadUInt16LittleEndian(row[(i * 2)..]) : BinaryPrimitives.ReadUInt16BigEndian(row[(i * 2)..]);
                target[i] = (isSigned ? (short) value : value) / (float) largest;
            } else if (bits is 64) {
                target[i] = (float) (isLittle ? BinaryPrimitives.ReadDoubleLittleEndian(row[(i * 8)..]) : BinaryPrimitives.ReadDoubleBigEndian(row[(i * 8)..]));
            } else {
                uint value = isLittle ? BinaryPrimitives.ReadUInt32LittleEndian(row[(i * 4)..]) : BinaryPrimitives.ReadUInt32BigEndian(row[(i * 4)..]);
                double number = isSigned ? (int) value : value;
                if (!scaled && Math.Abs(number) > 1 << 24) {
                    throw new InvalidDataException($"The number {number} is too large to be kept exactly in a tensor.");
                }
                target[i] = format is Floats ? BitConverter.UInt32BitsToSingle(value) : (float) (number / largest);
            }
        }
    }

    /// <summary>Replaces numbers by the colors of the palette, which holds all reds, then all greens, then all blues.</summary>
    private static Pixels LookUp(Pixels numbers, long[] palette, int colors) {
        if (palette.Length < 3 * colors) {
            throw new InvalidDataException("The palette of the TIFF file is too short.");
        }
        // Colors have 16 bits. Some programs store 8 bits instead, or 8 bits times 256.
        float largest = palette.All(value => value < 256) ? 255 : palette.All(value => value % 256 is 0) ? 255 * 256 : 65535;
        float[] values = new float[checked(numbers.Values.Length * 3)];
        for (int i = 0; i < numbers.Values.Length; i++) {
            for (int channel = 0; channel < 3; channel++) {
                values[i * 3 + channel] = palette[channel * colors + (int) numbers.Values[i]] / largest;
            }
        }
        return numbers with { Values = values, Channels = 3 };
    }

    /// <summary>Brings gray and opacity into the form that the other formats use.</summary>
    private static Pixels WithColors(Pixels pixels, Dictionary<int, long[]> page, long meaning, bool isWhole) {
        (float[] values, int samples, int height, int width) = pixels;
        int colors = meaning is Rgb ? 3 : 1;
        if (meaning is WhiteIsZero && isWhole) {
            for (int i = 0; i < values.Length; i += samples) {
                values[i] = 1 - values[i];
            }
        }
        long extra = samples == colors + 1 ? Single(page, ExtraSamples, 0) : 0;
        if (extra is not (1 or 2)) {
            return pixels;                                              // no opacity, but perhaps other channels, such as infrared
        }
        if (extra is 1) {
            // The colors were multiplied by the opacity.
            for (int i = 0; i < values.Length; i += samples) {
                float opacity = values[i + colors];
                for (int channel = 0; channel < colors; channel++) {
                    float value = opacity > 0 ? values[i + channel] / opacity : 0;
                    values[i + channel] = isWhole ? Math.Min(value, 1) : value;
                }
            }
        }
        if (colors is 3) {
            return pixels;
        }
        float[] output = new float[checked(height * width * 4)];
        for (int i = 0; i < height * width; i++) {
            output.AsSpan(i * 4, 3).Fill(values[i * 2]);
            output[i * 4 + 3] = values[i * 2 + 1];
        }
        return new Pixels(output, 4, height, width);
    }
}
