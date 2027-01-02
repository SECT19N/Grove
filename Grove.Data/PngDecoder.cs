using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Grove.Data;

/// <summary>Reads PNG files, also animated ones. One object reads one file.</summary>
sealed class PngDecoder {
    /// <summary>The first bytes of every PNG file.</summary>
    public static ReadOnlySpan<byte> Signature => [0x89, (byte) 'P', (byte) 'N', (byte) 'G', 0x0D, 0x0A, 0x1A, 0x0A];

    /// <summary>One row per place in a group of eight bytes, so that the checksum can take eight bytes at once.</summary>
    static readonly uint[] CrcTables = CreateCrcTables();

    /// <summary>One picture of an animation.</summary>
    sealed record Frame(int Width, int Height, int Left, int Top, float Seconds, bool IsClearedAfter, bool IsRestoredAfter, bool Replaces) {
        public List<Range> Data { get; } = [];
    }

    private readonly byte[] file;
    private readonly List<Range> data = [];
    private readonly List<Frame> frames = [];
    private byte[] palette = [];
    private byte[] opacity = [];
    private int width;
    private int height;
    private int depth;
    private int colorType;
    private int samples;
    private int plays;
    private bool isInterlaced;
    private bool isAnimated;

    private PngDecoder(byte[] file) {
        this.file = file;
        ReadChunks();
        samples = colorType switch { 0 or 3 => 1, 2 => 3, 4 => 2, 6 => 4, _ => throw new InvalidDataException("Unknown PNG color type.") };
        if (depth is not (1 or 2 or 4 or 8 or 16)) {
            throw new InvalidDataException("The PNG header is damaged.");
        }
        ImageFile.CheckSize(width, height);
    }

    /// <summary>Reads the picture.</summary>
    public static Pixels Decode(byte[] file) {
        PngDecoder decoder = new(file);
        return decoder.Unpack(decoder.data, decoder.width, decoder.height, asNumbers: false);
    }

    /// <summary>Reads the gray values or numbers of colors as they are stored.</summary>
    public static Pixels DecodeNumbers(byte[] file) {
        PngDecoder decoder = new(file);
        return decoder.samples is 1 ? decoder.Unpack(decoder.data, decoder.width, decoder.height, asNumbers: true)
            : throw new InvalidDataException("The image is in color, so its pixels are not plain numbers.");
    }

    /// <summary>Reads the wanted pictures of an animation. A normal PNG has one.</summary>
    public static Animation DecodeAnimation(byte[] file, FrameChoice choice, int? channels) {
        PngDecoder decoder = new(file);
        if (!decoder.isAnimated || decoder.frames.Count is 0) {
            return ImageFile.Still(Decode(file), choice, channels);
        }
        FrameCollector collector = new(choice, decoder.frames.Count, decoder.height, decoder.width, channels);
        FrameCanvas canvas = new(decoder.height, decoder.width);
        for (int i = 0; i < decoder.frames.Count && !collector.IsComplete; i++) {
            Frame frame = decoder.frames[i];
            if ((long) frame.Left + frame.Width > decoder.width || (long) frame.Top + frame.Height > decoder.height || frame.Left < 0 || frame.Top < 0) {
                throw new InvalidDataException("A frame of the PNG file is larger than the picture.");
            }
            ImageFile.CheckSize(frame.Width, frame.Height);
            bool isRestored = frame.IsRestoredAfter && i > 0;           // before the first frame there is nothing to restore
            float[] before = isRestored ? canvas.Save(frame.Top, frame.Left, frame.Height, frame.Width) : [];
            canvas.Place(decoder.Unpack(frame.Data, frame.Width, frame.Height, asNumbers: false), frame.Top, frame.Left, frame.Replaces);
            collector.Add(i, canvas, frame.Seconds);
            if (isRestored) {
                canvas.Restore(before, frame.Top, frame.Left, frame.Height, frame.Width);
            } else if (frame.IsClearedAfter || frame.IsRestoredAfter) {
                canvas.Clear(frame.Top, frame.Left, frame.Height, frame.Width);
            }
        }
        return collector.Finish(decoder.plays);
    }

    private void ReadChunks() {
        int position = Signature.Length;
        while (true) {
            int length = BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(position));
            ReadOnlySpan<byte> type = file.AsSpan(position + 4, 4), content = file.AsSpan(position + 8, length);
            if (BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(position + 8 + length)) != Crc(file.AsSpan(position + 4, 4 + length))) {
                throw new InvalidDataException("The PNG file is damaged.");
            }
            Range place = (position + 8)..(position + 8 + length);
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
                data.Add(place);
                if (frames.Count > 0) {                                 // otherwise the normal picture is not part of the animation
                    frames[^1].Data.Add(place);
                }
            } else if (type.SequenceEqual("acTL"u8)) {
                isAnimated = true;
                plays = BinaryPrimitives.ReadInt32BigEndian(content[4..]);
            } else if (type.SequenceEqual("fcTL"u8)) {
                int parts = BinaryPrimitives.ReadUInt16BigEndian(content[22..]);
                frames.Add(new Frame(Number(content, 4), Number(content, 8), Number(content, 12), Number(content, 16),
                                     BinaryPrimitives.ReadUInt16BigEndian(content[20..]) / (parts is 0 ? 100f : parts), content[24] is 1, content[24] is 2, content[25] is 0));
            } else if (type.SequenceEqual("fdAT"u8) && frames.Count > 0) {
                frames[^1].Data.Add((place.Start.Value + 4)..place.End);    // the first four bytes only count the parts
            } else if (type.SequenceEqual("IEND"u8)) {
                return;
            }
        }

        static int Number(ReadOnlySpan<byte> content, int start) => BinaryPrimitives.ReadInt32BigEndian(content[start..]);
    }

    private Pixels Unpack(List<Range> parts, int columns, int rowCount, bool asNumbers) {
        // An interlaced file holds seven small pictures, each with every so many pixels of the large one.
        PixelGrid[] grids = [.. (isInterlaced ? Interlaced : [new PixelGrid(0, 0, 1, 1)]).Where(grid => grid.Columns(columns) > 0)];
        int RowBytes(PixelGrid grid) => checked((int) (((long) grid.Columns(columns) * samples * depth + 7) / 8));
        int size = grids.Aggregate(0, (sum, grid) => checked(sum + grid.Rows(rowCount) * (RowBytes(grid) + 1)));
        using MemoryStream packed = new();
        foreach (Range part in parts) {
            packed.Write(file.AsSpan(part));
        }
        if (size / 1100 > packed.Length) {                              // nothing can be packed that tightly, so do not even reserve the memory
            throw new InvalidDataException("The PNG file ends too early.");
        }
        packed.Position = 0;
        byte[] rows = new byte[size];
        using (ZLibStream unpacker = new(packed, CompressionMode.Decompress)) {
            unpacker.ReadExactly(rows);
        }
        bool hasOpacity = colorType is 4 or 6 || opacity.Length > 0;
        int channels = asNumbers ? 1 : hasOpacity ? 4 : colorType is 0 ? 1 : 3;
        float[] values = new float[checked(columns * rowCount * channels)];
        byte[] none = new byte[grids.Max(RowBytes)];
        int start = 0, pixelBytes = Math.Max(1, samples * depth / 8);
        bool isDirect = depth is 8 && !isInterlaced && !asNumbers && colorType is not 3 && channels == samples;
        foreach (PixelGrid grid in grids) {
            int rowBytes = RowBytes(grid);
            Span<byte> above = none.AsSpan(0, rowBytes);
            for (int y = grid.Top; y < rowCount; y += grid.RowStep, start += rowBytes + 1) {
                Span<byte> row = rows.AsSpan(start + 1, rowBytes);
                Unfilter(rows[start], row, above, pixelBytes);
                above = row;
                if (isDirect) {
                    Span<float> target = values.AsSpan(y * rowBytes, rowBytes);
                    for (int i = 0; i < row.Length; i++) {
                        target[i] = Pixels.OfByte[row[i]];
                    }
                } else {
                    Span<float> target = values.AsSpan(y * columns * channels, columns * channels);
                    for (int x = grid.Left, place = 0; x < columns; x += grid.ColumnStep, place++) {
                        ReadPixel(row, place, target.Slice(x * channels, channels), asNumbers);
                    }
                }
            }
        }
        return new Pixels(values, channels, rowCount, columns);
    }

    private void ReadPixel(ReadOnlySpan<byte> row, int place, Span<float> target, bool asNumbers) {
        int first = ReadSample(row, place * samples), largest = (1 << depth) - 1;
        if (asNumbers) {
            target[0] = first;
            return;
        }
        if (colorType is 3) {
            for (int channel = 0; channel < 3; channel++) {
                target[channel] = Pixels.OfByte[palette[first * 3 + channel]];
            }
            if (target.Length is 4) {
                target[3] = first < opacity.Length ? Pixels.OfByte[opacity[first]] : 1;
            }
            return;
        }
        int green = samples >= 3 ? ReadSample(row, place * samples + 1) : first, blue = samples >= 3 ? ReadSample(row, place * samples + 2) : first;
        target[0] = (float) first / largest;
        if (target.Length >= 3) {
            target[1] = (float) green / largest;
            target[2] = (float) blue / largest;
        }
        if (target.Length is 4) {
            target[3] = samples is 2 or 4 ? (float) ReadSample(row, place * samples + samples - 1) / largest
                      : first == SeeThrough(0) && (samples is 1 || (green == SeeThrough(1) && blue == SeeThrough(2))) ? 0 : 1;
        }
    }

    /// <summary>Files without opacity can name one gray value or color that is see-through.</summary>
    private int SeeThrough(int channel) => BinaryPrimitives.ReadUInt16BigEndian(opacity.AsSpan(channel * 2)) & ((1 << depth) - 1);

    private int ReadSample(ReadOnlySpan<byte> row, int index) {
        if (depth is 8) {
            return row[index];
        }
        if (depth is 16) {
            return row[index * 2] * 256 + row[index * 2 + 1];
        }
        int bit = index * depth;
        return (row[bit / 8] >> (8 - depth - bit % 8)) & ((1 << depth) - 1);
    }

    /// <summary>The seven steps of an interlaced PNG.</summary>
    static readonly PixelGrid[] Interlaced = [new(0, 0, 8, 8), new(0, 4, 8, 8), new(4, 0, 8, 4), new(0, 2, 4, 4), new(2, 0, 4, 2), new(0, 1, 2, 2), new(1, 0, 2, 1)];

    /// <summary>Pixels at regular distances.</summary>
    readonly record struct PixelGrid(int Top, int Left, int RowStep, int ColumnStep) {
        public int Rows(int height) => (height - Top + RowStep - 1) / RowStep;

        public int Columns(int width) => (width - Left + ColumnStep - 1) / ColumnStep;
    }

    /// <summary>PNG stores each row as differences from its neighbours. This adds them back.</summary>
    static void Unfilter(byte filter, Span<byte> row, ReadOnlySpan<byte> above, int pixelBytes) {
        above = above[..row.Length];
        switch (filter) {
            case 0:
                break;
            case 1:
                for (int i = pixelBytes; i < row.Length; i++) {
                    row[i] += row[i - pixelBytes];
                }
                break;
            case 2:
                Span<Vector128<byte>> wide = MemoryMarshal.Cast<byte, Vector128<byte>>(row);
                ReadOnlySpan<Vector128<byte>> wideAbove = MemoryMarshal.Cast<byte, Vector128<byte>>(above);
                for (int i = 0; i < wide.Length; i++) {
                    wide[i] += wideAbove[i];
                }
                for (int i = wide.Length * 16; i < row.Length; i++) {
                    row[i] += above[i];
                }
                break;
            case 3:
                for (int i = 0; i < row.Length; i++) {
                    row[i] += (byte) (((i >= pixelBytes ? row[i - pixelBytes] : 0) + above[i]) / 2);
                }
                break;
            case 4:
                for (int i = 0; i < Math.Min(pixelBytes, row.Length); i++) {
                    row[i] += above[i];
                }
                for (int i = pixelBytes is 3 or 4 ? AddGuesses(row, above, pixelBytes) : pixelBytes; i < row.Length; i++) {
                    int left = row[i - pixelBytes], up = above[i], corner = above[i - pixelBytes];
                    int leftError = Math.Abs(up - corner), upError = Math.Abs(left - corner), cornerError = Math.Abs(left + up - 2 * corner);
                    int guess = upError <= cornerError ? up : corner;
                    row[i] += (byte) (leftError <= upError && leftError <= cornerError ? left : guess);
                }
                break;
            default:
                throw new InvalidDataException("Unknown PNG row filter.");
        }
    }

    /// <summary>Adds the best of the three neighbours to each value, a whole pixel at a time. The first pixel must be done already.</summary>
    /// <returns>The first value that is still to do.</returns>
    static int AddGuesses(Span<byte> row, ReadOnlySpan<byte> above, int pixelBytes) {
        if (!Vector128.IsHardwareAccelerated || row.Length < 4) {
            return pixelBytes;
        }
        Vector128<short> left = Load(row), corner = Load(above), lowByte = Vector128.Create((short) 255);
        int i = pixelBytes;
        for (; i + 4 <= row.Length; i += pixelBytes) {
            Vector128<short> up = Load(above[i..]), leftError = up - corner, upError = left - corner, cornerError = Vector128.Abs(leftError + upError);
            (leftError, upError) = (Vector128.Abs(leftError), Vector128.Abs(upError));
            Vector128<short> smallest = Vector128.Min(Vector128.Min(leftError, upError), cornerError);
            Vector128<short> guess = Vector128.ConditionalSelect(Vector128.Equals(smallest, leftError), left,
                                                                 Vector128.ConditionalSelect(Vector128.Equals(smallest, upError), up, corner));
            left = (Load(row[i..]) + guess) & lowByte;
            corner = up;
            uint pixel = Vector128.Narrow(left.AsUInt16(), left.AsUInt16()).AsUInt32().ToScalar();
            if (pixelBytes is 4) {
                BinaryPrimitives.WriteUInt32LittleEndian(row[i..], pixel);
            } else {
                BinaryPrimitives.WriteUInt16LittleEndian(row[i..], (ushort) pixel);
                row[i + 2] = (byte) (pixel >> 16);
            }
        }
        return i;

        static Vector128<short> Load(ReadOnlySpan<byte> bytes) => Vector128.WidenLower(Vector128.CreateScalarUnsafe(BinaryPrimitives.ReadUInt32LittleEndian(bytes)).AsByte()).AsInt16();
    }

    static uint[] CreateCrcTables() {
        uint[] tables = new uint[8 * 256];
        for (int value = 0; value < 256; value++) {
            uint crc = (uint) value;
            for (int bit = 0; bit < 8; bit++) {
                crc = (crc & 1) is 0 ? crc >> 1 : (crc >> 1) ^ 0xEDB88320;
            }
            tables[value] = crc;
        }
        for (int i = 256; i < tables.Length; i++) {
            tables[i] = tables[tables[i - 256] & 0xFF] ^ (tables[i - 256] >> 8);
        }
        return tables;
    }

    /// <summary>The checksum after every part of a PNG file.</summary>
    public static uint Crc(ReadOnlySpan<byte> bytes) {
        uint crc = uint.MaxValue;
        uint[] tables = CrcTables;
        for (; bytes.Length >= 8; bytes = bytes[8..]) {
            uint low = crc ^ BinaryPrimitives.ReadUInt32LittleEndian(bytes), high = BinaryPrimitives.ReadUInt32LittleEndian(bytes[4..]);
            crc = tables[7 * 256 + (low & 0xFF)] ^ tables[6 * 256 + (low >> 8 & 0xFF)] ^ tables[5 * 256 + (low >> 16 & 0xFF)] ^ tables[4 * 256 + (low >> 24)]
                ^ tables[3 * 256 + (high & 0xFF)] ^ tables[2 * 256 + (high >> 8 & 0xFF)] ^ tables[256 + (high >> 16 & 0xFF)] ^ tables[high >> 24];
        }
        foreach (byte value in bytes) {
            crc = tables[(crc ^ value) & 0xFF] ^ (crc >> 8);
        }
        return ~crc;
    }
}
