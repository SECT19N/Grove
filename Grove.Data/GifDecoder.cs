using System.Buffers.Binary;

namespace Grove.Data;

/// <summary>Reads GIF files. Each frame holds a part of the picture, as numbers of colors in a palette.</summary>
sealed class GifDecoder {
    /// <summary>What happens to the part of a frame before the next one is drawn.</summary>
    enum Afterwards { Keep, Clear, Restore }

    readonly record struct Frame(int Top, int Left, int Height, int Width, bool IsInterlaced, int Palette, int Colors, int SymbolBits, int Data, Afterwards Afterwards, int SeeThrough, float Seconds);

    private readonly byte[] file;
    private readonly List<Frame> frames = [];
    private readonly int height;
    private readonly int width;
    private int plays = 1;

    private GifDecoder(byte[] file, bool onlyFirst) {
        this.file = file;
        int position = 13, palette = 0, colors = 0;
        if ((file[10] & 0x80) is not 0) {
            (palette, colors) = (position, 2 << (file[10] & 7));
            position += colors * 3;
        }
        ReadFrames(position, palette, colors, onlyFirst);
        if (frames.Count is 0) {
            throw new InvalidDataException("The GIF file has no image.");
        }
        // Some programs write a first frame that is larger than the picture. Browsers then make the picture larger.
        width = Math.Max(Short(6), frames[0].Left + frames[0].Width);
        height = Math.Max(Short(8), frames[0].Top + frames[0].Height);
        ImageFile.CheckSize(width, height);
    }

    /// <summary>Reads the first picture.</summary>
    public static Pixels Decode(byte[] file) {
        GifDecoder decoder = new(file, onlyFirst: true);
        FrameCanvas canvas = new(decoder.height, decoder.width);
        canvas.Place(decoder.Unpack(decoder.frames[0]), decoder.frames[0].Top, decoder.frames[0].Left);
        return canvas.ToPixels();
    }

    /// <summary>Reads the numbers of the colors in the first picture.</summary>
    public static Pixels DecodeNumbers(byte[] file) {
        GifDecoder decoder = new(file, onlyFirst: true);
        Frame frame = decoder.frames[0];
        return (frame.Width, frame.Height) == (decoder.width, decoder.height) ? new Pixels([.. decoder.UnpackNumbers(frame).Select(number => (float) number)], 1, frame.Height, frame.Width)
            : throw new InvalidDataException("The first frame does not fill the picture, so some pixels have no number.");
    }

    /// <summary>Reads the wanted pictures.</summary>
    public static Animation DecodeAnimation(byte[] file, FrameChoice choice, int? channels) {
        GifDecoder decoder = new(file, onlyFirst: false);
        FrameCollector collector = new(choice, decoder.frames.Count, decoder.height, decoder.width, channels);
        FrameCanvas canvas = new(decoder.height, decoder.width);
        for (int i = 0; i < decoder.frames.Count && !collector.IsComplete; i++) {
            Frame frame = decoder.frames[i];
            float[]? before = frame.Afterwards is Afterwards.Restore ? canvas.Save(frame.Top, frame.Left, frame.Height, frame.Width) : null;
            canvas.Place(decoder.Unpack(frame), frame.Top, frame.Left);
            collector.Add(i, canvas, frame.Seconds);
            if (before is not null) {
                canvas.Restore(before, frame.Top, frame.Left, frame.Height, frame.Width);
            } else if (frame.Afterwards is Afterwards.Clear) {
                canvas.Clear(frame.Top, frame.Left, frame.Height, frame.Width);
            }
        }
        return collector.Finish(decoder.plays);
    }

    private int Short(int start) => BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(start));

    /// <summary>Finds the frames without unpacking them.</summary>
    private void ReadFrames(int position, int sharedPalette, int sharedColors, bool onlyFirst) {
        Afterwards afterwards = Afterwards.Keep;
        int seeThrough = -1;
        float seconds = 0;
        while (true) {
            if (position >= file.Length) {
                throw new InvalidDataException("The GIF file is cut off.");
            }
            switch (file[position++]) {
                case 0x3B:                                              // the end
                    return;
                case 0:                                                 // some programs write a few zeros too many
                    break;
                case 0x21:
                    int kind = file[position++];
                    if (kind is 0xF9 && file[position] >= 4) {
                        int settings = file[position + 1];
                        afterwards = (settings >> 2 & 7) switch { 2 => Afterwards.Clear, 3 => Afterwards.Restore, _ => Afterwards.Keep };
                        seconds = Short(position + 2) / 100f;
                        seeThrough = (settings & 1) is 1 ? file[position + 4] : -1;
                    } else if (kind is 0xFF && file[position] is 11 && file.AsSpan(position + 1).StartsWith("NETSCAPE2.0"u8) && file[position + 12] >= 3 && file[position + 13] is 1) {
                        int again = Short(position + 14);
                        plays = again is 0 ? 0 : again + 1;
                    }
                    position = SkipBlocks(position);
                    break;
                case 0x2C:
                    (int left, int top, int columns, int rows, int layout) = (Short(position), Short(position + 2), Short(position + 4), Short(position + 6), file[position + 8]);
                    position += 9;
                    (int palette, int colors) = (sharedPalette, sharedColors);
                    if ((layout & 0x80) is not 0) {
                        (palette, colors) = (position, 2 << (layout & 7));
                        position += colors * 3;
                    }
                    int symbolBits = file[position++];
                    if (columns is 0 || rows is 0 || symbolBits is < 2 or > 8) {
                        throw new InvalidDataException("A frame of the GIF file is damaged.");
                    }
                    frames.Add(new Frame(top, left, rows, columns, (layout & 0x40) is not 0, palette, colors, symbolBits, position, afterwards, seeThrough, seconds));
                    if (onlyFirst) {
                        return;
                    }
                    (afterwards, seeThrough, seconds) = (Afterwards.Keep, -1, 0);
                    position = SkipBlocks(position);
                    break;
                default:
                    throw new InvalidDataException("The GIF file is damaged.");
            }
        }
    }

    /// <summary>Content is stored in blocks of up to 255 bytes. An empty block is the end.</summary>
    private int SkipBlocks(int position) {
        while (file[position] is not 0) {
            position += file[position] + 1;
        }
        return position + 1;
    }

    /// <summary>Reads the numbers of a frame, row by row from the top.</summary>
    private byte[] UnpackNumbers(Frame frame) {
        ImageFile.CheckSize(frame.Width, frame.Height);
        byte[] packed = new byte[SkipBlocks(frame.Data) - frame.Data], numbers = new byte[frame.Width * frame.Height];
        int length = 0;
        for (int i = frame.Data; file[i] is not 0; i += file[i] + 1) {
            file.AsSpan(i + 1, file[i]).CopyTo(packed.AsSpan(length));
            length += file[i];
        }
        if (LzwReader.Read(packed.AsSpan(0, length), frame.SymbolBits, numbers, highBitFirst: false) < numbers.Length) {
            throw new InvalidDataException("A frame of the GIF file ends too early.");
        }
        if (!frame.IsInterlaced) {
            return numbers;
        }
        // Interlaced frames hold every eighth row first, and the rows between them later.
        byte[] ordered = new byte[numbers.Length];
        int source = 0;
        foreach ((int first, int step) in new[] { (0, 8), (4, 8), (2, 4), (1, 2) }) {
            for (int y = first; y < frame.Height; y += step, source += frame.Width) {
                numbers.AsSpan(source, frame.Width).CopyTo(ordered.AsSpan(y * frame.Width));
            }
        }
        return ordered;
    }

    private Pixels Unpack(Frame frame) {
        byte[] numbers = UnpackNumbers(frame);
        // Numbers without a color are black. Without any palette they are shades of gray.
        float[] colors = new float[256 * 4];
        for (int i = 0; i < 256; i++) {
            for (int channel = 0; channel < 3; channel++) {
                colors[i * 4 + channel] = Pixels.OfByte[frame.Colors is 0 ? i : i < frame.Colors ? file[frame.Palette + i * 3 + channel] : 0];
            }
            colors[i * 4 + 3] = 1;
        }
        if (frame.SeeThrough >= 0) {
            colors.AsSpan(frame.SeeThrough * 4, 4).Clear();
        }
        float[] values = new float[checked(numbers.Length * 4)];
        for (int i = 0; i < numbers.Length; i++) {
            colors.AsSpan(numbers[i] * 4, 4).CopyTo(values.AsSpan(i * 4));
        }
        return new Pixels(values, 4, frame.Height, frame.Width);
    }
}
