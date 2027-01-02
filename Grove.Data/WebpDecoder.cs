using System.Buffers.Binary;

namespace Grove.Data;

/// <summary>Reads WebP files. They hold one picture or the frames of an animation, each in the lossy or the lossless kind, and the opacity of lossy ones on its own.</summary>
sealed class WebpDecoder {
    /// <summary>One picture, or a part of it in an animation.</summary>
    sealed class Frame {
        public int Top { get; init; }
        public int Left { get; init; }
        public int Height { get; set; }
        public int Width { get; set; }
        public float Seconds { get; init; }
        public bool Replaces { get; init; }
        public bool IsClearedAfter { get; init; }
        public bool IsLossless { get; set; }
        public ReadOnlyMemory<byte>? Data { get; set; }
        public ReadOnlyMemory<byte>? Opacity { get; set; }
    }

    private readonly List<Frame> frames = [];
    private readonly int width;
    private readonly int height;
    private readonly int plays = 1;
    private readonly int orientation = 1;
    private readonly bool isAnimated;

    private WebpDecoder(byte[] file) {
        int size = BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(4));
        if (size < 4 || size > file.Length - 8) {
            throw new InvalidDataException("The WebP file is cut off.");
        }
        Frame still = new();
        foreach ((string name, ReadOnlyMemory<byte> content) in Chunks(file.AsMemory(12, size - 4))) {
            ReadOnlySpan<byte> bytes = content.Span;
            switch (name) {
                case "VP8X":
                    isAnimated = (bytes[0] & 2) is not 0;
                    (width, height) = (Number(bytes[4..]) + 1, Number(bytes[7..]) + 1);
                    break;
                case "ANIM":
                    plays = BinaryPrimitives.ReadUInt16LittleEndian(bytes[4..]);
                    break;
                case "ANMF" when isAnimated:
                    Frame frame = new() {
                        Left = Number(bytes) * 2, Top = Number(bytes[3..]) * 2, Width = Number(bytes[6..]) + 1, Height = Number(bytes[9..]) + 1,
                        Seconds = Number(bytes[12..]) / 1000f, Replaces = (bytes[15] & 2) is not 0, IsClearedAfter = (bytes[15] & 1) is not 0
                    };
                    foreach ((string part, ReadOnlyMemory<byte> data) in Chunks(content[16..])) {
                        SetData(frame, part, data);
                    }
                    frames.Add(frame);
                    break;
                case "EXIF":
                    orientation = JpegDecoder.ReadOrientation(bytes.StartsWith("Exif\0\0"u8) ? bytes[6..] : bytes);
                    break;
                default:
                    SetData(still, name, content);
                    break;
            }
        }
        if (!isAnimated) {
            frames = [still];
        }
        if (frames.Count is 0 || frames.Exists(frame => frame.Data is null)) {
            throw new InvalidDataException("The WebP file has no image.");
        }
        foreach (Frame frame in frames) {
            (int Width, int Height) stored = frame.IsLossless ? WebpLossless.ReadHeader(frame.Data!.Value) is var head ? (head.Width, head.Height) : default : WebpLossy.ReadSize(frame.Data!.Value.Span);
            if (!isAnimated) {
                (frame.Width, frame.Height) = stored;
                (width, height) = width is 0 ? stored : (width, height);
            }
            if (stored != (frame.Width, frame.Height) || (long) frame.Left + frame.Width > width || (long) frame.Top + frame.Height > height || (!isAnimated && stored != (width, height))) {
                throw new InvalidDataException("The sizes in the WebP file do not fit together.");
            }
        }
        ImageFile.CheckSize(width, height);
    }

    /// <summary>WebP files start like other RIFF files, such as WAV.</summary>
    public static bool Matches(byte[] file) => file.AsSpan().StartsWith("RIFF"u8) && file.AsSpan(4).Length >= 8 && file.AsSpan(8).StartsWith("WEBP"u8);

    /// <summary>Reads the picture, or the first one of an animation.</summary>
    public static Pixels Decode(byte[] file) {
        WebpDecoder decoder = new(file);
        Frame first = decoder.frames[0];
        if (!decoder.isAnimated) {
            return Unpack(first).Turn(decoder.orientation);
        }
        FrameCanvas canvas = new(decoder.height, decoder.width);
        canvas.Place(Unpack(first), first.Top, first.Left, first.Replaces);
        return canvas.ToPixels();
    }

    /// <summary>Reads the wanted pictures.</summary>
    public static Animation DecodeAnimation(byte[] file, FrameChoice choice, int? channels) {
        WebpDecoder decoder = new(file);
        if (!decoder.isAnimated) {
            return ImageFile.Still(Decode(file), choice, channels);
        }
        FrameCollector collector = new(choice, decoder.frames.Count, decoder.height, decoder.width, channels);
        FrameCanvas canvas = new(decoder.height, decoder.width);
        for (int i = 0; i < decoder.frames.Count && !collector.IsComplete; i++) {
            Frame frame = decoder.frames[i];
            canvas.Place(Unpack(frame), frame.Top, frame.Left, frame.Replaces);
            collector.Add(i, canvas, frame.Seconds);
            if (frame.IsClearedAfter) {
                canvas.Clear(frame.Top, frame.Left, frame.Height, frame.Width);
            }
        }
        return collector.Finish(decoder.plays);
    }

    static int Number(ReadOnlySpan<byte> bytes) => bytes[0] | bytes[1] << 8 | bytes[2] << 16;

    /// <summary>Splits a file or a frame into its parts.</summary>
    static IEnumerable<(string Name, ReadOnlyMemory<byte> Content)> Chunks(ReadOnlyMemory<byte> data) {
        while (data.Length >= 8) {
            int length = BinaryPrimitives.ReadInt32LittleEndian(data.Span[4..]);
            if (length < 0 || length > data.Length - 8) {
                throw new InvalidDataException("The WebP file ends too early.");
            }
            yield return (System.Text.Encoding.Latin1.GetString(data.Span[..4]), data.Slice(8, length));
            data = data[Math.Min(data.Length, 8 + length + (length & 1))..];       // parts start at even places
        }
    }

    static void SetData(Frame frame, string name, ReadOnlyMemory<byte> content) {
        if (name is "ALPH") {
            frame.Opacity ??= content;
        } else if (name is "VP8 " or "VP8L" && frame.Data is null) {
            (frame.Data, frame.IsLossless) = (content, name is "VP8L");
        }
    }

    static Pixels Unpack(Frame frame) {
        ImageFile.CheckSize(frame.Width, frame.Height);
        if (!frame.IsLossless) {
            return WebpLossy.Decode(frame.Data!.Value, frame.Opacity is ReadOnlyMemory<byte> opacity ? UnpackOpacity(opacity, frame.Width, frame.Height) : null);
        }
        uint[] pixels = WebpLossless.Decode(frame.Data!.Value);
        int channels = WebpLossless.ReadHeader(frame.Data.Value).HasOpacity ? 4 : 3;
        float[] values = new float[checked(pixels.Length * channels)];
        for (int i = 0, place = 0; i < pixels.Length; i++, place += channels) {
            uint pixel = pixels[i];
            values[place] = Pixels.OfByte[pixel >> 16 & 0xFF];
            values[place + 1] = Pixels.OfByte[pixel >> 8 & 0xFF];
            values[place + 2] = Pixels.OfByte[pixel & 0xFF];
            if (channels is 4) {
                values[place + 3] = Pixels.OfByte[pixel >> 24];
            }
        }
        return new Pixels(values, channels, frame.Height, frame.Width);
    }

    /// <summary>Reads the opacity of a lossy picture. Each value can be stored as the difference from its neighbours.</summary>
    static byte[] UnpackOpacity(ReadOnlyMemory<byte> content, int width, int height) {
        int settings = content.Span[0], packing = settings & 3, filter = settings >> 2 & 3;
        content = content[1..];
        byte[] values = packing switch {
            0 => content.Span[..(width * height)].ToArray(),
            1 => Array.ConvertAll(WebpLossless.Decode(content, width, height), pixel => (byte) (pixel >> 8)),
            _ => throw new InvalidDataException("The WebP file is damaged.")
        };
        for (int i = 1; i < values.Length && filter > 0; i++) {
            (int x, int y) = (i % width, i / width);
            int left = x > 0 ? values[i - 1] : 0, above = y > 0 ? values[i - width] : 0;
            values[i] += (byte) (y is 0 ? left : x is 0 ? above : filter is 1 ? left : filter is 2 ? above : Math.Clamp(left + above - values[i - width - 1], 0, 255));
        }
        return values;
    }
}
