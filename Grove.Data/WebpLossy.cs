using System.Buffers.Binary;
using System.Numerics;

namespace Grove.Data;

/// <summary>Reads the lossy kind of WebP, which is a single frame of a VP8 video, described in <see href="https://www.rfc-editor.org/rfc/rfc6386">RFC 6386</see>.</summary>
/// <remarks>The picture consists of blocks of 16 by 16 pixels, with one plane for brightness and two smaller ones for color. Each block is guessed from its neighbours, and the file holds the difference.
/// The step from these planes to colors follows <see href="https://chromium.googlesource.com/webm/libwebp">libwebp</see> (Copyright 2010 Google Inc., BSD licence), so that the pixels are the same.</remarks>
sealed class WebpLossy {
    /// <summary>Kinds of guesses. Blocks of 4 by 4 pixels can use all of them, and larger ones the first four.</summary>
    const int Average = 0, Gradient = 1, Above = 2, Left = 3, LeftDown = 4, RightDown = 5, VerticalRight = 6, VerticalLeft = 7, HorizontalDown = 8, HorizontalUp = 9;

    /// <summary>Kinds of blocks, each with its own probabilities.</summary>
    const int WithoutFirst = 0, Firsts = 1, Color = 2, Whole = 3;

    static ReadOnlySpan<byte> ZigZag => [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

    /// <summary>The group of probabilities for each place, with one more place after the end.</summary>
    static ReadOnlySpan<byte> Bands => [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

    /// <summary>Pixels of one channel, with one more row above, one more column on the left and some room on the right.</summary>
    sealed class Plane {
        public Plane(int width, int height) {
            Stride = width + 8;
            Origin = Stride + 1;
            Pixels = new byte[checked(Stride * (height + 1))];
            // Outside the picture, guesses use 127 above and 129 on the left.
            Pixels.AsSpan(0, Stride).Fill(127);
            for (int y = 0; y < height; y++) {
                Pixels[Origin + y * Stride - 1] = 129;
            }
        }

        public byte[] Pixels { get; }
        public int Stride { get; }
        public int Origin { get; }
    }

    /// <summary>Factors for the first and the other coefficients of each kind of block.</summary>
    readonly record struct Steps(int First, int Other, int FirstsFirst, int FirstsOther, int ColorFirst, int ColorOther);

    /// <summary>How strongly the edges of a block are smoothed.</summary>
    readonly record struct Smoothing(int Level, bool Inside);

    private readonly byte[] probabilities = WebpTables.Coefficients.ToArray();
    private readonly Steps[] steps = new Steps[4];
    private readonly int[] segmentQuality = new int[4];
    private readonly int[] segmentSmoothing = new int[4];
    private readonly byte[] segmentTree = [255, 255, 255];
    private readonly short[] coefficients = new short[25 * 16];
    private readonly int width;
    private readonly int height;
    private readonly int across;
    private readonly int down;
    private readonly Plane bright;
    private readonly Plane blue;
    private readonly Plane red;
    private readonly BoolReader header;
    private readonly BoolReader[] parts;
    private readonly bool hasSegments;
    private readonly bool hasSegmentMap;
    private readonly bool segmentsReplace = true;
    private readonly bool isSimpleFilter;
    private readonly int filterLevel;
    private readonly int sharpness;
    private readonly int filterChange;
    private readonly int filterChangeSmall;
    private readonly int skipProbability;

    private WebpLossy(ReadOnlyMemory<byte> data) {
        (width, height) = ReadSize(data.Span);
        ImageFile.CheckSize(width, height);
        (across, down) = ((width + 15) / 16, (height + 15) / 16);
        ReadOnlySpan<byte> start = data.Span;
        int firstSize = (start[0] | start[1] << 8 | start[2] << 16) >> 5;
        data = data[10..];
        header = new BoolReader(data[..firstSize]);
        data = data[firstSize..];
        header.Flag();                                                  // the color space, which has only one value
        header.Flag();                                                  // whether values may leave the range, which is checked anyway
        hasSegments = header.Flag();
        if (hasSegments) {
            hasSegmentMap = header.Flag();
            if (header.Flag()) {
                segmentsReplace = header.Flag();
                for (int i = 0; i < 4; i++) {
                    segmentQuality[i] = header.OptionalSigned(7);
                }
                for (int i = 0; i < 4; i++) {
                    segmentSmoothing[i] = header.OptionalSigned(6);
                }
            }
            for (int i = 0; i < 3 && hasSegmentMap; i++) {
                segmentTree[i] = header.Flag() ? (byte) header.Number(8) : (byte) 255;
            }
        }
        (isSimpleFilter, filterLevel, sharpness) = (header.Flag(), header.Number(6), header.Number(3));
        if (header.Flag() && header.Flag()) {
            // Only the first number of each four is for pictures, the others are for videos.
            int[] changes = [.. Enumerable.Range(0, 8).Select(_ => header.OptionalSigned(6))];
            (filterChange, filterChangeSmall) = (changes[0], changes[4]);
        }
        parts = SplitParts(data, 1 << header.Number(2));
        ReadSteps();
        header.Flag();                                                  // for videos: whether the probabilities are kept
        ReadOnlySpan<byte> stay = WebpTables.CoefficientsStay;
        for (int i = 0; i < probabilities.Length; i++) {
            if (header.Next(stay[i])) {
                probabilities[i] = (byte) header.Number(8);
            }
        }
        skipProbability = header.Flag() ? header.Number(8) : -1;
        bright = new Plane(across * 16, down * 16);
        (blue, red) = (new Plane(across * 8, down * 8), new Plane(across * 8, down * 8));
    }

    /// <summary>Reads only the size.</summary>
    public static (int Width, int Height) ReadSize(ReadOnlySpan<byte> data) {
        if ((data[0] & 1) is not 0 || data[3] is not 0x9D || data[4] is not 0x01 || data[5] is not 0x2A) {
            throw new InvalidDataException("The WebP file is damaged.");
        }
        return (BinaryPrimitives.ReadUInt16LittleEndian(data[6..]) & 0x3FFF, BinaryPrimitives.ReadUInt16LittleEndian(data[8..]) & 0x3FFF);
    }

    /// <summary>Reads a picture with 3 channels, or 4 if the opacity of each pixel is given.</summary>
    public static Pixels Decode(ReadOnlyMemory<byte> data, byte[]? opacity) {
        WebpLossy decoder = new(data);
        decoder.ReadBlocks();
        return decoder.ToColors(opacity);
    }

    /// <summary>The rows of blocks are spread over up to eight parts.</summary>
    static BoolReader[] SplitParts(ReadOnlyMemory<byte> data, int count) {
        BoolReader[] parts = new BoolReader[count];
        ReadOnlyMemory<byte> sizes = data;
        data = data[(3 * (count - 1))..];
        for (int i = 0; i < count; i++) {
            ReadOnlySpan<byte> size = i < count - 1 ? sizes.Span.Slice(3 * i, 3) : [];
            int length = size.Length > 0 ? size[0] | size[1] << 8 | size[2] << 16 : data.Length;
            parts[i] = new BoolReader(data[..length]);
            data = data[length..];
        }
        return parts;
    }

    private void ReadSteps() {
        int quality = header.Number(7), first = header.OptionalSigned(4), firstsFirst = header.OptionalSigned(4), firstsOther = header.OptionalSigned(4);
        int colorFirst = header.OptionalSigned(4), colorOther = header.OptionalSigned(4);
        for (int i = 0; i < 4; i++) {
            int own = !hasSegments ? quality : segmentsReplace ? segmentQuality[i] : quality + segmentQuality[i];
            steps[i] = new Steps(First(own + first), Other(own), First(own + firstsFirst) * 2, Math.Max(8, Other(own + firstsOther) * 155 / 100),
                                 Math.Min(132, First(own + colorFirst)), Other(own + colorOther));
        }

        static int First(int index) => WebpTables.FirstSteps[Math.Clamp(index, 0, 127)];
        static int Other(int index) => WebpTables.OtherSteps[Math.Clamp(index, 0, 127)];
    }

    /// <summary>Reads and rebuilds all blocks, and smooths their edges afterwards, because guesses use the pixels from before.</summary>
    private void ReadBlocks() {
        Smoothing[] smoothing = new Smoothing[across * down];
        byte[] modesAbove = new byte[across * 4], modesLeft = new byte[4];
        // Whether the blocks above and to the left had coefficients: four for brightness, two for each color, and one for the block of first coefficients.
        byte[] filledAbove = new byte[across * 9], filledLeft = new byte[9];
        Span<byte> modes = stackalloc byte[16];
        for (int row = 0; row < down; row++) {
            BoolReader part = parts[row & (parts.Length - 1)];
            Array.Clear(modesLeft);
            Array.Clear(filledLeft);
            for (int column = 0; column < across; column++) {
                int segment = !hasSegmentMap ? 0 : header.Next(segmentTree[0]) ? 2 + header.Bit(segmentTree[2]) : header.Bit(segmentTree[1]);
                bool isSkipped = skipProbability >= 0 && header.Next(skipProbability);
                bool isSmall = !header.Next(145);
                int mode = ReadModes(isSmall, modes, modesAbove.AsSpan(column * 4, 4), modesLeft);
                int colorMode = !header.Next(142) ? Average : !header.Next(114) ? Above : header.Next(183) ? Gradient : Left;
                bool hasCoefficients = false;
                Span<byte> above = filledAbove.AsSpan(column * 9, 9);
                if (!isSkipped) {
                    hasCoefficients = ReadCoefficients(part, isSmall, steps[segment], above, filledLeft);
                } else {
                    // The mark of the block of first coefficients stays if this block has none.
                    above[..(isSmall ? 8 : 9)].Clear();
                    filledLeft.AsSpan(0, isSmall ? 8 : 9).Clear();
                }
                Rebuild(row, column, isSmall, mode, modes, colorMode, hasCoefficients);
                smoothing[row * across + column] = new Smoothing(LevelOf(segment, isSmall), isSmall || hasCoefficients);
            }
            header.CheckEnd();
            part.CheckEnd();
        }
        if (filterLevel > 0) {
            Smooth(smoothing);
        }
    }

    private int LevelOf(int segment, bool isSmall) {
        int level = !hasSegments ? filterLevel : segmentsReplace ? segmentSmoothing[segment] : filterLevel + segmentSmoothing[segment];
        return Math.Clamp(level + filterChange + (isSmall ? filterChangeSmall : 0), 0, 63);
    }

    /// <summary>Reads how a block is guessed: as a whole, or with a mode for each of 16 small blocks.</summary>
    private int ReadModes(bool isSmall, Span<byte> modes, Span<byte> above, Span<byte> left) {
        if (!isSmall) {
            int mode = header.Next(156) ? header.Next(128) ? Gradient : Left : header.Next(163) ? Above : Average;
            above.Fill((byte) mode);
            left.Fill((byte) mode);
            return mode;
        }
        for (int i = 0; i < 16; i++) {
            ReadOnlySpan<byte> chances = WebpTables.SmallModes.Slice((above[i & 3] * 10 + left[i >> 2]) * 9, 9);
            int mode = !header.Next(chances[0]) ? Average
                     : !header.Next(chances[1]) ? Gradient
                     : !header.Next(chances[2]) ? Above
                     : !header.Next(chances[3]) ? !header.Next(chances[4]) ? Left : header.Next(chances[5]) ? VerticalRight : RightDown
                     : !header.Next(chances[6]) ? LeftDown
                     : !header.Next(chances[7]) ? VerticalLeft
                     : header.Next(chances[8]) ? HorizontalUp : HorizontalDown;
            modes[i] = above[i & 3] = left[i >> 2] = (byte) mode;
        }
        return Average;
    }

    /// <summary>Reads the differences of a block. Returns false if all of them are zero.</summary>
    private bool ReadCoefficients(BoolReader part, bool isSmall, Steps step, Span<byte> above, Span<byte> left) {
        Array.Clear(coefficients);
        bool hasAny = false;
        int kind = Whole, start = 0;
        if (!isSmall) {
            // The first coefficients of the 16 small blocks are packed as a block of their own.
            Span<short> firsts = coefficients.AsSpan(24 * 16, 16);
            int end = ReadBlock(part, Firsts, above[8] + left[8], 0, step.FirstsFirst, step.FirstsOther, firsts);
            above[8] = left[8] = (byte) (end > 0 ? 1 : 0);
            SpreadFirsts(firsts, coefficients);
            (kind, start) = (WithoutFirst, 1);
        }
        for (int i = 0; i < 24; i++) {
            bool isColor = i >= 16;
            // Places in the marks: 0 to 3 for brightness, 4 and 5 for blue, 6 and 7 for red.
            int column = isColor ? 4 + (i - 16) / 4 * 2 + (i & 1) : i & 3, row = isColor ? 4 + (i - 16) / 4 * 2 + (i >> 1 & 1) : i >> 2;
            Span<short> block = coefficients.AsSpan(i * 16, 16);
            int first = isColor ? 0 : start;
            int end = ReadBlock(part, isColor ? Color : kind, above[column] + left[row], first, isColor ? step.ColorFirst : step.First, isColor ? step.ColorOther : step.Other, block);
            above[column] = left[row] = (byte) (end > first ? 1 : 0);
            hasAny |= end > 1 || block[0] is not 0;
        }
        return hasAny;
    }

    /// <summary>Reads the coefficients of 4 by 4 pixels.</summary>
    /// <returns>The place after the last one.</returns>
    private int ReadBlock(BoolReader part, int kind, int context, int place, int first, int other, Span<short> output) {
        ReadOnlySpan<byte> all = probabilities.AsSpan(kind * 8 * 33, 8 * 33), chances = all.Slice(Bands[place] * 33 + context * 11, 11);
        while (place < 16) {
            if (!part.Next(chances[0])) {
                return place;                                           // the rest is zero
            }
            while (!part.Next(chances[1])) {
                if (++place is 16) {
                    return 16;
                }
                chances = all.Slice(Bands[place] * 33, 11);
            }
            int value = 1;
            if (part.Next(chances[2])) {
                value = ReadLarge(part, chances);
            }
            int next = Bands[place + 1] * 33 + (value is 1 ? 11 : 22);
            output[ZigZag[place]] = (short) ((part.Next(128) ? -value : value) * (place > 0 ? other : first));
            chances = all.Slice(next, 11);
            place++;
        }
        return 16;
    }

    private static int ReadLarge(BoolReader part, ReadOnlySpan<byte> chances) {
        if (!part.Next(chances[3])) {
            return !part.Next(chances[4]) ? 2 : 3 + part.Bit(chances[5]);
        }
        if (!part.Next(chances[6])) {
            return !part.Next(chances[7]) ? 5 + part.Bit(159) : 7 + 2 * part.Bit(165) + part.Bit(145);
        }
        int size = part.Bit(chances[8]);
        size = size * 2 + part.Bit(chances[9 + size]);
        ReadOnlySpan<byte> bits = size switch {
            0 => [173, 148, 140], 1 => [176, 155, 140, 135], 2 => [180, 157, 141, 134, 130], _ => [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129]
        };
        int value = 0;
        foreach (byte chance in bits) {
            value = value * 2 + part.Bit(chance);
        }
        return value + 3 + (8 << size);
    }

    /// <summary>Unpacks the first coefficients of the 16 small blocks with a Walsh-Hadamard transform.</summary>
    static void SpreadFirsts(ReadOnlySpan<short> input, Span<short> output) {
        Span<int> half = stackalloc int[16];
        for (int i = 0; i < 4; i++) {
            int a = input[i] + input[12 + i], b = input[4 + i] + input[8 + i], c = input[4 + i] - input[8 + i], d = input[i] - input[12 + i];
            (half[i], half[4 + i], half[8 + i], half[12 + i]) = (a + b, c + d, a - b, d - c);
        }
        for (int i = 0; i < 16; i += 4) {
            int a = half[i] + half[i + 3] + 3, b = half[i + 1] + half[i + 2], c = half[i + 1] - half[i + 2], d = half[i] - half[i + 3] + 3;
            output[i * 16] = (short) ((a + b) >> 3);
            output[(i + 1) * 16] = (short) ((c + d) >> 3);
            output[(i + 2) * 16] = (short) ((a - b) >> 3);
            output[(i + 3) * 16] = (short) ((d - c) >> 3);
        }
    }

    /// <summary>Guesses a block and adds the differences.</summary>
    private void Rebuild(int row, int column, bool isSmall, int mode, ReadOnlySpan<byte> modes, int colorMode, bool hasCoefficients) {
        int place = bright.Origin + row * 16 * bright.Stride + column * 16, stride = bright.Stride;
        if (!isSmall) {
            GuessWhole(bright, place, 16, mode, row, column);
        } else {
            // The small blocks on the right use the pixels above the next large block, in every row of small blocks.
            Span<byte> aboveRight = stackalloc byte[4];
            if (row > 0 && column == across - 1) {
                aboveRight.Fill(bright.Pixels[place - stride + 15]);
            } else {
                bright.Pixels.AsSpan(place - stride + 16, 4).CopyTo(aboveRight);
            }
            Span<byte> edge = stackalloc byte[13];
            for (int i = 0; i < 16; i++) {
                int corner = place + (i >> 2) * 4 * stride + (i & 3) * 4;
                for (int j = 0; j < 4; j++) {
                    edge[j] = bright.Pixels[corner + (3 - j) * stride - 1];
                }
                bright.Pixels.AsSpan(corner - stride - 1, 5).CopyTo(edge[4..]);
                if ((i & 3) is 3) {
                    aboveRight.CopyTo(edge[9..]);
                } else {
                    bright.Pixels.AsSpan(corner - stride + 4, 4).CopyTo(edge[9..]);
                }
                GuessSmall(bright.Pixels.AsSpan(corner), stride, edge, modes[i]);
                if (hasCoefficients) {
                    AddBlock(bright, corner, i);
                }
            }
        }
        for (int i = 0; i < 16 && hasCoefficients && !isSmall; i++) {
            AddBlock(bright, place + (i >> 2) * 4 * stride + (i & 3) * 4, i);
        }
        int colorPlace = blue.Origin + row * 8 * blue.Stride + column * 8;
        GuessWhole(blue, colorPlace, 8, colorMode, row, column);
        GuessWhole(red, colorPlace, 8, colorMode, row, column);
        for (int i = 0; i < 8 && hasCoefficients; i++) {
            AddBlock(i < 4 ? blue : red, colorPlace + (i >> 1 & 1) * 4 * blue.Stride + (i & 1) * 4, 16 + i);
        }
    }

    private static void GuessWhole(Plane plane, int place, int size, int mode, int row, int column) {
        (byte[] pixels, int stride) = (plane.Pixels, plane.Stride);
        ReadOnlySpan<byte> above = pixels.AsSpan(place - stride, size);
        if (mode is Average) {
            // Only neighbours inside the picture count.
            int sum = 0, count = 0;
            for (int i = 0; i < size; i++) {
                sum += (row > 0 ? above[i] : 0) + (column > 0 ? pixels[place + i * stride - 1] : 0);
            }
            count = (row > 0 ? size : 0) + (column > 0 ? size : 0);
            byte value = (byte) (count is 0 ? 128 : (sum + count / 2) / count);
            for (int y = 0; y < size; y++) {
                pixels.AsSpan(place + y * stride, size).Fill(value);
            }
            return;
        }
        int corner = pixels[place - stride - 1];
        for (int y = 0; y < size; y++) {
            Span<byte> target = pixels.AsSpan(place + y * stride, size);
            int left = pixels[place + y * stride - 1];
            if (mode is Above) {
                above.CopyTo(target);
            } else if (mode is Left) {
                target.Fill((byte) left);
            } else {
                for (int x = 0; x < size; x++) {
                    target[x] = ToByte(left + above[x] - corner);
                }
            }
        }
    }

    /// <summary>Guesses 4 by 4 pixels from the 13 pixels around them.</summary>
    /// <param name="target">The first pixel and everything after it.</param>
    /// <param name="stride">Distance between rows.</param>
    /// <param name="edge">The pixels on the left from bottom to top, the corner, and eight pixels above from left to right.</param>
    /// <param name="mode">How to guess.</param>
    private static void GuessSmall(Span<byte> target, int stride, ReadOnlySpan<byte> edge, int mode) {
        const int Corner = 4, Top = 5;
        switch (mode) {
            case Average:
                int sum = 4;
                for (int i = 0; i < 4; i++) {
                    sum += edge[i] + edge[Top + i];
                }
                for (int y = 0; y < 4; y++) {
                    target.Slice(y * stride, 4).Fill((byte) (sum >> 3));
                }
                break;
            case Gradient:
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        target[y * stride + x] = ToByte(edge[3 - y] + edge[Top + x] - edge[Corner]);
                    }
                }
                break;
            case Above:
                for (int x = 0; x < 4; x++) {
                    byte value = Three(edge, Top + x);
                    target[x] = target[stride + x] = target[2 * stride + x] = target[3 * stride + x] = value;
                }
                break;
            case Left:
                for (int y = 0; y < 4; y++) {
                    target.Slice(y * stride, 4).Fill(y < 3 ? Three(edge, 3 - y) : (byte) ((edge[1] + 3 * edge[0] + 2) >> 2));
                }
                break;
            case LeftDown:
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        target[y * stride + x] = x + y < 6 ? Three(edge, Top + 1 + x + y) : (byte) ((edge[Top + 6] + 3 * edge[Top + 7] + 2) >> 2);
                    }
                }
                break;
            case RightDown:
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        target[y * stride + x] = Three(edge, Corner + x - y);
                    }
                }
                break;
            case VerticalRight:
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        int place = 2 * x - y;
                        target[y * stride + x] = place < 0 ? Three(edge, Corner + 1 + place) : (place & 1) is 0 ? Two(edge, Corner + place / 2) : Three(edge, Corner + (place + 1) / 2);
                    }
                }
                break;
            case VerticalLeft:
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        int place = Top + x + y / 2;
                        target[y * stride + x] = (y & 1) is 0 ? Two(edge, place) : Three(edge, place + 1);
                    }
                }
                // The last two do not follow the pattern.
                target[2 * stride + 3] = Three(edge, Top + 5);
                target[3 * stride + 3] = Three(edge, Top + 6);
                break;
            case HorizontalDown:
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        int place = 2 * y - x;
                        target[y * stride + x] = place < 0 ? Three(edge, Corner - 1 - place) : (place & 1) is 0 ? Two(edge, 3 - place / 2) : Three(edge, 3 - place / 2);
                    }
                }
                break;
            default:
                for (int y = 0; y < 4; y++) {
                    for (int x = 0; x < 4; x++) {
                        int place = x + 2 * y;
                        target[y * stride + x] = place > 5 ? edge[0] : place is 5 ? (byte) ((edge[1] + 3 * edge[0] + 2) >> 2)
                                               : (place & 1) is 0 ? Two(edge, 2 - place / 2) : Three(edge, 2 - place / 2);
                    }
                }
                break;
        }

        static byte Three(ReadOnlySpan<byte> edge, int middle) => (byte) ((edge[middle - 1] + 2 * edge[middle] + edge[middle + 1] + 2) >> 2);
        static byte Two(ReadOnlySpan<byte> edge, int first) => (byte) ((edge[first] + edge[first + 1] + 1) >> 1);
    }

    static byte ToByte(int value) => (byte) Math.Clamp(value, 0, 255);

    /// <summary>Turns the coefficients of 4 by 4 pixels into differences and adds them.</summary>
    private void AddBlock(Plane plane, int place, int index) {
        ReadOnlySpan<short> input = coefficients.AsSpan(index * 16, 16);
        if (input.IndexOfAnyExcept((short) 0) < 0) {
            return;
        }
        Span<int> half = stackalloc int[16];
        for (int i = 0; i < 4; i++) {
            int a = input[i] + input[8 + i], b = input[i] - input[8 + i];
            int c = (input[4 + i] * 35468 >> 16) - input[12 + i] - (input[12 + i] * 20091 >> 16), d = input[4 + i] + (input[4 + i] * 20091 >> 16) + (input[12 + i] * 35468 >> 16);
            (half[i], half[4 + i], half[8 + i], half[12 + i]) = (a + d, b + c, b - c, a - d);
        }
        for (int y = 0; y < 4; y++) {
            Span<byte> target = plane.Pixels.AsSpan(place + y * plane.Stride, 4);
            (int first, int second, int third, int fourth) = (half[y * 4], half[y * 4 + 1], half[y * 4 + 2], half[y * 4 + 3]);
            int a = first + third + 4, b = first - third + 4;
            int c = (second * 35468 >> 16) - fourth - (fourth * 20091 >> 16), d = second + (second * 20091 >> 16) + (fourth * 35468 >> 16);
            target[0] = ToByte(target[0] + ((a + d) >> 3));
            target[1] = ToByte(target[1] + ((b + c) >> 3));
            target[2] = ToByte(target[2] + ((b - c) >> 3));
            target[3] = ToByte(target[3] + ((a - d) >> 3));
        }
    }

    /// <summary>Smooths the edges between blocks, which the compression makes visible.</summary>
    private void Smooth(Smoothing[] smoothing) {
        for (int row = 0; row < down; row++) {
            for (int column = 0; column < across; column++) {
                (int level, bool inside) = smoothing[row * across + column];
                if (level is 0) {
                    continue;
                }
                int inner = level;
                if (sharpness > 0) {
                    inner = Math.Min(level >> (sharpness > 4 ? 2 : 1), 9 - sharpness);
                }
                inner = Math.Max(inner, 1);
                int edge = 2 * level + inner, rough = level >= 40 ? 2 : level >= 15 ? 1 : 0;
                foreach (Plane plane in isSimpleFilter ? [bright] : new[] { bright, blue, red }) {
                    int size = plane == bright ? 16 : 8, stride = plane.Stride, place = plane.Origin + row * size * stride + column * size;
                    // First the left edge and the edges inside from left to right, then the same from top to bottom.
                    for (int turn = 0; turn < 2; turn++) {
                        (int over, int along) = turn is 0 ? (1, stride) : (stride, 1);
                        if ((turn is 0 ? column : row) > 0) {
                            SmoothEdge(plane.Pixels, place, over, along, size, edge + 4, inner, rough, isOuter: true);
                        }
                        for (int i = 4; i < size && inside; i += 4) {
                            SmoothEdge(plane.Pixels, place + i * over, over, along, size, edge, inner, rough, isOuter: false);
                        }
                    }
                }
            }
        }
    }

    /// <summary>Smooths one edge.</summary>
    /// <param name="pixels">The plane.</param>
    /// <param name="place">First pixel after the edge.</param>
    /// <param name="over">Step to the next pixel across the edge.</param>
    /// <param name="along">Step to the next pixel along the edge.</param>
    /// <param name="length">Pixels along the edge.</param>
    /// <param name="limit">A larger difference at the edge belongs to the picture and stays.</param>
    /// <param name="inner">The same for the differences next to the edge.</param>
    /// <param name="rough">With a larger difference next to the edge, only the two pixels at the edge are changed.</param>
    /// <param name="isOuter">True between large blocks, where more pixels are changed.</param>
    private void SmoothEdge(byte[] pixels, int place, int over, int along, int length, int limit, int inner, int rough, bool isOuter) {
        for (int i = 0; i < length; i++, place += along) {
            int p1 = pixels[place - 2 * over], p0 = pixels[place - over], q0 = pixels[place], q1 = pixels[place + over];
            if (4 * Math.Abs(p0 - q0) + Math.Abs(p1 - q1) > 2 * limit + 1) {
                continue;
            }
            bool isRough = isSimpleFilter;
            int p2 = 0, q2 = 0;
            if (!isSimpleFilter) {
                p2 = pixels[place - 3 * over];
                q2 = pixels[place + 2 * over];
                if (Math.Abs(pixels[place - 4 * over] - p2) > inner || Math.Abs(p2 - p1) > inner || Math.Abs(p1 - p0) > inner
                    || Math.Abs(pixels[place + 3 * over] - q2) > inner || Math.Abs(q2 - q1) > inner || Math.Abs(q1 - q0) > inner) {
                    continue;
                }
                isRough = Math.Abs(p1 - p0) > rough || Math.Abs(q1 - q0) > rough;
            }
            int difference = 3 * (q0 - p0);
            if (isRough || isOuter) {
                difference = Signed(difference + Signed(p1 - q1));
            }
            if (isOuter && !isRough) {
                int large = (27 * difference + 63) >> 7, middle = (18 * difference + 63) >> 7, small = (9 * difference + 63) >> 7;
                pixels[place - 3 * over] = ToByte(p2 + small);
                pixels[place - 2 * over] = ToByte(p1 + middle);
                pixels[place - over] = ToByte(p0 + large);
                pixels[place] = ToByte(q0 - large);
                pixels[place + over] = ToByte(q1 - middle);
                pixels[place + 2 * over] = ToByte(q2 - small);
                continue;
            }
            int after = Signed(difference + 4) >> 3;
            pixels[place - over] = ToByte(p0 + (Signed(difference + 3) >> 3));
            pixels[place] = ToByte(q0 - after);
            if (!isRough) {
                int half = (after + 1) >> 1;
                pixels[place - 2 * over] = ToByte(p1 + half);
                pixels[place + over] = ToByte(q1 - half);
            }
        }

        static int Signed(int value) => Math.Clamp(value, -128, 127);
    }

    /// <summary>Joins the planes. The two color planes have half the size, so each pixel mixes the four nearest values, 9 to 3 to 3 to 1.</summary>
    private Pixels ToColors(byte[]? opacity) {
        int channels = opacity is null ? 3 : 4, lastColumn = (width + 1) / 2 - 1, lastRow = (height + 1) / 2 - 1;
        float[] values = new float[checked(width * height * channels)], ofByte = Pixels.OfByte;
        int[] blues = new int[width], reds = new int[width];
        for (int y = 0; y < height; y++) {
            int near = y / 2, far = Math.Clamp(near + ((y & 1) is 0 ? -1 : 1), 0, lastRow);
            MixRow(blue, near, far, lastColumn, blues);
            MixRow(red, near, far, lastColumn, reds);
            ReadOnlySpan<byte> row = bright.Pixels.AsSpan(bright.Origin + y * bright.Stride, width);
            Span<float> target = values.AsSpan(y * width * channels, width * channels);
            for (int x = 0, i = 0; x < row.Length; x++, i += channels) {
                // Whole numbers with 14 bits for the fraction, as libwebp does it.
                int light = row[x] * 19077 >> 8, u = blues[x], v = reds[x];
                target[i] = ofByte[ToByte(light + (v * 26149 >> 8) - 14234 >> 6)];
                target[i + 1] = ofByte[ToByte(light - (u * 6419 >> 8) - (v * 13320 >> 8) + 8708 >> 6)];
                target[i + 2] = ofByte[ToByte(light + (u * 33050 >> 8) - 17685 >> 6)];
                if (opacity is not null) {
                    target[i + 3] = ofByte[opacity[y * width + x]];
                }
            }
        }
        return new Pixels(values, channels, height, width);
    }

    static void MixRow(Plane plane, int near, int far, int lastColumn, int[] output) {
        ReadOnlySpan<byte> nearRow = plane.Pixels.AsSpan(plane.Origin + near * plane.Stride, lastColumn + 1), farRow = plane.Pixels.AsSpan(plane.Origin + far * plane.Stride, lastColumn + 1);
        int before = 3 * nearRow[0] + farRow[0];
        for (int column = 0; column <= lastColumn; column++) {
            int here = 3 * nearRow[column] + farRow[column], after = column < lastColumn ? 3 * nearRow[column + 1] + farRow[column + 1] : here;
            output[2 * column] = (3 * here + before + 8) >> 4;
            if (2 * column + 1 < output.Length) {
                output[2 * column + 1] = (3 * here + after + 8) >> 4;
            }
            before = here;
        }
    }

    /// <summary>Reads single decisions that were packed by how likely they are.</summary>
    sealed class BoolReader(ReadOnlyMemory<byte> data) {
        private int position;
        private int missing;
        private ulong value;
        private int count = -8;                                         // bits after the eight that decide
        private uint range = 255;

        private void Fill() {
            ReadOnlySpan<byte> bytes = data.Span;
            while (count <= 40) {
                if (position < bytes.Length) {
                    value = value << 8 | bytes[position++];
                } else {
                    value <<= 8;
                    missing++;
                }
                count += 8;
            }
        }

        /// <summary>Reads a decision.</summary>
        /// <param name="chance">How likely it is false, from 0 to 255.</param>
        public bool Next(int chance) {
            if (count < 0) {
                Fill();
            }
            uint split = 1 + ((range - 1) * (uint) chance >> 8);
            ulong limit = (ulong) split << count;
            bool isSet = value >= limit;
            if (isSet) {
                range -= split;
                value -= limit;
            } else {
                range = split;
            }
            int shift = BitOperations.LeadingZeroCount(range) - 24;
            range <<= shift;
            count -= shift;
            return isSet;
        }

        public int Bit(int chance) => Next(chance) ? 1 : 0;

        public bool Flag() => Next(128);

        /// <summary>Reads a number, the highest bit first.</summary>
        public int Number(int bits) {
            int number = 0;
            for (int i = 0; i < bits; i++) {
                number = number * 2 + Bit(128);
            }
            return number;
        }

        /// <summary>Reads a number with a sign, or 0 if the file leaves it out.</summary>
        public int OptionalSigned(int bits) {
            if (!Flag()) {
                return 0;
            }
            int number = Number(bits);
            return Flag() ? -number : number;
        }

        /// <summary>The last decisions may need a few bits after the end, which are zero. More than that means that something is missing.</summary>
        public void CheckEnd() {
            if (missing * 8 - count > 24) {
                throw new InvalidDataException("The WebP file ends too early.");
            }
        }
    }
}
