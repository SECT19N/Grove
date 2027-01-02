using System.Numerics;
using System.Runtime.CompilerServices;

namespace Grove.Data;

/// <summary>Reads the lossless kind of WebP, described in <see href="https://www.rfc-editor.org/rfc/rfc9649">RFC 9649</see>. It also holds the opacity of lossy files. Each pixel is one number with opacity, red, green and blue from the highest to the lowest byte.</summary>
sealed class WebpLossless {
    /// <summary>A change that made the picture easier to pack, and that must be undone.</summary>
    enum Change { Guess, Colors, Green, Palette }

    readonly record struct Step(Change Change, int Width, int BlockBits, uint[] Data);

    const int LengthCodes = 24, DistanceCodes = 40;

    private readonly ReadOnlyMemory<byte> data;
    private int position;
    private ulong bits;
    private int bitCount;

    private WebpLossless(ReadOnlyMemory<byte> data) => this.data = data;

    /// <summary>Reads only the size.</summary>
    public static (int Width, int Height, bool HasOpacity) ReadHeader(ReadOnlyMemory<byte> data) => new WebpLossless(data).ReadStart();

    /// <summary>Reads a picture that starts with its size.</summary>
    public static uint[] Decode(ReadOnlyMemory<byte> data) {
        WebpLossless decoder = new(data);
        (int width, int height, _) = decoder.ReadStart();
        ImageFile.CheckSize(width, height);
        return decoder.ReadPicture(width, height);
    }

    /// <summary>Reads a picture of known size, as the opacity of lossy files is stored.</summary>
    public static uint[] Decode(ReadOnlyMemory<byte> data, int width, int height) => new WebpLossless(data).ReadPicture(width, height);

    private (int Width, int Height, bool HasOpacity) ReadStart() {
        if (Bits(8) is not 0x2F) {
            throw new InvalidDataException("The WebP file is damaged.");
        }
        (int width, int height, bool hasOpacity) = (Bits(14) + 1, Bits(14) + 1, Bits(1) is 1);
        return Bits(3) is 0 ? (width, height, hasOpacity) : throw new NotSupportedException("This version of lossless WebP is not supported.");
    }

    private void Fill() {
        ReadOnlySpan<byte> bytes = data.Span;
        while (bitCount <= 56) {
            // The end is checked when bits are used, not when they are fetched.
            bits |= (position < bytes.Length ? (ulong) bytes[position] : 0) << bitCount;
            position++;
            bitCount += 8;
        }
    }

    private void Skip(int count) {
        bits >>= count;
        bitCount -= count;
    }

    /// <summary>Reads a number of up to 18 bits, the lowest bit first.</summary>
    private int Bits(int count) {
        if (bitCount < count) {
            Fill();
        }
        int value = (int) (bits & ((1UL << count) - 1));
        Skip(count);
        return value;
    }

    private void CheckEnd() {
        if (position - bitCount / 8 > data.Length) {
            throw new InvalidDataException("The WebP file ends too early.");
        }
    }

    static int BlocksFor(int size, int blockBits) => (size + (1 << blockBits) - 1) >> blockBits;

    private uint[] ReadPicture(int width, int height) {
        List<Step> steps = [];
        int stored = width;
        while (Bits(1) is 1) {
            Change change = (Change) Bits(2);
            if (steps.Any(step => step.Change == change)) {
                throw new InvalidDataException("The WebP file changes the picture twice in the same way.");
            }
            if (change is Change.Guess or Change.Colors) {
                int blockBits = Bits(3) + 2;
                steps.Add(new Step(change, stored, blockBits, ReadPixels(BlocksFor(stored, blockBits), BlocksFor(height, blockBits), isMain: false)));
            } else if (change is Change.Palette) {
                int colors = Bits(8) + 1, together = colors <= 2 ? 3 : colors <= 4 ? 2 : colors <= 16 ? 1 : 0;
                uint[] palette = ReadPixels(colors, 1, isMain: false);
                for (int i = 1; i < colors; i++) {
                    palette[i] = Add(palette[i], palette[i - 1]);
                }
                Array.Resize(ref palette, 256);                         // numbers without a color are see-through
                steps.Add(new Step(change, stored, together, palette));
                stored = BlocksFor(stored, together);
            } else {
                steps.Add(new Step(change, stored, 0, []));
            }
        }
        uint[] pixels = ReadPixels(stored, height, isMain: true);
        for (int i = steps.Count - 1; i >= 0; i--) {
            switch (steps[i].Change) {
                case Change.Guess:
                    AddGuesses(pixels, steps[i], height);
                    break;
                case Change.Colors:
                    AddColors(pixels, steps[i], height);
                    break;
                case Change.Green:
                    for (int place = 0; place < pixels.Length; place++) {
                        uint green = pixels[place] >> 8 & 0xFF;
                        pixels[place] = Add(pixels[place], green << 16 | green);
                    }
                    break;
                default:
                    pixels = LookUp(pixels, steps[i], height);
                    break;
            }
        }
        return pixels;
    }

    /// <summary>The codes for one part of the picture: green with lengths and recent colors, red, blue, opacity, and distances.</summary>
    readonly record struct Codes(Code Green, Code Red, Code Blue, Code Opacity, Code Distance);

    /// <summary>Reads a picture without its changes. The main one can use other codes in each part.</summary>
    private uint[] ReadPixels(int width, int height, bool isMain) {
        int recentBits = Bits(1) is 1 ? Bits(4) : 0;
        if (recentBits > 11) {
            throw new InvalidDataException("The WebP file is damaged.");
        }
        uint[] parts = [], recent = recentBits > 0 ? new uint[1 << recentBits] : [];
        int partBits = 0, partsAcross = 0, groupCount = 1;
        if (isMain && Bits(1) is 1) {
            partBits = Bits(3) + 2;
            partsAcross = BlocksFor(width, partBits);
            parts = ReadPixels(partsAcross, BlocksFor(height, partBits), isMain: false);
            for (int i = 0; i < parts.Length; i++) {
                parts[i] = parts[i] >> 8 & 0xFFFF;
                groupCount = Math.Max(groupCount, (int) parts[i] + 1);
            }
        }
        Codes[] groups = new Codes[groupCount];
        for (int i = 0; i < groups.Length; i++) {
            groups[i] = new Codes(ReadCode(256 + LengthCodes + recent.Length), ReadCode(256), ReadCode(256), ReadCode(256), ReadCode(DistanceCodes));
            CheckEnd();
        }
        uint[] pixels = new uint[checked(width * height)];
        Codes codes = groups[0];
        int partMask = (1 << partBits) - 1, place = 0, x = 0, y = 0;
        while (place < pixels.Length) {
            if (parts.Length > 0 && (x & partMask) is 0) {
                codes = groups[parts[(y >> partBits) * partsAcross + (x >> partBits)]];
            }
            if (bitCount < 48) {
                Fill();
            }
            int symbol = Next(codes.Green);
            if (symbol < 256) {
                int red = Next(codes.Red);
                if (bitCount < 32) {
                    Fill();
                }
                int blue = Next(codes.Blue), opacity = Next(codes.Opacity);
                Keep((uint) (opacity << 24 | red << 16 | symbol << 8 | blue));
                x++;
            } else if (symbol < 256 + LengthCodes) {
                int length = ReadLength(symbol - 256), distance = ReadLength(Next(codes.Distance));
                if (distance > 120) {
                    distance -= 120;
                } else {
                    ReadOnlySpan<sbyte> nearby = WebpTables.Nearby.Slice((distance - 1) * 2, 2);
                    distance = Math.Max(1, nearby[0] + nearby[1] * width);
                }
                if (distance > place || length > pixels.Length - place) {
                    throw new InvalidDataException("The WebP file is damaged.");
                }
                for (int i = 0; i < length; i++) {
                    Keep(pixels[place - distance]);
                }
                x += length;
                if (parts.Length > 0 && x < width && (x & partMask) is not 0) {
                    codes = groups[parts[(y >> partBits) * partsAcross + (x >> partBits)]];
                }
            } else {
                Keep(recent[symbol - 256 - LengthCodes]);
                x++;
            }
            if (x >= width) {
                CheckEnd();
                y += x / width;
                x %= width;
                if (parts.Length > 0 && place < pixels.Length) {
                    codes = groups[parts[(y >> partBits) * partsAcross + (x >> partBits)]];
                }
            }
        }
        CheckEnd();
        return pixels;

        void Keep(uint pixel) {
            pixels[place++] = pixel;
            if (recentBits > 0) {
                recent[0x1E35A7BD * pixel >> (32 - recentBits)] = pixel;
            }
        }
    }

    /// <summary>Large numbers are stored as a code for their size and some bits.</summary>
    private int ReadLength(int code) {
        if (code < 4) {
            return code + 1;
        }
        int extra = (code - 2) >> 1;
        return ((2 + (code & 1)) << extra) + Bits(extra) + 1;
    }

    /// <summary>A code where common symbols take fewer bits. Codes of up to eight bits are looked up at once, and longer ones are followed bit by bit.</summary>
    sealed class Code {
        public const int FastBits = 8, MostBits = 15;

        /// <summary>For each start: the symbol times 16, and the number of bits, or 0 if the code is longer.</summary>
        public readonly ushort[] Fast;
        public readonly int Mask;
        public readonly int[] First = [];
        public readonly int[] Ends = [];
        public readonly ushort[] Symbols = [];

        /// <summary>A code with only one symbol takes no bits at all.</summary>
        public Code(int symbol) => Fast = [(ushort) (symbol << 4)];

        public Code(ReadOnlySpan<byte> lengths) {
            int[] counts = new int[MostBits + 1];
            foreach (byte length in lengths) {
                counts[length]++;
            }
            counts[0] = 0;
            int longest = MostBits;
            while (longest > 0 && counts[longest] is 0) {
                longest--;
            }
            (First, Ends, Symbols) = (new int[longest + 1], new int[longest + 1], new ushort[counts.Sum()]);
            int[] next = new int[longest + 1];
            int code = 0, index = 0;
            for (int length = 1; length <= longest; length++) {
                code <<= 1;
                next[length] = index;
                First[length] = index - code;                           // place in the list of symbols, minus the code
                code += counts[length];
                index += counts[length];
                Ends[length] = code;
            }
            if (code != 1 << longest) {
                throw new InvalidDataException("A code table of the WebP file is damaged.");
            }
            for (int symbol = 0; symbol < lengths.Length; symbol++) {
                if (lengths[symbol] > 0) {
                    Symbols[next[lengths[symbol]]++] = (ushort) symbol;
                }
            }
            int fastBits = Math.Min(longest, FastBits);
            Fast = new ushort[1 << fastBits];
            Mask = Fast.Length - 1;
            for (int length = 1; length <= fastBits; length++) {
                for (int value = Ends[length] - counts[length]; value < Ends[length]; value++) {
                    // Bits come in the other order than in the code.
                    int start = 0;
                    for (int bit = 0; bit < length; bit++) {
                        start |= (value >> bit & 1) << (length - 1 - bit);
                    }
                    for (int i = start; i < Fast.Length; i += 1 << length) {
                        Fast[i] = (ushort) (Symbols[First[length] + value] << 4 | length);
                    }
                }
            }
        }

        public bool IsSingle => Mask is 0;
    }

    /// <summary>Reads a symbol. At least 15 bits must be there.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int Next(Code code) {
        int found = code.Fast[(int) bits & code.Mask], length = found & 15;
        if (length is 0 && !code.IsSingle) {
            return NextLong(code);
        }
        bits >>= length;
        bitCount -= length;
        return found >> 4;
    }

    private int NextLong(Code code) {
        int value = 0;
        for (int length = 1; length < code.Ends.Length; length++) {
            value = value << 1 | (int) (bits >> (length - 1) & 1);
            if (length > Code.FastBits && value < code.Ends[length]) {
                Skip(length);
                return code.Symbols[code.First[length] + value];
            }
        }
        throw new InvalidDataException("The WebP file is damaged.");
    }

    private Code ReadCode(int symbols) {
        Span<byte> lengths = stackalloc byte[256 + LengthCodes + 2048];
        lengths = lengths[..symbols];
        lengths.Clear();
        if (Bits(1) is 1) {                                             // one or two symbols, written directly
            bool hasTwo = Bits(1) is 1;
            int first = Bits(Bits(1) is 1 ? 8 : 1), second = hasTwo ? Bits(8) : first;
            if (first >= symbols || second >= symbols) {
                throw new InvalidDataException("A code table of the WebP file is damaged.");
            }
            (lengths[first], lengths[second]) = (1, 1);
            return first == second ? new Code(first) : new Code(lengths);
        }
        ReadOnlySpan<byte> order = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        Span<byte> lengthLengths = stackalloc byte[19];
        lengthLengths.Clear();
        for (int i = 0, count = 4 + Bits(4); i < count; i++) {
            lengthLengths[order[i]] = (byte) Bits(3);
        }
        Code lengthCode = CreateCode(lengthLengths);
        int left = Bits(1) is 1 ? 2 + Bits(2 + 2 * Bits(3)) : symbols;
        if (left > symbols) {
            throw new InvalidDataException("A code table of the WebP file is damaged.");
        }
        byte last = 8;
        for (int symbol = 0; symbol < symbols && left > 0; left--) {
            if (bitCount < Code.MostBits) {
                Fill();
            }
            int length = Next(lengthCode);
            if (length < 16) {
                lengths[symbol++] = (byte) length;
                last = length > 0 ? (byte) length : last;
                continue;
            }
            int repeat = length is 16 ? 3 + Bits(2) : length is 17 ? 3 + Bits(3) : 11 + Bits(7);
            if (symbol + repeat > symbols) {
                throw new InvalidDataException("A code table of the WebP file is damaged.");
            }
            lengths.Slice(symbol, repeat).Fill(length is 16 ? last : (byte) 0);
            symbol += repeat;
        }
        return CreateCode(lengths);
    }

    static Code CreateCode(ReadOnlySpan<byte> lengths) {
        int symbol = lengths.IndexOfAnyExcept((byte) 0);
        return symbol < 0 ? throw new InvalidDataException("A code table of the WebP file is empty.")
             : lengths[(symbol + 1)..].IndexOfAnyExcept((byte) 0) < 0 ? new Code(symbol) : new Code(lengths);
    }

    /// <summary>Adds each of the four bytes on its own.</summary>
    static uint Add(uint a, uint b) => ((a & 0xFF00FF00) + (b & 0xFF00FF00) & 0xFF00FF00) | ((a & 0x00FF00FF) + (b & 0x00FF00FF) & 0x00FF00FF);

    static uint Average(uint a, uint b) => (((a ^ b) & 0xFEFEFEFE) >> 1) + (a & b);

    /// <summary>Each pixel is stored as the difference from a guess, which comes from the pixels above and to the left.</summary>
    static void AddGuesses(uint[] pixels, Step step, int height) {
        int width = step.Width, across = BlocksFor(width, step.BlockBits);
        pixels[0] = Add(pixels[0], 0xFF000000);
        for (int x = 1; x < width; x++) {
            pixels[x] = Add(pixels[x], pixels[x - 1]);
        }
        for (int y = 1; y < height; y++) {
            int row = y * width, modes = (y >> step.BlockBits) * across;
            pixels[row] = Add(pixels[row], pixels[row - width]);
            for (int x = 1; x < width;) {
                int mode = (int) (step.Data[modes + (x >> step.BlockBits)] >> 8 & 15), end = Math.Min(width, ((x >> step.BlockBits) + 1) << step.BlockBits);
                for (; x < end; x++) {
                    // Right of the last pixel above is the first one of this row, as the specification says.
                    int place = row + x;
                    uint left = pixels[place - 1], above = pixels[place - width], aboveRight = pixels[place - width + 1], corner = pixels[place - width - 1];
                    pixels[place] = Add(pixels[place], mode switch {
                        1 => left,
                        2 => above,
                        3 => aboveRight,
                        4 => corner,
                        5 => Average(Average(left, aboveRight), above),
                        6 => Average(left, corner),
                        7 => Average(left, above),
                        8 => Average(corner, above),
                        9 => Average(above, aboveRight),
                        10 => Average(Average(left, corner), Average(above, aboveRight)),
                        11 => Closer(left, above, corner),
                        12 => Continued(left, above, corner),
                        13 => ContinuedHalf(Average(left, above), corner),
                        _ => 0xFF000000
                    });
                }
            }
        }
    }

    /// <summary>The left pixel or the one above, whichever is closer to left + above - corner.</summary>
    static uint Closer(uint left, uint above, uint corner) {
        int toLeft = 0, toAbove = 0;
        for (int shift = 0; shift < 32; shift += 8) {
            int side = (int) (left >> shift & 0xFF), top = (int) (above >> shift & 0xFF), diagonal = (int) (corner >> shift & 0xFF);
            toLeft += Math.Abs(top - diagonal);
            toAbove += Math.Abs(side - diagonal);
        }
        return toLeft < toAbove ? left : above;
    }

    static uint Continued(uint left, uint above, uint corner) {
        uint result = 0;
        for (int shift = 0; shift < 32; shift += 8) {
            result |= (uint) Math.Clamp((int) (left >> shift & 0xFF) + (int) (above >> shift & 0xFF) - (int) (corner >> shift & 0xFF), 0, 255) << shift;
        }
        return result;
    }

    static uint ContinuedHalf(uint average, uint corner) {
        uint result = 0;
        for (int shift = 0; shift < 32; shift += 8) {
            int value = (int) (average >> shift & 0xFF);
            result |= (uint) Math.Clamp(value + (value - (int) (corner >> shift & 0xFF)) / 2, 0, 255) << shift;
        }
        return result;
    }

    /// <summary>Red and blue are stored as differences from a share of green, and blue also from a share of red.</summary>
    static void AddColors(uint[] pixels, Step step, int height) {
        int width = step.Width, across = BlocksFor(width, step.BlockBits);
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                uint shares = step.Data[(y >> step.BlockBits) * across + (x >> step.BlockBits)], pixel = pixels[y * width + x];
                int green = (sbyte) (pixel >> 8), red = (int) (pixel >> 16) + Share(shares, green), blue = (int) pixel + Share(shares >> 8, green) + Share(shares >> 16, red);
                pixels[y * width + x] = pixel & 0xFF00FF00 | (uint) (red & 0xFF) << 16 | (uint) (blue & 0xFF);
            }
        }

        static int Share(uint share, int value) => (sbyte) share * (sbyte) value >> 5;
    }

    /// <summary>Replaces numbers by colors. With few colors, one stored pixel holds the numbers of several.</summary>
    static uint[] LookUp(uint[] numbers, Step step, int height) {
        int width = step.Width, stored = BlocksFor(width, step.BlockBits), each = 8 >> step.BlockBits, mask = (1 << step.BlockBits) - 1;
        uint[] pixels = new uint[checked(width * height)];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int green = (int) (numbers[y * stored + (x >> step.BlockBits)] >> 8 & 0xFF);
                pixels[y * width + x] = step.Data[green >> ((x & mask) * each) & ((1 << each) - 1)];
            }
        }
        return pixels;
    }
}
