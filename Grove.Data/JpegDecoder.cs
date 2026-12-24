using System.Buffers.Binary;
using System.Runtime.Intrinsics;

namespace Grove.Data;

/// <summary>Reads JPEG files, both normal and progressive ones. One object reads one file.</summary>
sealed class JpegDecoder {
    /// <summary>Order in which the 64 frequencies of a block are stored.</summary>
    static ReadOnlySpan<byte> ZigZag => [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63];

    /// <summary>One row per frequency with its cosine wave over 8 pixels.</summary>
    static readonly float[] Waves = WavesOver(8);

    /// <summary>The same waves over fewer pixels, for reading images at reduced size.</summary>
    static readonly float[][] ShortWaves = [[], WavesOver(1), WavesOver(2), [], WavesOver(4)];

    private readonly byte[] file;
    private readonly ushort[]?[] quantizers = new ushort[4][];
    private readonly HuffmanTable?[] dcTables = new HuffmanTable[4];
    private readonly HuffmanTable?[] acTables = new HuffmanTable[4];
    private Component[] components = [];
    private int width;
    private int height;
    private int mostHorizontal;
    private int mostVertical;
    private bool progressive;
    private int restartInterval;
    private int shrink = 1;
    private int adobeTransform = -1;
    private int orientation = 1;
    private int position = 2;

    // Bits of the current scan that were read from the file but not used yet.
    private ulong bits;
    private int bitCount;
    private int paddingBits;
    private int blocksToSkip;

    private JpegDecoder(byte[] file) => this.file = file;

    static float[] WavesOver(int pixels) => [.. Enumerable.Range(0, 8 * pixels).Select(i =>
        (float) ((i / pixels is 0 ? Math.Sqrt(0.125) : 0.5) * Math.Cos((2 * (i % pixels) + 1) * (i / pixels) * Math.PI / (2 * pixels))))];

    /// <summary>One color channel as it is stored.</summary>
    private sealed class Component {
        public int Id, Horizontal, Vertical, Quantizer;
        public int Width, Height;                       // in pixels, before growing to the full size
        public int BlocksAcross, BlocksDown;            // including the filler at the right and bottom
        public int BlockSize = 8;                       // pixels that each block turns into
        public short[] Coefficients = [];
        public int LastDc;
        public HuffmanTable? Dc, Ac;
    }

    /// <summary>Reads a file.</summary>
    /// <param name="file">Contents of a JPEG file.</param>
    /// <param name="shortSide">If the image is larger, it may be read at 1/2, 1/4 or 1/8 of its size, but the shorter side keeps at least this many pixels.</param>
    /// <returns>Pixels from 0 to 1, channel after channel for each pixel, turned the way the camera was held.</returns>
    public static (float[] Values, int Channels, int Height, int Width) Decode(byte[] file, int? shortSide = null) {
        JpegDecoder decoder = new(file);
        decoder.ReadSegments();
        while (decoder.shrink < 8 && Math.Min(decoder.width, decoder.height) / (2 * decoder.shrink) >= shortSide) {
            decoder.shrink *= 2;
        }
        decoder.width = DivideUp(decoder.width, decoder.shrink);
        decoder.height = DivideUp(decoder.height, decoder.shrink);
        foreach (Component component in decoder.components) {
            // Channels that are stored smaller anyway need less shrinking or none.
            int larger = decoder.shrink;
            while (decoder.mostHorizontal % (component.Horizontal * larger) is not 0 || decoder.mostVertical % (component.Vertical * larger) is not 0) {
                larger /= 2;
            }
            component.BlockSize = 8 / decoder.shrink * larger;
            component.Horizontal *= larger;
            component.Vertical *= larger;
            component.Width = DivideUp(component.Width * larger, decoder.shrink);
            component.Height = DivideUp(component.Height * larger, decoder.shrink);
        }
        return decoder.Turn(decoder.ToPixels());
    }

    private void ReadSegments() {
        bool hasScan = false;
        while (true) {
            while (position < file.Length && file[position] is not 0xFF) {
                position++;                             // some programs leave filler between the parts
            }
            while (position < file.Length && file[position] is 0xFF) {
                position++;
            }
            if (position >= file.Length) {
                if (hasScan) {
                    return;                             // only the end marker is missing
                }
                throw new InvalidDataException("The JPEG file is cut off.");
            }
            int marker = file[position++];
            if (marker is 0xD9) {
                if (!hasScan) {
                    throw new InvalidDataException("The JPEG file has no image.");
                }
                return;
            }
            if (marker is 0 or 1 or (>= 0xD0 and <= 0xD8)) {
                continue;                               // these have no content
            }
            int length = BinaryPrimitives.ReadUInt16BigEndian(file.AsSpan(position));
            ReadOnlySpan<byte> content = file.AsSpan(position + 2, length - 2);
            position += length;
            switch (marker) {
                case 0xC0 or 0xC1 or 0xC2:
                    ReadFrame(content, marker is 0xC2);
                    break;
                case 0xC4:
                    ReadHuffmanTables(content);
                    break;
                case (>= 0xC3 and <= 0xCF) and not 0xC8 and not 0xCC:
                    throw new NotSupportedException("This rare kind of JPEG (lossless or arithmetic) is not supported.");
                case 0xDA:
                    ReadScan(content);
                    hasScan = true;
                    break;
                case 0xDB:
                    ReadQuantizers(content);
                    break;
                case 0xDD:
                    restartInterval = BinaryPrimitives.ReadUInt16BigEndian(content);
                    break;
                case 0xE1 when content.StartsWith("Exif\0\0"u8):
                    orientation = ReadOrientation(content[6..]);
                    break;
                case 0xEE when content.StartsWith("Adobe"u8) && content.Length >= 12:
                    adobeTransform = content[11];
                    break;
            }
        }
    }

    private void ReadQuantizers(ReadOnlySpan<byte> content) {
        while (content.Length > 0) {
            bool wide = content[0] >> 4 is not 0;
            ushort[] table = new ushort[64];
            for (int i = 0; i < 64; i++) {
                table[ZigZag[i]] = wide ? BinaryPrimitives.ReadUInt16BigEndian(content[(1 + 2 * i)..]) : content[1 + i];
            }
            quantizers[content[0] & 15] = table;
            content = content[(wide ? 129 : 65)..];
        }
    }

    private void ReadHuffmanTables(ReadOnlySpan<byte> content) {
        while (content.Length > 0) {
            int count = 0;
            foreach (byte lengthCount in content.Slice(1, 16)) {
                count += lengthCount;
            }
            (content[0] >> 4 is 0 ? dcTables : acTables)[content[0] & 15] = new HuffmanTable(content.Slice(1, 16), content.Slice(17, count));
            content = content[(17 + count)..];
        }
    }

    private void ReadFrame(ReadOnlySpan<byte> content, bool isProgressive) {
        if (components.Length > 0) {
            throw new InvalidDataException("The JPEG file has more than one frame.");
        }
        if (content[0] is not 8) {
            throw new NotSupportedException($"JPEG files with {content[0]} bits per channel are not supported.");
        }
        progressive = isProgressive;
        height = BinaryPrimitives.ReadUInt16BigEndian(content[1..]);
        width = BinaryPrimitives.ReadUInt16BigEndian(content[3..]);
        if (width is 0 || height is 0 || content[5] is not (1 or 3 or 4)) {
            throw new InvalidDataException("The JPEG header is damaged.");
        }
        components = new Component[content[5]];
        for (int i = 0; i < components.Length; i++) {
            ReadOnlySpan<byte> part = content.Slice(6 + 3 * i, 3);
            components[i] = new Component { Id = part[0], Horizontal = part[1] >> 4, Vertical = part[1] & 15, Quantizer = part[2] };
            if (components[i].Horizontal is < 1 or > 4 || components[i].Vertical is < 1 or > 4) {
                throw new InvalidDataException("The JPEG header is damaged.");
            }
        }
        mostHorizontal = components.Max(component => component.Horizontal);
        mostVertical = components.Max(component => component.Vertical);
        foreach (Component component in components) {
            component.Width = DivideUp(width * component.Horizontal, mostHorizontal);
            component.Height = DivideUp(height * component.Vertical, mostVertical);
            component.BlocksAcross = DivideUp(width, 8 * mostHorizontal) * component.Horizontal;
            component.BlocksDown = DivideUp(height, 8 * mostVertical) * component.Vertical;
            component.Coefficients = new short[checked(component.BlocksAcross * component.BlocksDown * 64)];
        }
    }

    private static int DivideUp(int value, int divisor) => (value + divisor - 1) / divisor;

    /// <summary>Reads one scan. A progressive file has several, and each adds more detail.</summary>
    private void ReadScan(ReadOnlySpan<byte> content) {
        Component[] parts = new Component[content[0]];
        for (int i = 0; i < parts.Length; i++) {
            int id = content[1 + 2 * i], tables = content[2 + 2 * i];
            parts[i] = Array.Find(components, component => component.Id == id) ?? throw new InvalidDataException("A JPEG scan names an unknown color channel.");
            parts[i].Dc = dcTables[tables >> 4];
            parts[i].Ac = acTables[tables & 15];
        }
        ReadOnlySpan<byte> settings = content[(1 + 2 * parts.Length)..];
        int first = settings[0], last = settings[1], high = settings[2] >> 4, low = settings[2] & 15;
        if (!progressive) {
            (first, last, high, low) = (0, 63, 0, 0);
        }
        if (parts.Length is 0 || first > last || last > 63 || low > 13 || (progressive && first is 0 && last is not 0) || (first > 0 && parts.Length > 1)) {
            throw new InvalidDataException("A JPEG scan has wrong settings.");
        }
        foreach (Component part in parts) {
            if ((first is 0 && high is 0 && part.Dc is null) || (last > 0 && part.Ac is null)) {
                throw new InvalidDataException("A JPEG scan needs a table that is missing.");
            }
        }
        Restart();
        // A scan of one channel stores only real blocks. With several channels, blocks come in groups that fill the edges too.
        bool single = parts.Length is 1;
        int across = single ? DivideUp(parts[0].Width, 8) : DivideUp(width, 8 * mostHorizontal);
        int down = single ? DivideUp(parts[0].Height, 8) : DivideUp(height, 8 * mostVertical);
        for (int unit = 0; unit < across * down; unit++) {
            if (restartInterval > 0 && unit > 0 && unit % restartInterval is 0) {
                SkipRestartMarker();
                Restart();
            }
            int unitX = unit % across, unitY = unit / across;
            foreach (Component part in parts) {
                int blockColumns = single ? 1 : part.Horizontal, blockRows = single ? 1 : part.Vertical;
                for (int y = 0; y < blockRows; y++) {
                    for (int x = 0; x < blockColumns; x++) {
                        int block = (unitY * blockRows + y) * part.BlocksAcross + unitX * blockColumns + x;
                        Span<short> values = part.Coefficients.AsSpan(block * 64, 64);
                        if (!progressive) {
                            ReadWholeBlock(part, values);
                        } else if (first is 0) {
                            ReadDc(part, values, high, low);
                        } else if (high is 0) {
                            ReadAc(part.Ac!, values, first, last, low);
                        } else {
                            RefineAc(part.Ac!, values, first, last, low);
                        }
                    }
                }
            }
        }

        void Restart() {
            (bits, bitCount, paddingBits, blocksToSkip) = (0, 0, 0, 0);
            foreach (Component component in components) {
                component.LastDc = 0;
            }
        }
    }

    private void SkipRestartMarker() {
        while (position + 1 < file.Length && !(file[position] is 0xFF && file[position + 1] is not (0 or 0xFF))) {
            position++;
        }
        if (position + 1 >= file.Length || file[position + 1] is not (>= 0xD0 and <= 0xD7)) {
            throw new InvalidDataException("The JPEG data is damaged.");
        }
        position += 2;
    }

    private void ReadWholeBlock(Component part, Span<short> values) {
        part.LastDc += ReadSigned(ReadSymbol(part.Dc!));
        values[0] = (short) part.LastDc;
        for (int i = 1; i < 64; i++) {
            int symbol = ReadSymbol(part.Ac!), size = symbol & 15;
            if (size is 0) {
                if (symbol is not 0xF0) {
                    break;
                }
                i += 15;
                continue;
            }
            i += symbol >> 4;
            values[ZigZag[i]] = (short) ReadSigned(size);
        }
    }

    private void ReadDc(Component part, Span<short> values, int high, int low) {
        if (high is 0) {
            part.LastDc += ReadSigned(ReadSymbol(part.Dc!));
            values[0] = (short) (part.LastDc << low);
        } else if (ReadBits(1) is 1) {
            values[0] |= (short) (1 << low);
        }
    }

    private void ReadAc(HuffmanTable table, Span<short> values, int first, int last, int low) {
        if (blocksToSkip > 0) {
            blocksToSkip--;
            return;
        }
        for (int i = first; i <= last; i++) {
            int symbol = ReadSymbol(table), run = symbol >> 4, size = symbol & 15;
            if (size is not 0) {
                i += run;
                values[ZigZag[i]] = (short) (ReadSigned(size) << low);
            } else if (run is 15) {
                i += 15;
            } else {
                blocksToSkip = (1 << run) + ReadBits(run) - 1;
                break;
            }
        }
    }

    /// <summary>Adds one more bit to known values and places new ones between them.</summary>
    private void RefineAc(HuffmanTable table, Span<short> values, int first, int last, int low) {
        int i = first;
        short bit = (short) (1 << low);
        if (blocksToSkip is 0) {
            for (; i <= last; i++) {
                int symbol = ReadSymbol(table), run = symbol >> 4;
                short added = 0;
                if ((symbol & 15) is not 0) {
                    added = ReadBits(1) is 1 ? bit : (short) -bit;
                } else if (run is not 15) {
                    blocksToSkip = (1 << run) + ReadBits(run);
                    break;
                }
                for (; i <= last; i++) {
                    ref short value = ref values[ZigZag[i]];
                    if (value is not 0) {
                        Refine(ref value, bit);
                    } else if (run-- is 0) {
                        value = added;
                        break;
                    }
                }
            }
        }
        if (blocksToSkip > 0) {
            for (; i <= last; i++) {
                ref short value = ref values[ZigZag[i]];
                if (value is not 0) {
                    Refine(ref value, bit);
                }
            }
            blocksToSkip--;
        }
    }

    private void Refine(ref short value, short bit) {
        if (ReadBits(1) is 1 && (value & bit) is 0) {
            value += value > 0 ? bit : (short) -bit;
        }
    }

    /// <summary>Makes sure at least 32 bits are waiting. After the end of the scan they are zeros, which may be looked at but not used.</summary>
    private void FillBits() {
        while (bitCount <= 56) {
            byte next = 0;
            if (position < file.Length && file[position] is not 0xFF) {
                next = file[position++];
            } else if (position + 1 < file.Length && file[position + 1] is 0) {
                next = 0xFF;                            // the zero after it only says that this is not a marker
                position += 2;
            } else {
                paddingBits += 8;
            }
            bits |= (ulong) next << (56 - bitCount);
            bitCount += 8;
        }
    }

    private void UseBits(int count) {
        bits <<= count;
        bitCount -= count;
        if (bitCount < paddingBits) {
            throw new InvalidDataException("The JPEG file is cut off or damaged.");
        }
    }

    private int ReadBits(int count) {
        if (count is 0) {
            return 0;
        }
        if (bitCount < 32) {
            FillBits();
        }
        int value = (int) (bits >> (64 - count));
        UseBits(count);
        return value;
    }

    /// <summary>Reads a number whose first bit tells the sign.</summary>
    private int ReadSigned(int size) {
        if (size > 15) {
            throw new InvalidDataException("The JPEG data is damaged.");
        }
        int value = ReadBits(size);
        return size is 0 || value >= 1 << (size - 1) ? value : value - (1 << size) + 1;
    }

    private int ReadSymbol(HuffmanTable table) {
        if (bitCount < 32) {
            FillBits();
        }
        (int symbol, int length) = table.Find((int) (bits >> 48));
        UseBits(length);
        return symbol;
    }

    /// <summary>Turns bit patterns into symbols.</summary>
    private sealed class HuffmanTable {
        const int QuickBits = 9;
        private readonly short[] quick = new short[1 << QuickBits];         // symbol and length of short codes, or -1
        private readonly int[] limits = new int[17];                        // first 16-bit pattern that is too large for each length
        private readonly int[] offsets = new int[17];
        private readonly byte[] symbols;

        public HuffmanTable(ReadOnlySpan<byte> counts, ReadOnlySpan<byte> symbols) {
            this.symbols = symbols.ToArray();
            Array.Fill(quick, (short) -1);
            int code = 0, index = 0;
            for (int length = 1; length <= 16; length++) {
                offsets[length] = index - code;
                for (int i = 0; i < counts[length - 1]; i++, code++, index++) {
                    if (code >= 1 << length) {
                        throw new InvalidDataException("A JPEG table is damaged.");
                    }
                    if (length <= QuickBits) {
                        quick.AsSpan(code << (QuickBits - length), 1 << (QuickBits - length)).Fill((short) (symbols[index] << 4 | length));
                    }
                }
                limits[length] = code << (16 - length);
                code <<= 1;
            }
        }

        public (int Symbol, int Length) Find(int pattern) {
            int entry = quick[pattern >> (16 - QuickBits)];
            if (entry >= 0) {
                return (entry >> 4, entry & 15);
            }
            for (int length = QuickBits + 1; length <= 16; length++) {
                if (pattern < limits[length]) {
                    return (symbols[(pattern >> (16 - length)) + offsets[length]], length);
                }
            }
            throw new InvalidDataException("The JPEG data is damaged.");
        }
    }

    private (float[] Values, int Channels, int Height, int Width) ToPixels() {
        float[][] planes = Array.ConvertAll(components, component => Grow(component, ToPlane(component)));
        int channels = components.Length is 1 ? 1 : 3;
        float[] output = new float[checked(width * height * channels)];
        if (channels is 1) {
            for (int i = 0; i < output.Length; i++) {
                output[i] = Unit(planes[0][i]);
            }
            return (output, 1, height, width);
        }
        bool plainRgb = components.Length is 3 && (adobeTransform is 0 || (adobeTransform < 0 && components is [{ Id: 'R' }, { Id: 'G' }, { Id: 'B' }]));
        bool plainInk = components.Length is 4 && adobeTransform is not 2;
        for (int i = 0; i < width * height; i++) {
            float red = planes[0][i], green = planes[1][i], blue = planes[2][i];
            if (!plainRgb && !plainInk) {
                float light = red, blueShift = green - 128, redShift = blue - 128;
                red = light + 1.402f * redShift;
                green = light - 0.344136f * blueShift - 0.714136f * redShift;
                blue = light + 1.772f * blueShift;
            }
            float strength = 1;
            if (components.Length is 4) {
                // Print colors. Practically all files store them inverted, so 255 means no ink.
                strength = Unit(planes[3][i]);
                if (!plainInk) {
                    (red, green, blue) = (255 - red, 255 - green, 255 - blue);
                }
            }
            output[3 * i] = Unit(red) * strength;
            output[3 * i + 1] = Unit(green) * strength;
            output[3 * i + 2] = Unit(blue) * strength;
        }
        return (output, 3, height, width);

        static float Unit(float value) => Math.Clamp(value, 0, 255) / 255;
    }

    /// <summary>Turns the frequencies of every block into pixels from 0 to 255.</summary>
    private float[] ToPlane(Component component) {
        ushort[] quantizer = quantizers[component.Quantizer & 3] ?? throw new InvalidDataException("The JPEG file has no quantization table.");
        if (component.BlockSize < 8) {
            return ToSmallPlane(component, quantizer);
        }
        int stride = component.BlocksAcross * 8;
        float[] plane = new float[component.Coefficients.Length];
        Span<float> scaled = stackalloc float[8];
        Span<Vector256<float>> half = stackalloc Vector256<float>[8], waves = stackalloc Vector256<float>[8];
        for (int frequency = 0; frequency < 8; frequency++) {
            waves[frequency] = Vector256.Create<float>(Waves.AsSpan(frequency * 8, 8));
        }
        Vector256<float> middle = Vector256.Create(128f);
        for (int block = 0; block < component.Coefficients.Length / 64; block++) {
            ReadOnlySpan<short> values = component.Coefficients.AsSpan(block * 64, 64);
            half.Clear();
            for (int row = 0; row < 8; row++) {
                ReadOnlySpan<short> stored = values.Slice(row * 8, 8);
                if (!stored.ContainsAnyExcept((short) 0)) {
                    continue;                           // most high frequencies are zero
                }
                for (int column = 0; column < 8; column++) {
                    scaled[column] = stored[column] * quantizer[row * 8 + column];
                }
                Vector256<float> line = Vector256.Create<float>(scaled);
                for (int y = 0; y < 8; y++) {
                    half[y] += line * Waves[row * 8 + y];
                }
            }
            int start = block / component.BlocksAcross * 8 * stride + block % component.BlocksAcross * 8;
            for (int y = 0; y < 8; y++) {
                Vector256<float> pixels = middle;
                for (int frequency = 0; frequency < 8; frequency++) {
                    pixels += waves[frequency] * half[y].GetElement(frequency);
                }
                pixels.CopyTo(plane, start + y * stride);
            }
        }
        return plane;
    }

    /// <summary>Uses only the low frequencies, which gives each block fewer pixels and leaves out details that would be averaged away anyway.</summary>
    private float[] ToSmallPlane(Component component, ushort[] quantizer) {
        int size = component.BlockSize, stride = component.BlocksAcross * size;
        float[] plane = new float[component.Coefficients.Length / 64 * size * size], waves = ShortWaves[size];
        Span<float> half = stackalloc float[size * size];
        for (int block = 0; block < component.Coefficients.Length / 64; block++) {
            ReadOnlySpan<short> values = component.Coefficients.AsSpan(block * 64, 64);
            half.Clear();
            for (int row = 0; row < size; row++) {
                for (int column = 0; column < size; column++) {
                    float value = values[row * 8 + column] * quantizer[row * 8 + column];
                    for (int y = 0; y < size && value is not 0; y++) {
                        half[y * size + column] += value * waves[row * size + y];
                    }
                }
            }
            int start = (block / component.BlocksAcross * stride + block % component.BlocksAcross) * size;
            for (int y = 0; y < size; y++) {
                for (int x = 0; x < size; x++) {
                    float pixel = 128;
                    for (int frequency = 0; frequency < size; frequency++) {
                        pixel += half[y * size + frequency] * waves[frequency * size + x];
                    }
                    plane[start + y * stride + x] = pixel;
                }
            }
        }
        return plane;
    }

    /// <summary>Stretches a channel that was stored smaller, with smooth steps in between.</summary>
    private float[] Grow(Component component, float[] plane) {
        int stride = component.BlocksAcross * component.BlockSize;
        float[] output = new float[checked(width * height)];
        if (component.Horizontal == mostHorizontal && component.Vertical == mostVertical) {
            for (int y = 0; y < height; y++) {
                plane.AsSpan(y * stride, width).CopyTo(output.AsSpan(y * width));
            }
            return output;
        }
        (int Low, int High, float Share)[] columns = Steps(width, component.Width, (float) component.Horizontal / mostHorizontal);
        (int Low, int High, float Share)[] rows = Steps(height, component.Height, (float) component.Vertical / mostVertical);
        float[] mixed = new float[component.Width];
        for (int y = 0; y < height; y++) {
            ReadOnlySpan<float> above = plane.AsSpan(rows[y].Low * stride, component.Width), below = plane.AsSpan(rows[y].High * stride, component.Width);
            for (int x = 0; x < mixed.Length; x++) {
                mixed[x] = above[x] + (below[x] - above[x]) * rows[y].Share;
            }
            for (int x = 0; x < width; x++) {
                (int low, int high, float share) = columns[x];
                output[y * width + x] = mixed[low] + (mixed[high] - mixed[low]) * share;
            }
        }
        return output;

        static (int, int, float)[] Steps(int size, int storedSize, float ratio) => [.. Enumerable.Range(0, size).Select(i => {
            float place = Math.Clamp((i + 0.5f) * ratio - 0.5f, 0, storedSize - 1);
            return ((int) place, Math.Min((int) place + 1, storedSize - 1), place - (int) place);
        })];
    }

    /// <summary>Finds how the camera was held. 1 means upright, and so does anything unreadable.</summary>
    private static int ReadOrientation(ReadOnlySpan<byte> exif) {
        if (exif.Length < 8 || (exif[0] != 'I' && exif[0] != 'M')) {
            return 1;
        }
        bool little = exif[0] == 'I';
        long directory = little ? BinaryPrimitives.ReadUInt32LittleEndian(exif[4..]) : BinaryPrimitives.ReadUInt32BigEndian(exif[4..]);
        if (directory + 2 > exif.Length) {
            return 1;
        }
        int count = Short(exif, (int) directory, little);
        for (int i = 0; i < count; i++) {
            long entry = directory + 2 + 12L * i;
            if (entry + 12 > exif.Length) {
                break;
            }
            if (Short(exif, (int) entry, little) is 0x0112) {
                int value = Short(exif, (int) entry + 8, little);
                return value is >= 1 and <= 8 ? value : 1;
            }
        }
        return 1;

        static int Short(ReadOnlySpan<byte> bytes, int start, bool little)
            => little ? BinaryPrimitives.ReadUInt16LittleEndian(bytes[start..]) : BinaryPrimitives.ReadUInt16BigEndian(bytes[start..]);
    }

    /// <summary>Turns and mirrors the image as the camera noted, so that it looks the same as in a viewer.</summary>
    private (float[] Values, int Channels, int Height, int Width) Turn((float[] Values, int Channels, int Height, int Width) image) {
        if (orientation is 1) {
            return image;
        }
        (float[] values, int channels, int oldHeight, int oldWidth) = image;
        bool swapped = orientation >= 5;
        int newWidth = swapped ? oldHeight : oldWidth, newHeight = swapped ? oldWidth : oldHeight;
        bool fromRight = orientation is 2 or 3 or 7 or 8, fromBottom = orientation is 3 or 4 or 6 or 7;
        float[] output = new float[values.Length];
        for (int y = 0; y < newHeight; y++) {
            for (int x = 0; x < newWidth; x++) {
                (int column, int row) = swapped ? (y, x) : (x, y);
                column = fromRight ? oldWidth - 1 - column : column;
                row = fromBottom ? oldHeight - 1 - row : row;
                values.AsSpan((row * oldWidth + column) * channels, channels).CopyTo(output.AsSpan((y * newWidth + x) * channels));
            }
        }
        return (output, channels, newHeight, newWidth);
    }
}
