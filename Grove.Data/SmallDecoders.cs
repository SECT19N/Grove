using System.Buffers.Binary;

namespace Grove.Data;

/// <summary>Reads the formats of the Netpbm programs: PBM for black and white, PGM for gray, PPM for color, each as text or bytes, and PFM for floats.</summary>
static class NetpbmDecoder {
    /// <summary>The files start with a P, a digit or an F, and a space.</summary>
    public static bool Matches(byte[] file) => file is [(byte) 'P', >= (byte) '1' and <= (byte) '6' or (byte) 'F' or (byte) 'f', byte space, ..] && (IsSpace(space) || space is (byte) '#');

    static bool IsSpace(byte value) => value is (byte) ' ' or (>= 9 and <= 13);

    /// <summary>Reads the picture. Whole numbers are divided by the largest one, and floats stay as they are.</summary>
    public static Pixels Decode(byte[] file) {
        int position = 2;
        char kind = (char) file[1];
        int width = NextNumber(file, ref position), height = NextNumber(file, ref position);
        int channels = kind is '3' or '6' or 'F' ? 3 : 1;
        ImageFile.CheckSize(width, height);
        int count = checked(width * height * channels);
        if (kind is 'F' or 'f') {
            return ReadFloats(file, position, channels, height, width);
        }
        bool isBits = kind is '1' or '4';
        int largest = isBits ? 1 : NextNumber(file, ref position);
        if (largest is < 1 or > ushort.MaxValue) {
            throw new InvalidDataException("The largest value of the Netpbm file must be from 1 to 65535.");
        }
        // Every value takes at least one byte of the file, or one bit for black and white.
        int valueBytes = largest > 255 ? 2 : 1;
        long needed = kind is '4' ? ((long) width + 7) / 8 * height : kind is '5' or '6' ? (long) count * valueBytes : count;
        if (position + needed > file.Length) {
            throw new InvalidDataException("The Netpbm file ends too early.");
        }
        float[] values = new float[count];
        if (kind is '4') {
            position++;
            int rowBytes = (width + 7) / 8;
            for (int i = 0; i < count; i++) {
                values[i] = 1 - (file[position + i / width * rowBytes + i % width / 8] >> (7 - i % width % 8) & 1);     // 1 is black
            }
        } else if (kind is '5' or '6') {
            position++;
            for (int i = 0; i < count; i++) {
                int value = valueBytes is 1 ? file[position + i] : BinaryPrimitives.ReadUInt16BigEndian(file.AsSpan(position + i * 2));
                values[i] = Math.Min((float) value / largest, 1);
            }
        } else {
            for (int i = 0; i < count; i++) {
                values[i] = isBits ? 1 - NextNumber(file, ref position, mostDigits: 1) : Math.Min((float) NextNumber(file, ref position) / largest, 1);
            }
        }
        return new Pixels(values, channels, height, width);
    }

    static Pixels ReadFloats(byte[] file, int position, int channels, int height, int width) {
        while (IsSpace(file[position])) {
            position++;
        }
        bool isLittle = file[position] is (byte) '-';                   // the sign of the last number in the header is the byte order
        while (!IsSpace(file[position])) {
            position++;
        }
        position++;
        int rowValues = width * channels;
        if (position + (long) rowValues * height * 4 > file.Length) {
            throw new InvalidDataException("The PFM file ends too early.");
        }
        float[] values = new float[rowValues * height];
        for (int i = 0; i < values.Length; i++) {
            ReadOnlySpan<byte> source = file.AsSpan(position + i * 4);
            values[(height - 1 - i / rowValues) * rowValues + i % rowValues]                    // rows run from bottom to top
                = isLittle ? BinaryPrimitives.ReadSingleLittleEndian(source) : BinaryPrimitives.ReadSingleBigEndian(source);
        }
        return new Pixels(values, channels, height, width);
    }

    /// <summary>Reads a number written as text. Spaces and comments may stand before it.</summary>
    static int NextNumber(byte[] file, ref int position, int mostDigits = 9) {
        while (IsSpace(file[position]) || file[position] is (byte) '#') {
            if (file[position++] is (byte) '#') {
                while (file[position] is not ((byte) '\n' or (byte) '\r')) {
                    position++;
                }
            }
        }
        int value = 0, digits = 0;
        for (; position < file.Length && file[position] is >= (byte) '0' and <= (byte) '9' && digits < mostDigits; digits++) {
            value = value * 10 + file[position++] - '0';
        }
        return digits > 0 ? value : throw new InvalidDataException("The Netpbm file has something else where a number should be.");
    }
}

/// <summary>Reads QOI files, a small format without loss. Each pixel is the same as an earlier one, a small change, or new.</summary>
static class QoiDecoder {
    /// <summary>Reads the picture with 3 or 4 channels, as the file says.</summary>
    public static Pixels Decode(byte[] file) {
        uint width = BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(4)), height = BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(8));
        int channels = file[12], position = 14, run = 0;
        ImageFile.CheckSize(width, height);
        if (channels is not (3 or 4)) {
            throw new InvalidDataException("The QOI header is damaged.");
        }
        // One byte stands for at most 62 pixels.
        int area = (int) (width * height);
        if (area / 62 > file.Length) {
            throw new InvalidDataException("The QOI file ends too early.");
        }
        float[] values = new float[checked(area * channels)];
        Span<byte> seen = stackalloc byte[64 * 4], pixel = [0, 0, 0, 255];
        seen.Clear();
        for (int i = 0; i < area; i++) {
            if (run > 0) {
                run--;
            } else {
                int code = file[position++];
                if (code >= 0xFE) {
                    file.AsSpan(position, code is 0xFE ? 3 : 4).CopyTo(pixel);
                    position += code is 0xFE ? 3 : 4;
                } else if (code >> 6 is 0) {
                    seen.Slice(code * 4, 4).CopyTo(pixel);
                } else if (code >> 6 is 1) {
                    Change(pixel, (code >> 4 & 3) - 2, (code >> 2 & 3) - 2, (code & 3) - 2);
                } else if (code >> 6 is 2) {
                    int green = (code & 63) - 32, more = file[position++];
                    Change(pixel, green + (more >> 4) - 8, green, green + (more & 15) - 8);
                } else {
                    run = code & 63;
                }
                pixel.CopyTo(seen[((pixel[0] * 3 + pixel[1] * 5 + pixel[2] * 7 + pixel[3] * 11) % 64 * 4)..]);
            }
            for (int channel = 0; channel < channels; channel++) {
                values[i * channels + channel] = Pixels.OfByte[pixel[channel]];
            }
        }
        return new Pixels(values, channels, (int) height, (int) width);

        static void Change(Span<byte> pixel, int red, int green, int blue) {
            pixel[0] = (byte) (pixel[0] + red);
            pixel[1] = (byte) (pixel[1] + green);
            pixel[2] = (byte) (pixel[2] + blue);
        }
    }
}

/// <summary>Reads TGA files: gray, color and palettes, plain or with repeated pixels packed.</summary>
static class TgaDecoder {
    /// <summary>The files have no mark at the start, so the header must make sense in every part.</summary>
    public static bool Matches(byte[] file) {
        if (file.Length < 18 || Short(file, 12) is 0 || Short(file, 14) is 0) {
            return false;
        }
        int kind = file[2], bits = file[16], opacityBits = file[17] & 15;
        bool hasPalette = file[1] is 1;
        return (file[17] & 0xC0) is 0 && opacityBits is 0 or 1 or 8 && file[1] <= 1 && (!hasPalette || file[7] is 15 or 16 or 24 or 32) && kind switch {
            1 or 9 => hasPalette && bits is 8,
            2 or 10 => bits is 15 or 16 or 24 or 32,
            3 or 11 => bits is 8 && !hasPalette,
            _ => false
        };
    }

    /// <summary>Reads the picture with 1, 3 or 4 channels.</summary>
    public static Pixels Decode(byte[] file) {
        int kind = file[2] & 7, width = Short(file, 12), height = Short(file, 14), bytes = (file[16] + 7) / 8;
        int firstColor = Short(file, 3), colors = file[1] is 1 ? Short(file, 5) : 0, colorBytes = (file[7] + 7) / 8;
        int palette = 18 + file[0], position = palette + colors * colorBytes;
        bool isPacked = file[2] >= 8, fromRight = (file[17] & 0x10) is not 0, fromTop = (file[17] & 0x20) is not 0;
        bool hasOpacity = (file[17] & 15) is 8 && (kind is 1 ? colorBytes : bytes) is 4;        // without these bits, the fourth byte has no meaning
        int channels = kind is 3 ? 1 : hasOpacity ? 4 : 3, area;
        ImageFile.CheckSize(width, height);
        area = width * height;
        if (isPacked ? area / 128 > file.Length : position + (long) area * bytes > file.Length) {
            throw new InvalidDataException("The TGA file ends too early.");
        }
        float[] values = new float[checked(area * channels)];
        int left = 0, source = 0;
        bool isRepeated = false;
        for (int i = 0; i < area; i++) {
            if (!isPacked) {
                source = position + i * bytes;
            } else {
                if (left is 0) {
                    (isRepeated, left) = (file[position] >= 128, (file[position] & 127) + 1);
                    source = position + 1;
                    position = source + (isRepeated ? 1 : left) * bytes;
                } else if (!isRepeated) {
                    source += bytes;
                }
                left--;
            }
            int y = i / width, x = i % width;
            Span<float> target = values.AsSpan(((fromTop ? y : height - 1 - y) * width + (fromRight ? width - 1 - x : x)) * channels, channels);
            if (kind is 3) {
                target[0] = Pixels.OfByte[file[source]];
            } else if (kind is 1) {
                int entry = file[source] - firstColor;
                if (entry < 0 || entry >= colors) {
                    throw new InvalidDataException("The TGA file uses a color that is not in its palette.");
                }
                ReadColor(file.AsSpan(palette + entry * colorBytes, colorBytes), target);
            } else {
                ReadColor(file.AsSpan(source, bytes), target);
            }
        }
        return new Pixels(values, channels, height, width);
    }

    static void ReadColor(ReadOnlySpan<byte> source, Span<float> target) {
        if (source.Length is 2) {
            int pixel = BinaryPrimitives.ReadUInt16LittleEndian(source);
            (target[0], target[1], target[2]) = ((pixel >> 10 & 31) / 31f, (pixel >> 5 & 31) / 31f, (pixel & 31) / 31f);
            return;
        }
        (target[0], target[1], target[2]) = (Pixels.OfByte[source[2]], Pixels.OfByte[source[1]], Pixels.OfByte[source[0]]);
        if (target.Length is 4) {
            target[3] = Pixels.OfByte[source[3]];
        }
    }

    static int Short(byte[] file, int start) => BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(start));
}
