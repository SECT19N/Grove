using System.Buffers.Binary;
using System.Numerics;

namespace Grove.Data;

/// <summary>Reads BMP files without compression.</summary>
static class BmpDecoder {
    /// <summary>Reads the picture. It always has 3 channels.</summary>
    public static Pixels Decode(byte[] file) => Decode(file, asNumbers: false);

    /// <summary>Reads the numbers of the colors in files with a palette.</summary>
    public static Pixels DecodeNumbers(byte[] file) => Decode(file, asNumbers: true);

    static Pixels Decode(byte[] file, bool asNumbers) {
        int start = Number(file, 10), headerSize = Number(file, 14);
        if (headerSize < 40) {
            throw new NotSupportedException("This very old kind of BMP file is not supported.");
        }
        int width = Number(file, 18), storedHeight = Number(file, 22), bits = BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(28)), compression = Number(file, 30);
        bool hasMasks = compression is 3 or 6 && bits is 16 or 32;
        if (bits is not (1 or 4 or 8 or 16 or 24 or 32) || (compression is not 0 && !hasMasks)) {
            throw new NotSupportedException("Only uncompressed BMP files with 1, 4, 8, 16, 24 or 32 bits are supported.");
        }
        if (asNumbers && bits > 8) {
            throw new InvalidDataException("The image is in color, so its pixels are not plain numbers.");
        }
        long rows = Math.Abs((long) storedHeight), rowBytes = ((long) width * bits + 31) / 32 * 4;
        ImageFile.CheckSize(width, rows);
        if (start < 54 || start + rows * rowBytes > file.Length) {
            throw new InvalidDataException("The BMP file ends too early.");
        }
        int height = (int) rows, palette = 14 + headerSize;
        // With 16 and 32 bits, each color has its own bits in one number.
        uint[] masks = hasMasks ? [(uint) Number(file, 54), (uint) Number(file, 58), (uint) Number(file, 62)] : bits is 16 ? [0x7C00, 0x3E0, 0x1F] : [0xFF0000, 0xFF00, 0xFF];
        float[] values = new float[checked(width * height * (asNumbers ? 1 : 3))];
        for (int y = 0; y < height; y++) {
            int row = (int) (start + (storedHeight > 0 ? height - 1 - y : y) * rowBytes);       // rows normally run from bottom to top
            for (int x = 0; x < width; x++) {
                int number = bits <= 8 ? file[row + x * bits / 8] >> (8 - bits - x * bits % 8) & ((1 << bits) - 1) : 0;
                if (asNumbers) {
                    values[y * width + x] = number;
                    continue;
                }
                Span<float> target = values.AsSpan((y * width + x) * 3, 3);
                if (bits is 16 or 32) {
                    uint pixel = bits is 16 ? BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(row + x * 2)) : BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(row + x * 4));
                    for (int channel = 0; channel < 3; channel++) {
                        int shift = BitOperations.TrailingZeroCount(masks[channel]);
                        target[channel] = masks[channel] is 0 ? 0 : (float) ((pixel & masks[channel]) >> shift) / (masks[channel] >> shift);
                    }
                    continue;
                }
                int source = row + x * 3;
                if (bits <= 8) {
                    source = palette + number * 4;
                    if (source + 4 > start) {
                        throw new InvalidDataException("The BMP file uses a color that is not in its palette.");
                    }
                }
                for (int channel = 0; channel < 3; channel++) {
                    target[channel] = Pixels.OfByte[file[source + 2 - channel]];                // blue comes first
                }
            }
        }
        return new Pixels(values, asNumbers ? 1 : 3, height, width);
    }

    static int Number(byte[] file, int start) => BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(start));
}
