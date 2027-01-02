namespace Grove.Data;

/// <summary>Unpacks LZW, which GIF and TIFF use. Codes stand for strings that appeared before, and the list of strings grows while reading.</summary>
static class LzwReader {
    const int MostBits = 12;

    /// <summary>Unpacks until the output is full or the data ends.</summary>
    /// <param name="data">Packed data.</param>
    /// <param name="symbolBits">Bits of a single value, 8 for bytes.</param>
    /// <param name="output">Gets one value per byte.</param>
    /// <param name="highBitFirst">True for TIFF. It also makes codes longer one step earlier than GIF does.</param>
    /// <returns>Number of values.</returns>
    public static int Read(ReadOnlySpan<byte> data, int symbolBits, Span<byte> output, bool highBitFirst) {
        int clear = 1 << symbolBits, end = clear + 1, next = end + 1, size = symbolBits + 1, early = highBitFirst ? 1 : 0;
        int written = 0, position = 0, waiting = 0, lastStart = 0, lastLength = 0;
        uint bits = 0;
        // Every string is somewhere in the output already, so its place and length are enough.
        Span<(int Start, int Length)> strings = new (int, int)[1 << MostBits];
        while (written < output.Length) {
            while (waiting < size && position < data.Length) {
                bits = highBitFirst ? bits << 8 | data[position++] : bits | (uint) data[position++] << waiting;
                waiting += 8;
            }
            if (waiting < size) {
                break;
            }
            waiting -= size;
            int code;
            if (highBitFirst) {
                code = (int) (bits >> waiting) & ((1 << size) - 1);
            } else {
                code = (int) bits & ((1 << size) - 1);
                bits >>= size;
            }
            if (code == clear) {
                (next, size, lastLength) = (end + 1, symbolBits + 1, 0);
                continue;
            }
            if (code == end) {
                break;
            }
            if (lastLength > 0 && next < strings.Length) {
                strings[next++] = (lastStart, lastLength + 1);          // the last string and the first value of this one
                if (next + early == 1 << size && size < MostBits) {
                    size++;
                }
            }
            int start = written;
            if (code < clear) {
                output[written++] = (byte) code;
            } else if (code < next && lastLength > 0) {
                (int from, int length) = strings[code];
                length = Math.Min(length, output.Length - written);
                if (from + length <= written) {
                    output.Slice(from, length).CopyTo(output[written..]);
                } else {
                    for (int i = 0; i < length; i++) {                  // the string may end with its own first value
                        output[written + i] = output[from + i];
                    }
                }
                written += length;
            } else {
                throw new InvalidDataException("The packed data of the image is damaged.");
            }
            (lastStart, lastLength) = (start, written - start);
        }
        return written;
    }
}
