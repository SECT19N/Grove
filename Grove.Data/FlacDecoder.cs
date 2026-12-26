using System.Buffers.Binary;
using System.Numerics;
using System.Security.Cryptography;

namespace Grove.Data;

/// <summary>Unpacks FLAC files. FLAC guesses each sample from the ones before it and stores only the error, so nothing is lost.</summary>
static class FlacDecoder {
    const string Damaged = "The FLAC file is damaged.";

    /// <summary>Weights of the last samples in the fixed guesses of order 0 to 4, newest first.</summary>
    static readonly int[][] FixedWeights = [[], [1], [2, -1], [3, -3, 1], [4, -6, 4, -1]];

    /// <summary>Checks how the file starts.</summary>
    public static bool IsFlac(ReadOnlySpan<byte> file) => file[Math.Min(TagLength(file), file.Length)..].StartsWith("fLaC"u8);

    /// <summary>Unpacks a whole file and compares it with the checksums inside.</summary>
    /// <param name="file">File contents.</param>
    /// <returns>One array per channel with values from -1 to 1, and the samples per second.</returns>
    public static (float[][] Channels, int SampleRate) Decode(byte[] file) {
        int position = TagLength(file) + 4, rate = 0, channelCount = 0, bits = 0;
        long total = 0;
        byte[] checksum = [];
        for (bool isLast = false; !isLast;) {
            ReadOnlySpan<byte> header = file.AsSpan(position, 4);
            isLast = header[0] >= 128;
            int kind = header[0] & 127, length = header[1] << 16 | header[2] << 8 | header[3];
            ReadOnlySpan<byte> content = file.AsSpan(position + 4, length);
            if (kind is 0) {
                ulong packed = BinaryPrimitives.ReadUInt64BigEndian(content[10..]);
                rate = (int) (packed >> 44);
                channelCount = (int) (packed >> 41 & 7) + 1;
                bits = (int) (packed >> 36 & 31) + 1;
                total = (long) (packed & 0xFFFFFFFFF);
                checksum = content.Slice(18, 16).ToArray();
            }
            position += 4 + length;
        }
        if (rate is 0 || bits < 4) {
            throw new InvalidDataException(Damaged);
        }

        List<long[][]> blocks = [];
        Bits reader = new(file, position);
        long count = 0;
        while (total is 0 ? reader.Position + 2 <= file.Length && file[reader.Position] is 0xFF && file[reader.Position + 1] is 0xF8 or 0xF9 : count < total) {
            long[][] block = ReadFrame(reader, channelCount, bits, rate);
            blocks.Add(block);
            count += block[0].Length;
        }
        if ((total > 0 && count != total) || (checksum.Any(value => value is not 0) && !Checksum(blocks, bits).AsSpan().SequenceEqual(checksum))) {
            throw new InvalidDataException(Damaged);
        }
        float scale = 1f / (1L << (bits - 1));
        float[][] channels = new float[channelCount][];
        for (int channel = 0; channel < channelCount; channel++) {
            channels[channel] = new float[checked((int) count)];
            int start = 0;
            foreach (long[][] block in blocks) {
                for (int i = 0; i < block[channel].Length; i++) {
                    channels[channel][start + i] = block[channel][i] * scale;
                }
                start += block[channel].Length;
            }
        }
        return (channels, rate);
    }

    /// <summary>Some programs put a tag with title and artist before the sound. It is skipped.</summary>
    static int TagLength(ReadOnlySpan<byte> file)
        => file.Length >= 10 && file.StartsWith("ID3"u8) ? 10 + ((file[6] & 127) << 21 | (file[7] & 127) << 14 | (file[8] & 127) << 7 | file[9] & 127) : 0;

    static long[][] ReadFrame(Bits reader, int channelCount, int bits, int rate) {
        int start = reader.Position;
        if (reader.Read(15) is not 0x7FFC) {
            throw new InvalidDataException(Damaged);
        }
        reader.Read(1);                                             // says if the number below counts frames or samples
        int sizeCode = (int) reader.Read(4), rateCode = (int) reader.Read(4), layout = (int) reader.Read(4), bitsCode = (int) reader.Read(3);
        reader.Read(1);
        int first = (int) reader.Read(8);                           // the number of the frame, stored like a letter in UTF-8
        for (int mask = 0x40; first >= 0xC0 && (first & mask) is not 0; mask >>= 1) {
            reader.Read(8);
        }
        int size = sizeCode switch { 0 => throw new InvalidDataException(Damaged), 1 => 192, <= 5 => 576 << (sizeCode - 2), 6 => (int) reader.Read(8) + 1, 7 => (int) reader.Read(16) + 1, _ => 256 << (sizeCode - 8) };
        int ownRate = rateCode switch {
            1 => 88200, 2 => 176400, 3 => 192000, 4 => 8000, 5 => 16000, 6 => 22050, 7 => 24000, 8 => 32000, 9 => 44100, 10 => 48000, 11 => 96000,
            12 => (int) reader.Read(8) * 1000, 13 => (int) reader.Read(16), 14 => (int) reader.Read(16) * 10, 15 => throw new InvalidDataException(Damaged), _ => rate
        };
        int ownBits = bitsCode switch { 1 => 8, 2 => 12, 4 => 16, 5 => 20, 6 => 24, 7 => 32, 3 => throw new InvalidDataException(Damaged), _ => bits };
        bool isHeaderFine = reader.CheckSum(start, reader.Position, 8, 0x07) == reader.Read(8);
        int own = layout < 8 ? layout + 1 : layout < 11 ? 2 : throw new InvalidDataException(Damaged);
        if (!isHeaderFine) {
            throw new InvalidDataException(Damaged);
        }
        if (own != channelCount || ownBits != bits || ownRate != rate) {
            throw new NotSupportedException("The FLAC file changes its channels, bits or sample rate on the way. That is not supported.");
        }

        // Two channels are often stored as one of them and the difference, which needs one more bit.
        long[][] channels = new long[channelCount][];
        for (int channel = 0; channel < channelCount; channel++) {
            channels[channel] = ReadChannel(reader, size, bits + (layout is 8 or 10 && channel is 1 || layout is 9 && channel is 0 ? 1 : 0));
        }
        reader.Align();
        if (reader.CheckSum(start, reader.Position, 16, 0x8005) != reader.Read(16)) {
            throw new InvalidDataException(Damaged);
        }
        for (int i = 0; layout >= 8 && i < size; i++) {
            long a = channels[0][i], b = channels[1][i];
            (channels[0][i], channels[1][i]) = layout switch {
                8 => (a, a - b),
                9 => (a + b, b),
                _ => ((2 * a + (b & 1) + b) >> 1, (2 * a + (b & 1) - b) >> 1)              // the mean lost its last bit, which the difference still has
            };
        }
        return channels;
    }

    static long[] ReadChannel(Bits reader, int size, int bits) {
        if (reader.Read(1) is not 0) {
            throw new InvalidDataException(Damaged);
        }
        int kind = (int) reader.Read(6), unused = reader.Read(1) is 1 ? reader.CountZeros() + 1 : 0;
        bits -= unused;
        if (bits <= 0) {
            throw new InvalidDataException(Damaged);
        }
        long[] values = new long[size];
        if (kind is 0) {
            Array.Fill(values, reader.ReadSigned(bits));
        } else if (kind is 1) {
            for (int i = 0; i < size; i++) {
                values[i] = reader.ReadSigned(bits);
            }
        } else if (kind is (>= 8 and <= 12) or >= 32) {
            int order = kind >= 32 ? kind - 31 : kind - 8, shift = 0;
            if (order > size) {
                throw new InvalidDataException(Damaged);
            }
            for (int i = 0; i < order; i++) {
                values[i] = reader.ReadSigned(bits);
            }
            int[] weights;
            if (kind >= 32) {
                int precision = (int) reader.Read(4) + 1;
                shift = (int) reader.ReadSigned(5);
                if (precision is 16 || shift < 0) {
                    throw new InvalidDataException(Damaged);
                }
                weights = new int[order];
                for (int i = 0; i < order; i++) {
                    weights[i] = (int) reader.ReadSigned(precision);
                }
            } else {
                weights = FixedWeights[order];
            }
            ReadErrors(reader, values, order);
            for (int i = order; i < size; i++) {
                long guess = 0;
                for (int back = 0; back < weights.Length; back++) {
                    guess += weights[back] * values[i - 1 - back];
                }
                values[i] += guess >> shift;
            }
        } else {
            throw new InvalidDataException(Damaged);
        }
        for (int i = 0; unused > 0 && i < size; i++) {
            values[i] <<= unused;
        }
        return values;
    }

    /// <summary>Reads the errors of the guesses. Each part of the block has its own number of plain bits, and what does not fit is written as a row of zeros.</summary>
    static void ReadErrors(Bits reader, long[] values, int order) {
        int method = (int) reader.Read(2), parts = 1 << (int) reader.Read(4), length = values.Length / parts;
        if (method > 1 || length * parts != values.Length || length < order) {
            throw new InvalidDataException(Damaged);
        }
        int widthBits = method is 0 ? 4 : 5, escape = (1 << widthBits) - 1;
        for (int part = 0; part < parts; part++) {
            int plain = (int) reader.Read(widthBits), raw = plain == escape ? (int) reader.Read(5) : -1;
            for (int i = part is 0 ? order : part * length; i < (part + 1) * length; i++) {
                if (raw >= 0) {
                    values[i] = raw is 0 ? 0 : reader.ReadSigned(raw);
                } else {
                    ulong folded = (ulong) reader.CountZeros() << plain | reader.Read(plain);
                    values[i] = (long) (folded >> 1) ^ -(long) (folded & 1);
                }
            }
        }
    }

    /// <summary>MD5 of the unpacked samples, channel by channel for each moment.</summary>
    static byte[] Checksum(List<long[][]> blocks, int bits) {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.MD5);
        int width = (bits + 7) / 8;
        foreach (long[][] block in blocks) {
            byte[] bytes = new byte[block.Length * block[0].Length * width];
            int position = 0;
            for (int i = 0; i < block[0].Length; i++) {
                foreach (long[] channel in block) {
                    for (int part = 0; part < width; part++) {
                        bytes[position++] = (byte) (channel[i] >> (8 * part));
                    }
                }
            }
            hash.AppendData(bytes);
        }
        return hash.GetHashAndReset();
    }

    /// <summary>Reads single bits, highest first.</summary>
    sealed class Bits(byte[] file, int start) {
        private int next = start, held;                             // held bits are the lowest ones of the store
        private ulong store;

        /// <summary>First byte that is not used yet. Only exact between bytes.</summary>
        public int Position => next - held / 8;

        /// <summary>Reads up to 32 bits.</summary>
        public uint Read(int count) {
            if (count is 0) {
                return 0;
            }
            while (held < count) {
                Fill();
            }
            held -= count;
            return (uint) (store >> held & ((1UL << count) - 1));
        }

        /// <summary>Reads a number with a sign, up to 33 bits.</summary>
        public long ReadSigned(int count) {
            long value = count > 32 ? (long) Read(count - 32) << 32 | Read(32) : Read(count);
            return value << (64 - count) >> (64 - count);
        }

        /// <summary>Counts zeros up to the next one, and skips that one as well.</summary>
        public int CountZeros() {
            int zeros = 0;
            while (true) {
                if (held is 0) {
                    Fill();
                }
                ulong rest = store & ((1UL << held) - 1);
                if (rest is not 0) {
                    int leading = BitOperations.LeadingZeroCount(rest) - (64 - held);
                    held -= leading + 1;
                    return zeros + leading;
                }
                zeros += held;
                held = 0;
            }
        }

        /// <summary>Skips to the start of the next byte.</summary>
        public void Align() => held -= held % 8;

        /// <summary>Checksum of a part of the file, 8 or 16 bits wide.</summary>
        public uint CheckSum(int from, int to, int width, uint pattern) {
            uint sum = 0, top = 1u << (width - 1), all = (top << 1) - 1;
            for (int i = from; i < to; i++) {
                sum ^= (uint) file[i] << (width - 8);
                for (int bit = 0; bit < 8; bit++) {
                    sum = ((sum & top) is not 0 ? sum << 1 ^ pattern : sum << 1) & all;
                }
            }
            return sum;
        }

        private void Fill() {
            if (next >= file.Length) {
                throw new InvalidDataException(Damaged);
            }
            store = store << 8 | file[next++];
            held += 8;
        }
    }
}
