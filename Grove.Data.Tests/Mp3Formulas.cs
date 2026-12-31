namespace Grove.Data.Tests;

/// <summary>One channel of one granule: 576 strengths of -1, 0 or 1, and how loud they are.</summary>
sealed record Mp3Part(int[] Values, int Pairs, int Gain, int Kind, bool IsMixed, int[] BlockGains, int Code, int[] Factors, bool HasBoost, int Step, bool PlainFours) {
    /// <summary>0 for long, 1 for mixed and 2 for short blocks.</summary>
    public int Shape => Kind is not 2 ? 0 : IsMixed ? 1 : 2;
}

/// <summary>Kind of the made-up file. Extension: 1 for directions, 2 for middle and side, 3 for both.</summary>
sealed record Mp3Kind(int Version, int RateIndex, bool IsMono, int Extension) {
    public bool IsMpeg1 => Version is 3;
    public int Channels => IsMono ? 1 : 2;
    public int Granules => IsMpeg1 ? 2 : 1;
    public int Rate => (new[] { 44100, 48000, 32000 })[RateIndex] / (Version switch { 3 => 1, 2 => 2, _ => 4 });
    public bool HasMidSide => !IsMono && Extension >= 2;
    public bool HasDirections => !IsMono && Extension % 2 is 1;

    /// <summary>Row in the tables of bands.</summary>
    public int Row => Math.Max(0, RateIndex + (Version switch { 3 => 6, 2 => 3, _ => 0 }) - 1);
}

/// <summary>Writes and reads MP3 frames with plain loops from the formulas of the standard, to compare the fast decoder with.</summary>
static class Mp3Formulas {
    /// <summary>Bits and number of the scale factors, group by group (ISO 11172-3, 2.4.2.7 and 13818-3, 2.4.3.2).</summary>
    static (int Bits, int Count)[] Groups(Mp3Kind kind, Mp3Part part, bool isDirection) {
        int code = part.Code, shape = part.Shape;
        (int, int)[] Join(int[] bits, params int[][] counts) => [.. bits.Zip(counts[shape])];
        if (kind.IsMpeg1) {
            int first = (new[] { 0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 })[code], second = (new[] { 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3 })[code];
            return shape is 0 ? [(first, 6), (first, 5), (second, 5), (second, 5)] : shape is 1 ? [(first, 17), (second, 18)] : [(first, 18), (second, 18)];
        }
        if (isDirection) {
            code /= 2;
            return code < 180 ? Join([code / 36, code % 36 / 6, code % 6], [7, 7, 7], [6, 15, 12], [12, 12, 12])
                : code < 244 ? Join([(code - 180) / 16, (code - 180) % 16 / 4, (code - 180) % 4, 0], [6, 6, 6, 3], [6, 12, 9, 6], [12, 9, 9, 6])
                : Join([(code - 244) / 3, (code - 244) % 3, 0], [8, 8, 5], [6, 18, 9], [15, 12, 9]);
        }
        return code < 400 ? Join([code / 16 / 5, code / 16 % 5, code % 16 / 4, code % 4], [6, 5, 5, 5], [6, 9, 9, 9], [9, 9, 9, 9])
            : code < 500 ? Join([(code - 400) / 4 / 5, (code - 400) / 4 % 5, (code - 400) % 4, 0], [6, 5, 7, 3], [6, 9, 12, 6], [9, 9, 12, 6])
            : Join([(code - 500) / 3, (code - 500) % 3], [11, 10], [15, 18], [18, 18]);
    }

    /// <summary>A made-up part whose numbers all fit into their bits.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="kind">Kind of the file.</param>
    /// <param name="isRight">Whether this is the second channel.</param>
    /// <param name="before">The part before in the same channel. Short blocks (2) only come after a start (1), and end with a stop (3).</param>
    /// <param name="left">The other channel, if both must have the same blocks.</param>
    public static Mp3Part Make(Random random, Mp3Kind kind, bool isRight, Mp3Part? before, Mp3Part? left) {
        bool isDirection = isRight && kind.HasDirections;
        int block = left?.Kind ?? (before?.Kind is 1 or 2 ? random.Next(2, 4) : random.Next(2)), used = isDirection ? 40 : random.Next(100, 577);
        bool isMixed = left?.IsMixed ?? (block is 1 ? !kind.HasDirections && kind is not { Version: 0, RateIndex: 2 } && random.Next(2) is 0 : block > 1 && before!.IsMixed);
        int[] values = [.. Enumerable.Range(0, 576).Select(line => line < used && random.Next(3) is 0 ? random.Next(2) * 2 - 1 : 0)];
        Mp3Part part = new(values, random.Next(used / 2 + 1), random.Next(165, 180), block, isMixed, [random.Next(3), random.Next(3), random.Next(3)], random.Next(kind.IsMpeg1 ? 16 : 512), [], random.Next(2) is 0, random.Next(1, 3), random.Next(2) is 0);
        return part with {
            Factors = [.. Groups(kind, part, isDirection).SelectMany(group => Enumerable.Range(0, group.Count).Select(_ => random.Next(1 << group.Bits)))],
            HasBoost = kind.IsMpeg1 ? part.HasBoost : part.Code >= 500
        };
    }

    /// <summary>Writes the frames. Each starts its data as early as it may, so most data lies in earlier frames.</summary>
    /// <param name="kind">Kind of the file.</param>
    /// <param name="frames">For each frame its granules, and in them the channels.</param>
    /// <param name="shared">Which groups of scale factors the second granule takes over from the first. They must be the same there.</param>
    public static byte[][] Write(Mp3Kind kind, Mp3Part[][][] frames, int shared = 0) {
        int sideBytes = kind.IsMpeg1 ? kind.IsMono ? 17 : 32 : kind.IsMono ? 9 : 17, bitRate = kind.IsMpeg1 ? 320 : 160;
        int size = (kind.IsMpeg1 ? 1152 : 576) * bitRate * 125 / kind.Rate, slot = size - 4 - sideBytes;
        List<byte> main = [];
        List<List<bool>> sides = [];
        for (int index = 0; index < frames.Length; index++) {
            while (index * slot - main.Count > (kind.IsMpeg1 ? 511 : 255)) {
                main.Add(0);
            }
            int back = index * slot - main.Count;
            Assert.True(back >= 0, "The made-up frame is too large.");
            List<bool> side = [], data = [];
            Put(side, back, kind.IsMpeg1 ? 9 : 8);
            Put(side, 0, kind.IsMpeg1 ? kind.IsMono ? 5 : 3 : kind.Channels);
            for (int channel = 0; kind.IsMpeg1 && channel < kind.Channels; channel++) {
                Put(side, shared, 4);
            }
            for (int granule = 0; granule < kind.Granules; granule++) {
                for (int channel = 0; channel < kind.Channels; channel++) {
                    Mp3Part part = frames[index][granule][channel];
                    int start = data.Count;
                    PutData(data, kind, part, channel is 1 && kind.HasDirections, granule is 1 ? shared : 0);
                    Put(side, data.Count - start, 12);
                    Put(side, part.Pairs, 9);
                    Put(side, part.Gain, 8);
                    Put(side, part.Code, kind.IsMpeg1 ? 4 : 9);
                    if (part.Kind is 0) {
                        foreach ((int value, int bits) in new[] { (0, 1), (1, 5), (1, 5), (1, 5), (5, 4), (3, 3) }) {
                            Put(side, value, bits);
                        }
                    } else {
                        foreach ((int value, int bits) in new[] { (1, 1), (part.Kind, 2), (part.IsMixed ? 1 : 0, 1), (1, 5), (1, 5), (part.BlockGains[0], 3), (part.BlockGains[1], 3), (part.BlockGains[2], 3) }) {
                            Put(side, value, bits);
                        }
                    }
                    if (kind.IsMpeg1) {
                        Put(side, part.HasBoost ? 1 : 0, 1);
                    }
                    Put(side, part.Step - 1, 1);
                    Put(side, part.PlainFours ? 1 : 0, 1);
                }
            }
            main.AddRange(Bytes(data));
            sides.Add(side);
            Assert.Equal(8 * sideBytes, side.Count);
        }
        while (main.Count < frames.Length * slot) {
            main.Add(0);
        }
        byte[] header = [0xFF, (byte) (0xE3 | kind.Version << 3), (byte) (14 << 4 | kind.RateIndex << 2), (byte) (kind.IsMono ? 0xC0 : kind.Extension is 0 ? 0 : 0x40 | kind.Extension << 4)];
        return [.. sides.Select((side, index) => (byte[]) [.. header, .. Bytes(side), .. main.GetRange(index * slot, slot)])];
    }

    static void Put(List<bool> bits, int value, int count) {
        for (int i = count - 1; i >= 0; i--) {
            bits.Add((value >> i & 1) is 1);
        }
    }

    static byte[] Bytes(List<bool> bits) => [.. bits.Chunk(8).Select(chunk => (byte) chunk.Select((bit, i) => bit ? 128 >> i : 0).Sum())];

    static void PutData(List<bool> bits, Mp3Kind kind, Mp3Part part, bool isDirection, int shared) {
        int next = 0, number = 0;
        foreach ((int width, int count) in Groups(kind, part, isDirection)) {
            for (int i = 0; i < count; i++, next++) {
                if ((shared & 8 >> number) is 0) {
                    Put(bits, part.Factors[next], width);
                }
            }
            number++;
        }
        int[] values = part.Values;
        void Signs(int from, int count) {
            foreach (int value in values.AsSpan(from, count)) {
                if (value is not 0) {
                    bits.Add(value < 0);
                }
            }
        }
        int line = 0;
        for (; line < 2 * part.Pairs; line += 2) {              // code table 1
            string code = (values[line], values[line + 1]) switch { (0, 0) => "1", (0, _) => "001", (_, 0) => "01", _ => "000" };
            bits.AddRange(code.Select(letter => letter is '1'));
            Signs(line, 2);
        }
        string[] fours = ["1", "0101", "0100", "00101", "0110", "000101", "00100", "000100", "0111", "00011", "00110", "000000", "00111", "000010", "000011", "000001"];
        for (; line + 4 <= 576 && values.AsSpan(line).IndexOfAnyExcept(0) >= 0; line += 4) {
            int number4 = Enumerable.Range(0, 4).Sum(i => values[line + i] is 0 ? 0 : 8 >> i);
            if (part.PlainFours) {
                Put(bits, 15 - number4, 4);
            } else {
                bits.AddRange(fours[number4].Select(letter => letter is '1'));
            }
            Signs(line, 4);
        }
        values.AsSpan(line).Clear();                            // two lines at the end may not fill a group of four
    }

    /// <summary>The sound of the frames, [channel][sample].</summary>
    public static double[][] Read(Mp3Kind kind, Mp3Part[][][] frames) {
        List<double>[] sound = [.. Enumerable.Range(0, kind.Channels).Select(_ => new List<double>())];
        double[][,] overlaps = [new double[32, 18], new double[32, 18]];
        double[][] histories = [new double[1024], new double[1024]];
        foreach (Mp3Part[] parts in frames.SelectMany(frame => frame)) {
            double[][] lines = [.. parts.Select(part => Strengths(kind, part))];
            if (kind.Channels is 2 && kind.Extension > 0) {
                JoinChannels(kind, parts, lines);
            }
            for (int channel = 0; channel < kind.Channels; channel++) {
                double[,] bands = Bands(kind, parts[channel], lines[channel], overlaps[channel]);
                Samples(bands, histories[channel], sound[channel]);
            }
        }
        return [.. sound.Select(channel => channel.ToArray())];
    }

    static byte[] Widths(Mp3Kind kind, Mp3Part part) => (part.Shape switch { 0 => Mp3Decoder.LongBands, 1 => Mp3Decoder.MixedBands, _ => Mp3Decoder.ShortBands })[kind.Row];

    static double[] Strengths(Mp3Kind kind, Mp3Part part) {
        int[] boost = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0];
        double[] result = new double[576];
        byte[] widths = Widths(kind, part);
        int longBands = part.Shape switch { 0 => 22, 1 => kind.IsMpeg1 ? 8 : 6, _ => 0 }, line = 0;
        for (int band = 0; band < widths.Length; band++) {
            int factor = band < part.Factors.Length ? part.Factors[band] : 0;                        // the highest band has none
            double power = part.Shape is 0
                ? (part.Gain - 210) / 4.0 - 0.5 * part.Step * (factor + (part.HasBoost ? boost[band] : 0))
                : (part.Gain - 210 - (band >= longBands ? 8 * part.BlockGains[(band - longBands) % 3] : 0)) / 4.0 - 0.5 * part.Step * factor;
            for (int i = 0; i < widths[band]; i++, line++) {
                result[line] = part.Values[line] * Math.Pow(2, power);
            }
        }
        Assert.Equal(576, line);
        return result;
    }

    static void JoinChannels(Mp3Kind kind, Mp3Part[] parts, double[][] lines) {
        byte[] widths = Widths(kind, parts[0]);
        int blocks = parts[0].Shape is 0 ? 1 : 3;
        int[] last = [-1, -1, -1];
        for (int band = 0, line = 0; band < widths.Length; line += widths[band++]) {
            if (lines[1].AsSpan(line, widths[band]).IndexOfAnyExcept(0.0) >= 0) {
                last[band % blocks] = band;
            }
        }
        // The largest number of a group means that the band has no direction. In MPEG 1 it is always 7.
        List<int> places = [];
        int[] own = parts[1].Factors;
        foreach ((int bits, int count) in kind.HasDirections ? Groups(kind, parts[1], true) : []) {
            for (int i = 0; i < count; i++) {
                int place = own[places.Count];
                places.Add(kind.IsMpeg1 ? place : bits > 0 && place == (1 << bits) - 1 ? 1000 : place);
            }
        }
        for (int band = 0, line = 0; band < widths.Length; line += widths[band++]) {
            int place = !kind.HasDirections || band <= last[band % blocks] ? 1000 : places[band < places.Count ? band : band - blocks];
            for (int i = line; i < line + widths[band]; i++) {
                double left = lines[0][i], right = lines[1][i];
                if (kind.IsMpeg1 && place < 7) {
                    double ratio = Math.Tan(place * Math.PI / 12);
                    (lines[0][i], lines[1][i]) = place is 6 ? (left, 0) : (left * ratio / (1 + ratio), left / (1 + ratio));
                } else if (!kind.IsMpeg1 && place < 1000) {
                    double quieter = left * Math.Pow(parts[1].Code % 2 is 1 ? 1 / Math.Sqrt(2) : 1 / Math.Pow(2, 0.25), (place + 1) / 2);
                    (lines[0][i], lines[1][i]) = place % 2 is 1 ? (quieter, left) : (left, quieter);
                } else if (kind.HasMidSide) {
                    (lines[0][i], lines[1][i]) = ((left + right) / Math.Sqrt(2), (left - right) / Math.Sqrt(2));
                }
            }
        }
    }

    static double[,] Bands(Mp3Kind kind, Mp3Part part, double[] lines, double[,] overlap) {
        double[] x = [.. lines];
        if (part.Shape > 0) {                                   // the three blocks of each band lie one after another, but are needed in turns
            byte[] widths = Widths(kind, part);
            for (int band = part.Shape is 2 ? 0 : kind.IsMpeg1 ? 8 : 6, line = widths.Take(band).Sum(width => width); band < widths.Length; line += 3 * widths[band], band += 3) {
                for (int i = 0; i < 3 * widths[band]; i++) {
                    x[line + 3 * (i % widths[band]) + i / widths[band]] = lines[line + i];
                }
            }
        }
        double[] leaks = [-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];
        for (int border = 1; border < (part.Shape switch { 0 => 32, 1 => 2, _ => 0 }); border++) {
            for (int i = 0; i < 8; i++) {
                double c = 1 / Math.Sqrt(1 + leaks[i] * leaks[i]), s = leaks[i] * c, below = x[18 * border - 1 - i], above = x[18 * border + i];
                (x[18 * border - 1 - i], x[18 * border + i]) = (below * c - above * s, above * c + below * s);
            }
        }
        double[,] result = new double[32, 18];
        for (int band = 0; band < 32; band++) {
            int shape = part.IsMixed && band < 2 ? 0 : part.Kind;
            double[] z = new double[36];
            if (shape is 2) {
                for (int block = 0; block < 3; block++) {
                    for (int i = 0; i < 12; i++) {
                        double sum = 0;
                        for (int k = 0; k < 6; k++) {
                            sum += x[18 * band + 3 * k + block] * ShortCosines[i, k];
                        }
                        z[6 + 6 * block + i] += sum * Math.Sin(Math.PI / 12 * (i + 0.5));
                    }
                }
            } else {
                for (int i = 0; i < 36; i++) {
                    double sum = 0;
                    for (int k = 0; k < 18; k++) {
                        sum += x[18 * band + k] * LongCosines[i, k];
                    }
                    double usual = Math.Sin(Math.PI / 36 * (i + 0.5));
                    z[i] = sum * (shape switch {
                        1 when i >= 18 => i < 24 ? 1 : i < 30 ? Math.Sin(Math.PI / 12 * (i - 17.5)) : 0,
                        3 when i < 18 => i < 6 ? 0 : i < 12 ? Math.Sin(Math.PI / 12 * (i - 5.5)) : 1,
                        _ => usual
                    });
                }
            }
            for (int i = 0; i < 18; i++) {
                result[band, i] = (z[i] + overlap[band, i]) * (band % 2 is 1 && i % 2 is 1 ? -1 : 1);
                overlap[band, i] = z[18 + i];
            }
        }
        return result;
    }

    static readonly double[,] ShortCosines = Cosines(12, 6, (i, k) => Math.PI / 24 * (2 * i + 7) * (2 * k + 1)), LongCosines = Cosines(36, 18, (i, k) => Math.PI / 72 * (2 * i + 19) * (2 * k + 1)),
        FilterCosines = Cosines(64, 32, (i, band) => Math.PI / 64 * (16 + i) * (2 * band + 1));

    static double[,] Cosines(int rows, int columns, Func<int, int, double> angle) {
        double[,] result = new double[rows, columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                result[row, column] = Math.Cos(angle(row, column));
            }
        }
        return result;
    }

    static readonly double[] Window = MakeWindow();

    /// <summary>The table D of the standard. The decoder keeps half of it, and the rest follows from its symmetry.</summary>
    static double[] MakeWindow() {
        double[] window = new double[512];
        double[] straight = [0, -29, 213, -459, 2037, -5153, 6574, -37489, 75038], middle = [-5, -104, 146, -1567, -45, -9727, -9975, -64019];
        for (int j = 0; j < 8; j++) {
            window[32 * j] = straight[j];
            window[32 * j + 16] = middle[j];
            for (int i = 1; i < 16; i++) {
                window[32 * j + i] = Mp3Decoder.Window[16 * (i - 1) + 2 * j];
                window[480 - 32 * j + i] = Mp3Decoder.Window[16 * (i - 1) + 2 * j + 1];
            }
        }
        window[256] = straight[8];
        int Turn(int place) => place / 64 % 2 is 0 ? 1 : -1;
        for (int place = 1; place < 512; place++) {
            if (place % 32 > 16 || place > 256 && place % 16 is 0) {
                window[place] = Turn(place) * Turn(512 - place) * window[512 - place];
            }
        }
        return [.. window.Select(value => value / 65536)];
    }

    static void Samples(double[,] bands, double[] history, List<double> sound) {
        for (int moment = 0; moment < 18; moment++) {
            Array.Copy(history, 0, history, 64, 960);
            for (int i = 0; i < 64; i++) {
                history[i] = 0;
                for (int band = 0; band < 32; band++) {
                    history[i] += FilterCosines[i, band] * bands[band, moment];
                }
            }
            for (int j = 0; j < 32; j++) {
                double sum = 0;
                for (int i = 0; i < 8; i++) {
                    sum += history[128 * i + j] * Window[64 * i + j] + history[128 * i + 96 + j] * Window[64 * i + 32 + j];
                }
                sound.Add(sum);
            }
        }
    }
}
