namespace Grove.Data.Tests;

/// <summary>Tests for MP3 files.</summary>
public sealed class Mp3Tests : IDisposable {
    static readonly Mp3Kind Usual = new(3, 0, IsMono: false, 0);
    private readonly TemporaryFolder folder = new();

    /// <inheritdoc/>
    public void Dispose() => folder.Dispose();

    static byte[] Tone => File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Sounds", "tone.mp3"));

    static byte[] Join(IEnumerable<byte[]> frames) => [.. frames.SelectMany(frame => frame)];

    static Mp3Part[][][] Make(Mp3Kind kind, int count, int seed) {
        Random random = new(seed);
        Mp3Part? left = null, right = null;
        return [.. Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, kind.Granules).Select(_ => {
            left = Mp3Formulas.Make(random, kind, isRight: false, left, null);
            right = kind.IsMono ? null : Mp3Formulas.Make(random, kind, isRight: true, right, kind.Extension > 0 ? left : null);
            return right is null ? new[] { left } : [left, right];
        }).ToArray())];
    }

    private (float[][] Channels, int SampleRate) Read(byte[] file, string name = "a.mp3") {
        File.WriteAllBytes(folder.File(name), file);
        return AudioFile.Read(folder.File(name));
    }

    static void Same(double[] expected, float[] actual) {
        Assert.Equal(expected.Length, actual.Length);
        Assert.InRange(expected.Max(Math.Abs), 0.001, 1);
        Assert.True(expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max() < 2e-6, $"largest error {expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max()}");
    }

    /// <summary>All nine sample rates and all ways to store two channels, with random blocks, give the sound of the formulas.</summary>
    [Theory]
    [InlineData(3), InlineData(2), InlineData(0)]
    public void EqualsTheFormulas(int version) {
        for (int rate = 0; rate < 3; rate++) {
            for (int extension = -1; extension < 4; extension++) {
                Mp3Kind kind = new(version, rate, IsMono: extension < 0, Math.Max(extension, 0));
                Mp3Part[][][] frames = Make(kind, 8, seed: 10 * rate + extension);
                byte[] file = Join(Mp3Formulas.Write(kind, frames));
                double[][] expected = Mp3Formulas.Read(kind, frames);
                (float[][] channels, int found) = Read(file);
                Assert.Equal(kind.Rate, found);
                Assert.Equal(kind.Channels, channels.Length);
                for (int channel = 0; channel < channels.Length; channel++) {
                    Same(expected[channel], channels[channel]);
                }
            }
        }
    }

    /// <summary>The second half of a frame can take over scale factors of the first.</summary>
    [Fact]
    public void SharedScaleFactors() {
        Mp3Kind kind = Usual with { IsMono = true };
        Random random = new(4);
        Mp3Part[][][] frames = [.. Enumerable.Range(0, 4).Select(_ => {
            Mp3Part first = Mp3Formulas.Make(random, kind, false, null, null) with { Kind = 0, IsMixed = false, Code = 15 };
            first = first with { Factors = [.. Enumerable.Range(0, 21).Select(band => random.Next(band < 11 ? 16 : 8))] };
            Mp3Part second = first with { Values = [.. first.Values.Reverse()], Factors = [.. first.Factors.Select((factor, band) => band is >= 6 and < 11 ? random.Next(16) : factor)] };
            return new[] { new[] { first }, [second with { Pairs = 288 }] };
        })];
        byte[] file = Join(Mp3Formulas.Write(kind, frames, shared: 0b1011));
        Same(Mp3Formulas.Read(kind, frames)[0], Read(file).Channels[0]);
    }

    /// <summary>Each code table holds each pair of values exactly once, so that no entry was lost or copied twice.</summary>
    [Fact]
    public void CodeTablesAreComplete() {
        int[] sizes = [1, 2, 3, 3, 0, 4, 4, 6, 6, 6, 8, 8, 8, 16, 0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16];
        for (int table = 0; table < 32; table++) {
            if (sizes[table] is 0) {
                continue;                                       // the standard leaves these two out
            }
            Dictionary<int, double> shares = [];
            void Visit(int from, int width, double share, int above) {
                for (int i = 0; i < 1 << width; i++) {
                    int leaf = Mp3Decoder.PairCodes[Mp3Decoder.PairStarts[table] + from + i];
                    if (leaf < 0) {
                        Visit(-(leaf >> 3), leaf & 7, share / (1 << width), above + width);
                    } else {
                        shares[leaf & 255] = shares.GetValueOrDefault(leaf & 255) + share / (1 << width) * Math.Pow(2, above + (leaf >> 8));
                    }
                }
            }
            Visit(0, 5, 1, 0);
            Assert.Equal(sizes[table] * sizes[table], shares.Count);
            Assert.All(shares, entry => Assert.Equal(1, entry.Value, 1e-9));
        }
        foreach (byte[] bands in (byte[][]) [.. Mp3Decoder.LongBands, .. Mp3Decoder.ShortBands, .. Mp3Decoder.MixedBands]) {
            Assert.Equal(576, bands.Sum(width => width));
        }
    }

    /// <summary>A file of the encoder in Windows: 1000 Hz on the left, and 440 Hz with half the loudness on the right.</summary>
    [Fact]
    public void ReadsARealFile() {
        (float[][] channels, int rate) = Read(Tone, "wrong-name.wav");
        Assert.Equal(44100, rate);
        Assert.Equal([14976, 14976], channels.Select(channel => channel.Length));
        double Strength(float[] sound, double hertz) {
            double a = 0, b = 0;
            for (int i = 4000; i < 4000 + 4410; i++) {           // whole periods of both tones
                a += sound[i] * Math.Cos(2 * Math.PI * hertz * i / rate) / 2205;
                b += sound[i] * Math.Sin(2 * Math.PI * hertz * i / rate) / 2205;
            }
            return Math.Sqrt(a * a + b * b);
        }
        Assert.InRange(Strength(channels[0], 1000), 0.495, 0.505);
        Assert.InRange(Strength(channels[1], 440), 0.2475, 0.2525);
        Assert.InRange(Strength(channels[0], 440), 0, 0.002);
        Assert.InRange(Strength(channels[1], 1000), 0, 0.002);

        Directory.CreateDirectory(folder.File("tones"));
        File.WriteAllBytes(folder.File("tones/a.MP3"), Tone);
        Assert.Equal([5433], new AudioFolder(folder.File(""), 16000)[0].Input.Shape);
    }

    /// <summary>Tags, junk between the frames, a cut end and a missing start change nothing else.</summary>
    [Fact]
    public void WhatIsAroundTheSound() {
        byte[][] frames = Mp3Formulas.Write(Usual, Make(Usual, 12, seed: 5));
        float[] whole = Read(Join(frames)).Channels[0];
        Assert.Equal(12 * 1152, whole.Length);
        byte[] front = [.. "ID3"u8, 3, 0, 0, 0, 0, 1, 2, .. Enumerable.Repeat((byte) 0xFF, 130)], id3 = [.. "TAG"u8, .. new byte[125]];
        byte[] ape = [.. "APETAGEX"u8, 0, 0, 0, 0, 40, 0, 0, 0, .. new byte[7], 128, .. new byte[8], .. new byte[8], .. "APETAGEX"u8, 0, 0, 0, 0, 40, 0, 0, 0, .. new byte[7], 128, .. new byte[8]];
        Assert.Equal(whole, Read([.. front, .. front, .. Join(frames), .. ape, .. id3]).Channels[0]);
        Assert.Equal(whole, Read([.. new byte[700], .. Join(frames), .. new byte[700]]).Channels[0]);
        Assert.Equal(whole, Read([.. Join(frames), .. "LYRICSBEGIN and more"u8]).Channels[0]);
        Assert.Equal(whole[..(11 * 1152)], Read(Join(frames)[..^10]).Channels[0]);

        // The next frame has no data any more, because it lay in front of the junk. Two frames later, all is as before.
        float[] repaired = Read([.. Join(frames[..5]), .. Enumerable.Repeat((byte) 0x55, 50), .. Join(frames[5..])]).Channels[0];
        Assert.Equal(whole.Length, repaired.Length);
        Assert.Equal(whole[..(5 * 1152)], repaired[..(5 * 1152)]);
        Assert.Equal(whole[(8 * 1152)..], repaired[(8 * 1152)..]);

        float[] late = Read(Join(frames[1..])).Channels[0];
        Assert.Equal(11 * 1152, late.Length);
        Assert.All(late[..1152], value => Assert.Equal(0, value));
        Assert.Equal(whole[(4 * 1152)..], late[(3 * 1152)..]);
    }

    /// <summary>The first frame can tell how much silence the encoder added. It is cut off, but only at an end that is there.</summary>
    [Fact]
    public void InfoFrame() {
        byte[][] frames = Mp3Formulas.Write(Usual, Make(Usual, 6, seed: 6));
        float[] whole = Read(Join(frames)).Channels[1];
        byte[] info = [.. frames[0][..4], .. new byte[32], .. "Info"u8, 0, 0, 0, 1, 0, 0, 0, 6, .. "LAME3.100"u8, .. new byte[12], 576 >> 4, (576 & 15) << 4 | 1000 >> 8, 1000 & 255];
        Array.Resize(ref info, frames[0].Length);
        Assert.Equal(whole[(576 + 529)..^(1000 - 529)], Read([.. info, .. Join(frames)]).Channels[1]);
        Assert.Equal(whole[(576 + 529)..(5 * 1152)], Read([.. info, .. Join(frames[..5])]).Channels[1]);
        info.AsSpan(48, 24).Clear();
        Assert.Equal(whole, Read([.. info, .. Join(frames)]).Channels[1]);
        Assert.Throws<InvalidDataException>(() => Read(info));                  // describes a sound that is not there
    }

    /// <summary>Damaged files give a sound or a clear error, never a crash.</summary>
    [Fact]
    public void DamagedFilesAreExplained() {
        byte[][] files = [Tone[..3000], Join(Mp3Formulas.Write(Usual with { Extension = 3 }, Make(Usual with { Extension = 3 }, 4, seed: 7))), Join(Mp3Formulas.Write(new Mp3Kind(2, 1, false, 1), Make(new Mp3Kind(2, 1, false, 1), 4, seed: 8)))];
        Parallel.For(0, 2000, trial => {
            Random random = new(trial);
            byte[] broken = [.. files[trial % files.Length]];
            for (int i = 0; i < 1 + trial % 20; i++) {
                broken[random.Next(broken.Length)] = (byte) random.Next(256);
            }
            try {
                (float[][] channels, _) = Mp3Decoder.Decode(broken.AsSpan(0, trial % 5 is 0 ? random.Next(broken.Length) : broken.Length));
                Assert.All(channels, channel => Assert.True(channel.All(value => value is >= -1 and <= 1)));
            } catch (Exception error) when (error is InvalidDataException or NotSupportedException) {
                // This is what callers expect.
            }
        });
    }

    /// <summary>What cannot be read is named.</summary>
    [Fact]
    public void OtherKindsThrow() {
        byte[] layer2 = [0xFF, 0xFD, 0x80, 0x00, .. new byte[414]];              // 128000 bits and 44100 samples per second: 417 bytes and sometimes one more
        Assert.Contains("Layer", Assert.Throws<NotSupportedException>(() => Read(Join([layer2[..417], layer2[..417], layer2[..417]]))).Message);
        byte[] first = Join(Mp3Formulas.Write(Usual, Make(Usual, 4, seed: 1)));
        Mp3Kind mono = Usual with { IsMono = true }, slower = Usual with { RateIndex = 2 };
        Assert.Contains("changes", Assert.Throws<NotSupportedException>(() => Read([.. first, .. Join(Mp3Formulas.Write(mono, Make(mono, 4, seed: 1)))])).Message);
        Assert.Contains("changes", Assert.Throws<NotSupportedException>(() => Read([.. first, .. Join(Mp3Formulas.Write(slower, Make(slower, 4, seed: 1)))])).Message);
        Assert.Contains("not a WAV, FLAC or MP3", Assert.Throws<InvalidDataException>(() => Read([.. "Just some text"u8])).Message);
        Assert.Throws<InvalidDataException>(() => Read([]));
        // Many starts of frames without a bit rate: each frame still needs room for its own description, so a small file cannot become an endless sound.
        Assert.InRange(Read(Join(Enumerable.Repeat<byte[]>([0xFF, 0xFB, 0, 0], 2000))).Channels[0].Length, 0, 8000 / 36 * 1152);
    }
}
