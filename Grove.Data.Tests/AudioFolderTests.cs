namespace Grove.Data.Tests;

/// <summary>Tests for folders of sounds and their transforms.</summary>
public sealed class AudioFolderTests : IDisposable {
    private readonly TemporaryFolder folder = new();

    /// <inheritdoc/>
    public void Dispose() => folder.Dispose();

    static float[] Tone(double hertz, int length, int rate) => [.. Enumerable.Range(0, length).Select(i => (float) (0.5 * Math.Sin(2 * Math.PI * hertz * i / rate)))];

    private void Write(string name, float[] samples, int rate) {
        string path = folder.File(name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        WavFile.Write(path, samples, rate);
    }

    /// <summary>All sounds get one rate and one length, and other formats are reported.</summary>
    [Fact]
    public void ReadsClassesAndRates() {
        Write("low/a.wav", Tone(300, 8000, 8000), 8000);
        Write("high/b.wav", Tone(2000, 16000, 16000), 16000);
        Write("high/deep/c.wav", Tone(2000, 1000, 8000), 8000);
        File.WriteAllText(folder.File("low/d.mp3"), "x");
        AudioFolder sounds = new(folder.File(""), 8000, seconds: 0.5);
        Assert.Equal(["high", "low"], sounds.Classes);
        Assert.Equal(["high/b.wav", "high/deep/c.wav", "low/a.wav"], sounds.Names);
        Assert.Equal([0, 0, 1], sounds.Labels);
        Assert.Single(sounds.Skipped);
        Assert.All(Enumerable.Range(0, 3), i => Assert.Equal([4000], sounds[i].Input.Shape));
        Check.Close(Tone(300, 8000, 8000)[2000..6000], sounds[2].Input, 1e-3);
        Assert.InRange(sounds[1].Input.ToArray().TakeWhile(value => value is 0).Count(), 1499, 1501);       // silence on both sides
        AudioFolder whole = new(folder.File(""), 8000);
        Assert.Equal([8000], whole[0].Input.Shape);
        Assert.Equal([1000], whole[1].Input.Shape);
        Assert.NotEqual(sounds.Version, whole.Version);
        Assert.Throws<ArgumentException>(() => new AudioFolder(folder.File(""), classOf: _ => null));
    }

    /// <summary>A higher tone lies in a higher band, the loudness does not matter, and both layouts agree.</summary>
    [Fact]
    public void PicturesOfPitch() {
        LogMel picture = new(8000, Bands: 20);
        int Loudest(double hertz) => (int) picture.Apply(Tensor.FromArray(Tone(hertz, 4000, 8000), 4000), new Random(0)).Squeeze(0).Mean(1).Argmax(0).Item();
        Assert.True(Loudest(300) < Loudest(1000) && Loudest(1000) < Loudest(3000));
        Tensor sound = Tensor.Randn(4000), image = picture.Apply(sound, new Random(0)), rows = (picture with { TimeFirst = true }).Apply(sound, new Random(0));
        Assert.Equal([1, 20, 1 + (4000 - 256) / 80], image.Shape);
        Check.Close(image.Squeeze(0).Permute(1, 0).ToArray(), rows);
        Check.Close(image.ToArray(), picture.Apply(0.1f * sound, new Random(0)), 1e-3);
        Assert.Equal([1, 20, 1], picture.Apply(Tensor.Ones(10), new Random(0)).Shape);
        Assert.All(picture.Apply(Tensor.Zeros(1000), new Random(0)).ToArray(), value => Assert.True(float.IsFinite(value)));
    }

    /// <summary>Augmentation keeps the length only if asked, and works in a pipeline for both layouts.</summary>
    [Fact]
    public void Augmentation() {
        Tensor sound = Tensor.FromArray(Tone(500, 4000, 8000), 4000);
        int[] lengths = [.. Enumerable.Range(0, 20).Select(seed => new SoundAugment(8000, KeepLength: false).Apply(sound, new Random(seed)).Size(0))];
        Assert.True(lengths.Min() is > 3400 and < 3900 && lengths.Max() is > 4100 and < 4800);
        foreach (bool timeFirst in new[] { false, true }) {
            LogMel picture = new(8000, TimeFirst: timeFirst);
            Tensor changed = new Compose(new SoundAugment(8000), picture, new HideBands()).Apply(sound, new Random(3));
            Assert.Equal(picture.Apply(sound, new Random(0)).Shape, changed.Shape);
        }
        Assert.All(new SoundAugment(8000, NoiseChance: 1).Apply(Tensor.Zeros(500), new Random(1)).ToArray(), value => Assert.Equal(0, value));
        Assert.Equal([3, 4], AudioTransforms.Fit([1, 2, 3, 4, 5, 6], 2));
        Assert.Equal([0, 1, 2, 0], AudioTransforms.Fit([1, 2], 4));
    }
}
