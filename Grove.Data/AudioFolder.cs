using Grove.Core;

namespace Grove.Data;

/// <summary>Sounds as WAV, FLAC or MP3 files, sorted into folders by class. The input of each sample is the sound itself, [samples], with one channel and one rate for all files.</summary>
/// <remarks>
/// <para>Use it if every sound belongs to one class. To write down speech, use <c>SpeechToText</c> or train a <c>SpeechReader</c>.</para>
/// <para>Turn the sounds into pictures of their pitches in the loader: new Compose(new SoundAugment(16000), new LogMel(16000), new HideBands()).OnInput(). More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="AudioFolder" /></example>
public sealed class AudioFolder : IDataset<Sample>, IVersioned {
    static readonly string[] OtherFormats = [".ogg", ".m4a", ".aac", ".wma", ".opus", ".aif", ".aiff"];

    private readonly (string Path, int Class)[] files;
    private readonly string folder;
    private readonly int sampleRate;
    private readonly int? length;

    /// <summary>Finds the sounds. They are read when they are used.</summary>
    /// <param name="folder">Folder that holds the class folders. They may have folders inside.</param>
    /// <param name="sampleRate">Samples per second to convert all files to. 16000 is usual for speech.</param>
    /// <param name="seconds">Length to bring all sounds to, or null to keep them as they are. Long ones lose both ends, short ones get silence around them.</param>
    /// <param name="classOf">Gets the path of a sound inside the folder, such as "dogs/1.wav", and returns its class, or null to leave it out. Null means <see cref="ImageFolder.TopFolder"/>.</param>
    /// <param name="classes">Known class names in the wanted order, or null to collect them.</param>
    public AudioFolder(string folder, int sampleRate = 16000, double? seconds = null, Func<string, string?>? classOf = null, IReadOnlyList<string>? classes = null) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        this.folder = folder;
        this.sampleRate = sampleRate;
        length = seconds is null ? null : Math.Max(1, (int) (seconds.Value * sampleRate));
        (files, Classes, Skipped) = ClassFiles.Find(folder, AudioFile.Extensions, OtherFormats, "WAV, FLAC or MP3 files", classOf, classes);
    }

    /// <summary>Class names. A target of 2 means the third name.</summary>
    public string[] Classes { get; }

    /// <summary>Sounds that are not used, because Grove cannot read their format or they have no class.</summary>
    public IReadOnlyList<string> Skipped { get; }

    /// <summary>Class of each sound, for samplers.</summary>
    public int[] Labels => Array.ConvertAll(files, file => file.Class);

    /// <summary>Path of each sound inside the folder, with / between the folders. Useful for keeping all sounds of one speaker on the same side of a split.</summary>
    public string[] Names => Array.ConvertAll(files, file => Path.GetRelativePath(folder, file.Path).Replace('\\', '/'));

    /// <inheritdoc/>
    public int Count => files.Length;

    /// <inheritdoc/>
    public Sample this[int index] {
        get {
            (float[] samples, int rate) = AudioFile.ReadMono(files[index].Path);
            samples = rate == sampleRate ? samples : AudioTransforms.Resample(samples, rate, sampleRate);
            samples = length is null ? samples : AudioTransforms.Fit(samples, length.Value);
            return new Sample(Tensor.FromArray(samples, samples.Length), Tensor.Full(files[index].Class));
        }
    }

    /// <inheritdoc/>
    public string Version => $"audio|{sampleRate}|{length}|" + string.Join('|', files.Select(file => {
        FileInfo info = new(file.Path);
        return $"{file.Path}:{file.Class}:{info.Length}:{info.LastWriteTimeUtc.Ticks}";
    }));
}

/// <summary>Finds files that are sorted into classes.</summary>
static class ClassFiles {
    /// <summary>Lists the readable files with their classes, ordered by class.</summary>
    public static ((string Path, int Class)[] Files, string[] Classes, List<string> Skipped) Find(string folder, IReadOnlyCollection<string> readable, string[] otherFormats, string kind,
                                                                                                  Func<string, string?>? classOf, IReadOnlyList<string>? classes) {
        classOf ??= ImageFolder.TopFolder;
        List<(string Path, string Class)> found = [];
        List<string> skipped = [];
        foreach (string path in Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal)) {
            string extension = Path.GetExtension(path);
            bool isReadable = readable.Contains(extension, StringComparer.OrdinalIgnoreCase);
            if (!isReadable && !otherFormats.Contains(extension, StringComparer.OrdinalIgnoreCase)) {
                continue;                               // something else, such as a text file
            }
            if (isReadable && classOf(Path.GetRelativePath(folder, path).Replace('\\', '/')) is string name) {
                found.Add((path, name));
            } else {
                skipped.Add(path);
            }
        }
        if (found.Count is 0) {
            throw new ArgumentException($"No {kind} in the class folders of {folder}." + (skipped.Count > 0 ? $" {skipped.Count} other files were skipped." : ""), nameof(folder));
        }
        string[] names = classes is null ? [.. found.Select(file => file.Class).Distinct().Order(StringComparer.Ordinal)] : [.. classes];
        Dictionary<string, int> ids = names.Index().ToDictionary(entry => entry.Item, entry => entry.Index);
        return ([.. found.Select(file => (file.Path, ids.TryGetValue(file.Class, out int id) ? id
            : throw new ArgumentException($"{file.Path} has the class '{file.Class}', which is not one of: {string.Join(", ", names)}.", nameof(classes)))).OrderBy(file => file.Item2)], names, skipped);
    }
}

/// <summary>Changes a sound a little, as if another person had spoken it in another room. Input is the sound itself, [samples].</summary>
/// <param name="SampleRate">Samples per second.</param>
/// <param name="Speed">Largest change of speed. 0.15 means up to 15 percent faster or slower. The pitch changes with it.</param>
/// <param name="NoiseChance">How often to add noise.</param>
/// <param name="LeastSignal">Loudness of the sound over the strongest noise, in decibels. Lower is noisier.</param>
/// <param name="KeepLength">Bring the result back to its old length, at a random place. Turn it off for speech with text, where nothing may be lost.</param>
public sealed record SoundAugment(int SampleRate, float Speed = 0.15f, float NoiseChance = 0.5f, float LeastSignal = 10, bool KeepLength = true) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) {
        const float SignalRange = 25;
        float[] samples = input.ToArray();
        float speed = 1 + Speed * (2 * random.NextSingle() - 1);
        samples = AudioTransforms.ResampleLinear(samples, (int) (SampleRate * speed), SampleRate);
        if (KeepLength) {
            samples = AudioTransforms.Fit(samples, input.Size(0), random);
        }
        if (random.NextSingle() < NoiseChance && samples.Any(sample => sample is not 0)) {
            samples = AudioTransforms.AddWhiteNoise(samples, LeastSignal + SignalRange * random.NextSingle(), random);
        }
        return Tensor.FromArray(samples, samples.Length);
    }
}

/// <summary>Turns a sound, [samples], into a picture of its pitches over time. Each picture gets mean 0 and spread 1, so the loudness of the recording does not matter.</summary>
/// <remarks>Networks learn far more easily from this picture than from the raw sound. Train <c>Networks.AudioCnn</c> on it. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="LogMel" /></example>
/// <param name="SampleRate">Samples per second.</param>
/// <param name="Bands">Number of pitch bands, the height of the picture.</param>
/// <param name="WindowSeconds">Sound looked at for one column. It is rounded up to a power of two in samples.</param>
/// <param name="HopSeconds">Time between two columns.</param>
/// <param name="TimeFirst">False gives [1, bands, times], like a gray image. True gives [times, bands], which <see cref="Collate.Pad"/> can join for sounds of different length.</param>
public sealed record LogMel(int SampleRate, int Bands = 40, double WindowSeconds = 0.025, double HopSeconds = 0.01, bool TimeFirst = false) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) {
        if (input.Rank is not 1) {
            throw new ArgumentException($"A sound must be shaped [samples], not [{string.Join(", ", input.Shape)}].", nameof(input));
        }
        int window = (int) System.Numerics.BitOperations.RoundUpToPowerOf2((uint) (WindowSeconds * SampleRate)), hop = Math.Max(1, (int) (HopSeconds * SampleRate));
        float[] samples = input.ToArray();
        samples = samples.Length < window ? AudioTransforms.Fit(samples, window) : samples;
        Tensor picture = AudioTransforms.LogMel(samples, SampleRate, window, hop, Bands);
        Tensor centered = picture - picture.Mean();
        picture = centered / (centered.Square().Mean().Sqrt() + 1e-5f);
        return TimeFirst ? picture.Permute(1, 0) : picture.Unsqueeze(0);
    }
}

/// <summary>Hides random bands and stretches of time (SpecAugment), so the model does not rely on a single clue. Input is the output of <see cref="LogMel"/>.</summary>
/// <param name="LargestBand">Most bands to hide at once. It happens twice.</param>
/// <param name="LargestTime">Most columns to hide at once. It happens twice. Keep it short for speech with text, so that no whole word disappears.</param>
public sealed record HideBands(int LargestBand = 8, int LargestTime = 10) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => input.Rank is 3 ? Hide(input.Squeeze(0), random).Unsqueeze(0) : Hide(input.Permute(1, 0), random).Permute(1, 0);

    private Tensor Hide(Tensor picture, Random random) => AudioTransforms.SpecAugment(picture, random, largestBand: LargestBand, largestTime: LargestTime);
}
