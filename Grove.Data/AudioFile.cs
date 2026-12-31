namespace Grove.Data;

/// <summary>Reads sound files. The format is found from the content, not from the name. Samples run from -1 to 1.</summary>
/// <remarks>Use it for single sounds. For a folder of training sounds, use <see cref="AudioFolder"/>. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="LogMel" /></example>
public static class AudioFile {
    /// <summary>Endings of the files that can be read.</summary>
    internal static readonly string[] Extensions = [".wav", ".flac", ".mp3"];

    /// <summary>Reads a WAV, FLAC or MP3 file.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>One array per channel, and the samples per second.</returns>
    public static (float[][] Channels, int SampleRate) Read(string path) {
        byte[] file = File.ReadAllBytes(path);
        try {
            return FlacDecoder.IsFlac(file) ? FlacDecoder.Decode(file) : !WavFile.IsWav(file) && Mp3Decoder.IsMp3(file) ? Mp3Decoder.Decode(file) : WavFile.Decode(file);
        } catch (ArgumentOutOfRangeException error) {
            throw new InvalidDataException($"{path} is damaged.", error);
        } catch (InvalidDataException error) {
            throw new InvalidDataException($"{path}: {error.Message}", error);
        }
    }

    /// <summary>Reads a WAV, FLAC or MP3 file and averages its channels.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>The samples, and how many there are per second.</returns>
    public static (float[] Samples, int SampleRate) ReadMono(string path) {
        (float[][] channels, int rate) = Read(path);
        return (Average(channels), rate);
    }

    /// <summary>The mean of all channels.</summary>
    internal static float[] Average(float[][] channels) {
        float[] mono = new float[channels[0].Length];
        foreach (float[] channel in channels) {
            for (int i = 0; i < mono.Length; i++) {
                mono[i] += channel[i] / channels.Length;
            }
        }
        return mono;
    }
}
