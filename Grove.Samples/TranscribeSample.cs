using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Generate;

namespace Grove.Samples;

/// <summary>Writes down what is said in a recording.</summary>
static class TranscribeSample {
    /// <summary>Prints the text of one file.</summary>
    /// <param name="arguments">A WAV, FLAC or MP3 file, and the language, such as "en". Without a language, the model finds it out.</param>
    public static void Run(string[] arguments) {
        if (arguments.Length is 0) {
            throw new ArgumentException("Name a WAV, FLAC or MP3 file with speech.");
        }
        (float[] samples, int rate) = AudioFile.ReadMono(arguments[0]);
        SpeechToText model = SpeechToText.Load(WhisperTiny());
        Stopwatch watch = Stopwatch.StartNew();
        string language = arguments.Length > 1 ? arguments[1] : model.DetectLanguage(samples, rate);
        Console.WriteLine(model.Transcribe(samples, rate, language));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\n{(double) samples.Length / rate:F0} s of sound in the language '{language}', written down in {watch.Elapsed.TotalSeconds:F1} s"));
    }

    /// <summary>whisper-tiny (Apache 2.0), 151 MB.</summary>
    static string WhisperTiny() {
        const string Address = "https://huggingface.co/openai/whisper-tiny/resolve/main/";
        string folder = Path.Combine(Download.DefaultFolder("models"), "whisper-tiny");
        foreach ((string file, string checksum) in new[] {
            ("config.json", "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98"), ("generation_config.json", "a5d5325911f16e74001a72fa13d6e208eee51548f994646de1f4b4cc8b35b512"),
            ("tokenizer.json", "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"), ("model.safetensors", "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395")
        }) {
            Download.Fetch(folder, Address + file, checksum, allowed: true);
        }
        return folder;
    }
}
