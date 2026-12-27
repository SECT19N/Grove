using System.Text.Json;
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate;

/// <summary>A published Whisper model that writes down speech.</summary>
/// <remarks>
/// <para>Use it to write down recordings. For a few fixed words, a small model of your own is enough.</para>
/// <para>It lies in a folder with config.json, generation_config.json, tokenizer.json and safetensors files, as on Hugging Face. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="SpeechToText" /></example>
public sealed class SpeechToText {
    const int SampleRate = 16000, WindowSeconds = 30, FrameSize = 400, Hop = 160, Bins = FrameSize / 2 + 1, Window = SampleRate * WindowSeconds;

    /// <summary>About 2 of the 32768 steps of a 16-bit recording.</summary>
    const float SilentLevel = 5e-5f;

    private readonly int start, end, transcribe, noTimes, noSpeech, bands;
    private readonly Dictionary<string, int> languages;
    private readonly bool[] isNeverWritten, isNeverFirst;

    internal SpeechToText(Whisper network, JsonTokenizer tokenizer, int bands, int vocabularySize, JsonElement settings) {
        Network = network;
        Tokenizer = tokenizer;
        this.bands = bands;
        start = settings.GetProperty("decoder_start_token_id").GetInt32();
        end = settings.GetProperty("eos_token_id").GetInt32();
        noTimes = settings.GetProperty("no_timestamps_token_id").GetInt32();
        noSpeech = noTimes - 1;
        bool knowsLanguages = settings.TryGetProperty("lang_to_id", out JsonElement ids);
        languages = knowsLanguages ? ids.EnumerateObject().ToDictionary(entry => entry.Name.Trim('<', '|', '>'), entry => entry.Value.GetInt32()) : [];
        transcribe = knowsLanguages ? settings.GetProperty("task_to_id").GetProperty("transcribe").GetInt32() : -1;
        isNeverWritten = new bool[vocabularySize];
        foreach (int id in Listed("suppress_tokens")) {
            isNeverWritten[id] = true;
        }
        Array.Fill(isNeverWritten, true, noSpeech, vocabularySize - noSpeech);                 // marks for silence and for times
        isNeverFirst = [.. isNeverWritten];
        foreach (int id in Listed("begin_suppress_tokens")) {
            isNeverFirst[id] = true;
        }

        IEnumerable<int> Listed(string name) => settings.TryGetProperty(name, out JsonElement list) && list.ValueKind is JsonValueKind.Array ? list.EnumerateArray().Select(id => id.GetInt32()).Where(id => id >= 0 && id < vocabularySize) : [];
    }

    /// <summary>The network, for training or for looking inside.</summary>
    public Whisper Network { get; }

    /// <summary>Turns token ids into text.</summary>
    public JsonTokenizer Tokenizer { get; }

    /// <summary>Short names of the languages, such as "en" and "de". Empty for models that know only English.</summary>
    public IReadOnlyCollection<string> Languages => languages.Keys;

    /// <summary>Reads a model.</summary>
    /// <param name="folder">Folder with the files of the model.</param>
    /// <param name="type">Number type for the large weights, or null for 32-bit numbers.</param>
    /// <returns>The model.</returns>
    public static SpeechToText Load(string folder, NumberType? type = null) {
        string configPath = Path.Combine(folder, "config.json");
        using JsonDocument config = LanguageModel.Read(configPath), settings = LanguageModel.Read(Path.Combine(folder, "generation_config.json"));
        JsonElement root = config.RootElement;
        string kind = root.TryGetProperty("model_type", out JsonElement name) ? name.GetString() ?? "" : "";
        if (kind is not "whisper") {
            throw new NotSupportedException($"{configPath} describes a model of the type '{kind}'. Only whisper is supported.");
        }
        if (root.TryGetProperty("activation_function", out JsonElement activation) && activation.GetString() is not "gelu") {
            throw new NotSupportedException($"{configPath} asks for the activation '{activation.GetString()}' (activation_function). Only gelu is supported.");
        }
        if (root.TryGetProperty("scale_embedding", out JsonElement scales) && scales.ValueKind is JsonValueKind.True) {
            throw new NotSupportedException($"{configPath} asks for scaled token vectors (scale_embedding), which Grove cannot do.");
        }
        int bands = Number("num_mel_bins"), vocabularySize = Number("vocab_size");
        Whisper network = new(vocabularySize, Part("encoder", Number("max_source_positions")), Part("decoder", Number("max_target_positions")));
        network.Build(Tensor.Zeros(1, bands, 4));
        if (type is not null) {
            network.Quantize(weight => weight.EndsWith("Weights", StringComparison.Ordinal) || weight.Contains(".feedForward.") && weight.EndsWith(".weights", StringComparison.Ordinal) || weight is "tokens" ? type.Value : NumberType.Float32);
        }
        Dictionary<string, WeightSource> tensors = LanguageModel.Tensors(folder);
        foreach (string key in tensors.Keys.Where(key => key.EndsWith(".k_proj.weight", StringComparison.Ordinal)).ToArray()) {
            int size = tensors[key].Shape[0];
            tensors[key.Replace(".weight", ".bias")] = new WeightSource([size], () => Tensor.Zeros(size));                    // the models have no offsets for the keys, which would change nothing anyway
        }
        WeightMap.Load(tensors, network, WeightMap.Rules(
            ("^proj_out\\.", null), ("^model\\.", ""), ("^encoder\\.conv1\\.", "firstConvolution."), ("^encoder\\.conv2\\.", "secondConvolution."),
            ("^encoder\\.embed_positions\\.weight$", "soundPositions.table"), ("^decoder\\.embed_positions\\.weight$", "textPositions.table"), ("^decoder\\.embed_tokens\\.weight$", "tokens"),
            ("^(encoder|decoder)\\.layer_norm\\.", "$1Norm."), ("^encoder\\.layers\\.(\\d+)\\.self_attn\\.", "encoder$1.attention."), ("^encoder\\.layers\\.(\\d+)\\.self_attn_layer_norm", "encoder$1.attentionNorm"),
            ("^(encoder|decoder)\\.layers\\.", "$1"), ("\\.self_attn\\.", ".selfAttention."), ("\\.encoder_attn\\.", ".crossAttention."),
            ("\\.self_attn_layer_norm", ".selfNorm"), ("\\.encoder_attn_layer_norm", ".crossNorm"), ("\\.final_layer_norm", ".feedForwardNorm"),
            ("\\.q_proj\\.", ".query_"), ("\\.k_proj\\.", ".key_"), ("\\.v_proj\\.", ".value_"), ("\\.out_proj\\.", ".output_"), ("_weight$", "Weights"), ("_bias$", "Bias"),
            ("\\.fc1\\.", ".feedForward.layers.0."), ("\\.fc2\\.", ".feedForward.layers.1."), ("Norm\\.weight$", "Norm.scale"), ("Norm\\.bias$", "Norm.shift"), ("\\.weight$", ".weights")), folder, outputsFirst: true);
        network.SetTraining(false);
        return new SpeechToText(network, JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json")), bands, vocabularySize, settings.RootElement);

        TransformerOptions Part(string part, int length) => new() { Features = Number("d_model"), Heads = Number($"{part}_attention_heads"), Layers = Number($"{part}_layers"), HiddenSize = Number($"{part}_ffn_dim"), MaxLength = length };
        int Number(string setting) => root.TryGetProperty(setting, out JsonElement value) && value.ValueKind is JsonValueKind.Number && value.TryGetInt32(out int number) && number > 0 ? number
            : throw new InvalidDataException($"{configPath} has no valid '{setting}'.");
    }

    /// <summary>Writes down what is said. Longer sounds are cut at a quiet moment into pieces of at most 30 seconds.</summary>
    /// <param name="samples">Sound with values from -1 to 1. <see cref="AudioFile.ReadMono"/> reads it from a file.</param>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="language">Short name such as "en", or null to find it out from the first piece.</param>
    /// <returns>The text. Empty if nobody speaks.</returns>
    public string Transcribe(float[] samples, int sampleRate, string? language = null) {
        if (language is not null && !languages.ContainsKey(language) && !(languages.Count is 0 && language is "en")) {
            throw new ArgumentException($"The model does not know the language '{language}'.", nameof(language));
        }
        using IDisposable pause = Autograd.NoGrad();
        samples = AudioTransforms.Resample(samples, sampleRate, SampleRate);
        List<string> texts = [];
        for (int position = 0; position < samples.Length;) {
            int length = PieceLength(samples.AsSpan(position));
            if (samples.AsSpan(position, length).IndexOfAnyExceptInRange(-SilentLevel, SilentLevel) < 0) {
                position += length;                                            // the model would make up a word
                continue;
            }
            Tensor sound = Network.Encode(Pitches(samples.AsSpan(position, length), bands).Unsqueeze(0));
            language ??= languages.Count > 0 ? FindLanguage(sound) : null;
            string text = Tokenizer.Decode(Write(sound, language)).Trim();
            if (text.Length > 0) {
                texts.Add(text);
            }
            position += length;
        }
        return string.Join(' ', texts);
    }

    /// <summary>Finds out which language is spoken in the first 30 seconds.</summary>
    /// <param name="samples">Sound with values from -1 to 1.</param>
    /// <param name="sampleRate">Samples per second.</param>
    /// <returns>Short name such as "en".</returns>
    public string DetectLanguage(float[] samples, int sampleRate) {
        if (languages.Count is 0) {
            return "en";
        }
        using IDisposable pause = Autograd.NoGrad();
        samples = AudioTransforms.Resample(samples, sampleRate, SampleRate);
        return FindLanguage(Network.Encode(Pitches(samples.AsSpan(0, Math.Min(samples.Length, Window)), bands).Unsqueeze(0)));
    }

    private string FindLanguage(Tensor sound) {
        float[] scores = Network.Decode(Tensor.Full(start, 1, 1), sound).ToArray();
        return languages.MaxBy(entry => scores[entry.Value]).Key;
    }

    /// <summary>Always takes the most likely token.</summary>
    internal List<int> Write(Tensor sound, string? language) {
        const double SilenceLimit = 0.6, DoubtLimit = -1;                      // the values of the published program
        List<int> prompt = language is null || languages.Count is 0 ? [start, noTimes] : [start, languages[language], transcribe, noTimes], tokens = [];
        (IKeyValueCache, ContextCache)[] caches = [.. Enumerable.Range(0, Network.DecoderLayerCount).Select(_ => ((IKeyValueCache) new KvCache(), new ContextCache()))];
        Tensor scores = Network.Decode(Tensor.FromArray([.. prompt.Select(id => (float) id)], 1, prompt.Count), sound, caches);
        float silence = Activations.Softmax(scores.Slice(1, 0, 1)).ToArray()[noSpeech];
        double certainty = 0;
        for (int longest = Network.MaxLength / 2; tokens.Count < longest;) {
            float[] last = Activations.LogSoftmax(scores.Slice(1, scores.Size(1) - 1, scores.Size(1))).ToArray();
            bool[] isHidden = tokens.Count is 0 ? isNeverFirst : isNeverWritten;
            int best = end;
            for (int id = 0; id < last.Length; id++) {
                if (!isHidden[id] && (last[id] > last[best] || isHidden[best])) {
                    best = id;
                }
            }
            certainty += last[best];
            if (best == end) {
                break;
            }
            tokens.Add(best);
            if (LoopLength(tokens) is int loop) {
                tokens.RemoveRange(tokens.Count - loop, loop);
                break;
            }
            scores = Network.Decode(Tensor.Full(best, 1, 1), sound, caches);
        }
        return silence > SilenceLimit && certainty / (tokens.Count + 1) < DoubtLimit ? [] : tokens;
    }

    /// <summary>With noise, the model sometimes repeats itself without end. Returns how many tokens at the end only repeat the ones before, once there are too many of them.</summary>
    internal static int? LoopLength(List<int> tokens) {
        const int LongestPattern = 20, Repeats = 5, Enough = 24;
        for (int pattern = 1; pattern <= LongestPattern; pattern++) {
            int same = 0;
            while (same + pattern < tokens.Count && tokens[^(same + 1)] == tokens[^(same + 1 + pattern)]) {
                same++;
            }
            if (same >= Math.Max(Enough, pattern * (Repeats - 1))) {
                return same;
            }
        }
        return null;
    }

    /// <summary>Everything if it fits. Otherwise up to the quietest tenth of a second in the last third, so that no word is cut.</summary>
    internal static int PieceLength(ReadOnlySpan<float> samples) {
        const int Part = SampleRate / 10;
        if (samples.Length <= Window) {
            return samples.Length;
        }
        int best = Window;
        double least = double.PositiveInfinity;
        for (int first = Window * 2 / 3; first + Part <= Window; first += Part) {
            double energy = 0;
            foreach (float value in samples.Slice(first, Part)) {
                energy += value * value;
            }
            if (energy <= least) {
                (least, best) = (energy, first + Part / 2);
            }
        }
        return best;
    }

    /// <summary>Loudness of the pitches over 30 seconds, calculated as in the training of Whisper.</summary>
    /// <param name="samples">Sound with 16000 samples per second, at most 30 seconds. Silence fills the rest.</param>
    /// <param name="bands">Number of pitch bands.</param>
    /// <returns>Tensor shaped [bands, 3000].</returns>
    internal static Tensor Pitches(ReadOnlySpan<float> samples, int bands) {
        const int Frames = Window / Hop, Side = FrameSize / 2;
        float[] padded = new float[Window + 2 * Side], frames = new float[Frames * FrameSize], cosines = new float[FrameSize * Bins], sines = new float[FrameSize * Bins];
        samples.CopyTo(padded.AsSpan(Side));
        for (int i = 1; i <= Side; i++) {                                       // the sound is mirrored at both ends
            padded[Side - i] = padded[Side + i];
            padded[Side + Window - 1 + i] = padded[Side + Window - 1 - i];
        }
        for (int i = 0; i < FrameSize; i++) {
            float weight = (float) (0.5 - 0.5 * Math.Cos(2 * Math.PI * i / FrameSize));
            for (int frame = 0; frame < Frames; frame++) {
                frames[frame * FrameSize + i] = padded[frame * Hop + i] * weight;
            }
            for (int bin = 0; bin < Bins; bin++) {
                (double sine, double cosine) = Math.SinCos(2 * Math.PI * (i * bin % FrameSize) / FrameSize);
                cosines[i * Bins + bin] = (float) cosine;
                sines[i * Bins + bin] = (float) sine;
            }
        }
        Tensor pieces = Tensor.FromArray(frames, Frames, FrameSize), real = pieces.MatMul(Tensor.FromArray(cosines, FrameSize, Bins)), imaginary = pieces.MatMul(Tensor.FromArray(sines, FrameSize, Bins));
        float[] logarithms = (real * real + imaginary * imaginary).MatMul(Tensor.FromArray(Filters(bands), Bins, bands)).ToArray();
        float largest = float.NegativeInfinity;
        for (int i = 0; i < logarithms.Length; i++) {
            logarithms[i] = MathF.Log10(Math.Max(logarithms[i], 1e-10f));
            largest = Math.Max(largest, logarithms[i]);
        }
        return Tensor.FromArray([.. logarithms.Select(value => (Math.Max(value, largest - 8) + 4) / 4)], Frames, bands).Transpose(0, 1);
    }

    /// <summary>Triangles of equal area that are evenly spread up to 1000 hertz and get wider above, [bins, bands]. This is another scale than <see cref="Signal.MelFilters"/>.</summary>
    internal static float[] Filters(int bands) {
        const double Straight = 200.0 / 3, Edge = 1000;
        double step = Math.Log(6.4) / 27, highest = Edge / Straight + Math.Log(SampleRate / 2 / Edge) / step;
        double[] corners = [.. Enumerable.Range(0, bands + 2).Select(i => i * highest / (bands + 1)).Select(mel => mel < Edge / Straight ? mel * Straight : Edge * Math.Exp(step * (mel - Edge / Straight)))];
        float[] filters = new float[Bins * bands];
        for (int bin = 0; bin < Bins; bin++) {
            double hertz = (double) bin * SampleRate / FrameSize;
            for (int band = 0; band < bands; band++) {
                double rise = (hertz - corners[band]) / (corners[band + 1] - corners[band]), fall = (corners[band + 2] - hertz) / (corners[band + 2] - corners[band + 1]);
                filters[bin * bands + band] = (float) (Math.Max(0, Math.Min(rise, fall)) * 2 / (corners[band + 2] - corners[band]));
            }
        }
        return filters;
    }
}
