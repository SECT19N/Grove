using System.Text.Json;
using Grove.IO;
using Grove.Models;
using Grove.Nn;

namespace Grove.Generate.Tests;

/// <summary>Tests for writing down speech, with a tiny made-up model in the published file format.</summary>
public sealed class SpeechToTextTests : IDisposable {
    private const int Size = 8, Words = 8, Vocabulary = 24, Start = 9, English = 10, German = 11, Transcribe = 13, NoTimes = 17;
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private void Write(string name, object content) => File.WriteAllText(Path.Combine(folder, name), JsonSerializer.Serialize(content));

    private void WriteModel(string activation = "gelu") {
        Write("config.json", new {
            model_type = "whisper", activation_function = activation, d_model = Size, vocab_size = Vocabulary, num_mel_bins = 6, max_source_positions = 1500, max_target_positions = 12,
            encoder_layers = 1, encoder_attention_heads = 2, encoder_ffn_dim = 12, decoder_layers = 2, decoder_attention_heads = 4, decoder_ffn_dim = 10
        });
        Write("generation_config.json", new Dictionary<string, object> {
            ["decoder_start_token_id"] = Start, ["eos_token_id"] = Words, ["no_timestamps_token_id"] = NoTimes, ["suppress_tokens"] = new[] { 3 }, ["begin_suppress_tokens"] = new[] { 1, Words },
            ["lang_to_id"] = new Dictionary<string, int> { ["<|en|>"] = English, ["<|de|>"] = German }, ["task_to_id"] = new { transcribe = Transcribe, translate = 12 }
        });
        Write("tokenizer.json", new {
            added_tokens = Enumerable.Range(Words, Vocabulary - Words).Select(id => new { id, content = $"<|{id}|>", special = true }), pre_tokenizer = new { type = "ByteLevel", add_prefix_space = false },
            model = new { type = "BPE", vocab = "abcdefgh".Index().ToDictionary(entry => entry.Item.ToString(), entry => entry.Index), merges = Array.Empty<string>() }
        });
        Tensor.Seed(3);
        Dictionary<string, Tensor> tensors = [];
        void Add(string name, params int[] shape) => tensors["model." + name] = 0.5f * Tensor.Randn(shape);
        void Dense(string name, int outputs, int inputs, bool hasBias = true) {
            Add(name + ".weight", outputs, inputs);
            if (hasBias) {
                Add(name + ".bias", outputs);
            }
        }
        void Norm(string name) {
            Add(name + ".weight", Size);
            Add(name + ".bias", Size);
        }
        void Attention(string name) {
            Dense(name + ".q_proj", Size, Size);
            Dense(name + ".k_proj", Size, Size, hasBias: false);
            Dense(name + ".v_proj", Size, Size);
            Dense(name + ".out_proj", Size, Size);
        }
        Add("encoder.conv1.weight", Size, 6, 3);
        Add("encoder.conv1.bias", Size);
        Add("encoder.conv2.weight", Size, Size, 3);
        Add("encoder.conv2.bias", Size);
        Add("encoder.embed_positions.weight", 1500, Size);
        Add("decoder.embed_positions.weight", 12, Size);
        Add("decoder.embed_tokens.weight", Vocabulary, Size);
        Norm("encoder.layer_norm");
        Norm("decoder.layer_norm");
        foreach ((string layer, int hidden) in new[] { ("encoder.layers.0", 12), ("decoder.layers.0", 10), ("decoder.layers.1", 10) }) {
            Attention(layer + ".self_attn");
            Norm(layer + ".self_attn_layer_norm");
            Dense(layer + ".fc1", hidden, Size);
            Dense(layer + ".fc2", Size, hidden);
            Norm(layer + ".final_layer_norm");
            if (layer.StartsWith("decoder", StringComparison.Ordinal)) {
                Attention(layer + ".encoder_attn");
                Norm(layer + ".encoder_attn_layer_norm");
            }
        }
        Safetensors.Save(Path.Combine(folder, "model.safetensors"), tensors);
    }

    /// <summary>With caches, the text is the same as when everything is computed again for each token. Hidden tokens never appear.</summary>
    [Fact]
    public void WritesTheMostLikelyTokens() {
        WriteModel();
        SpeechToText model = SpeechToText.Load(folder);
        Assert.Equal(["en", "de"], model.Languages);
        bool isDifferent = false;
        foreach (int seed in Enumerable.Range(0, 6)) {
            Tensor.Seed(seed);
            Tensor sound = model.Network.Encode(3f * Tensor.Randn(1, 6, 40));
            List<int> expected = [];
            while (expected.Count < 6) {
                float[] tokens = [Start, German, Transcribe, NoTimes, .. expected];
                float[] scores = model.Network.Decode(Tensor.FromArray(tokens, 1, tokens.Length), sound).ToArray()[^Vocabulary..];
                int best = Enumerable.Range(0, NoTimes - 1).Where(id => id is not 3 && (expected.Count > 0 || id is not (1 or Words))).MaxBy(id => scores[id]);
                if (best is Words) {
                    break;
                }
                expected.Add(best);
            }
            List<int> actual = model.Write(sound, "de");
            Assert.True(actual.Count is 0 || expected.SequenceEqual(actual));                  // nothing at all if the model believes that nobody speaks
            isDifferent |= actual.Distinct().Count() > 1;
        }
        Assert.True(isDifferent);
        Assert.Throws<ArgumentException>(() => model.Transcribe(new float[100], 16000, "fr"));
        Assert.Contains(model.DetectLanguage(new float[100], 16000), model.Languages);
    }

    /// <summary>Settings that would give wrong results are refused by name.</summary>
    [Fact]
    public void RefusesOtherModels() {
        WriteModel(activation: "relu");
        Assert.Contains("activation_function", Assert.Throws<NotSupportedException>(() => SpeechToText.Load(folder)).Message);
        Write("config.json", new { model_type = "wav2vec2" });
        Assert.Contains("wav2vec2", Assert.Throws<NotSupportedException>(() => SpeechToText.Load(folder)).Message);
    }

    /// <summary>Some values of the table that is published with whisper-tiny.</summary>
    [Fact]
    public void FiltersAreThePublishedOnes() {
        float[] filters = SpeechToText.Filters(80);
        foreach ((int band, int bin, double expected) in new[] { (0, 1, 0.02486259490251541), (10, 10, 0.01990821771323681), (40, 43, 0.014735566452145576), (60, 93, 0.006591092795133591), (79, 192, 0.0031647118739783764) }) {
            Assert.Equal(expected, filters[bin * 80 + band], 7);
        }
    }

    /// <summary>A tone lights up its own band, the values keep their distance to the largest one, and the rest of the 30 seconds is silent.</summary>
    [Fact]
    public void PitchesOfATone() {
        float[] tone = [.. Enumerable.Range(0, 16000).Select(i => (float) Math.Sin(2 * Math.PI * 1000 * i / 16000))];
        Tensor pitches = SpeechToText.Pitches(tone, 80);
        Assert.Equal([80, 3000], pitches.Shape);
        float[] middle = pitches.Slice(1, 50, 51).ToArray(), after = pitches.Slice(1, 200, 201).ToArray();
        Assert.InRange(Array.IndexOf(middle, middle.Max()), 25, 28);
        Assert.Equal(2, middle.Max() - after.Max(), 0.1);
    }

    /// <summary>Silence has no text, and an endless loop is cut down to one round. Repeating a word a few times is allowed.</summary>
    [Fact]
    public void SilenceAndLoops() {
        WriteModel();
        Assert.Equal("", SpeechToText.Load(folder).Transcribe(new float[20000], 16000, "en"));
        Assert.Null(SpeechToText.LoopLength([5, 1, 1, 1, 1, 1, 1]));
        Assert.Null(SpeechToText.LoopLength([.. Enumerable.Range(0, 200)]));
        List<int> loop = [7, 8, .. Enumerable.Range(0, 30).Select(i => i % 3)];
        Assert.Equal(27, SpeechToText.LoopLength(loop));
    }

    /// <summary>A long sound is cut in the pause between two words.</summary>
    [Fact]
    public void CutsWhereItIsQuiet() {
        float[] sound = new float[16000 * 40];
        Array.Fill(sound, 0.3f);
        Array.Fill(sound, 0.01f, 16000 * 24, 8000);
        Assert.InRange(SpeechToText.PieceLength(sound), 16000 * 24, 16000 * 24 + 8000);
        Assert.Equal(16000 * 30, SpeechToText.PieceLength(sound.AsSpan(0, 16000 * 30)));
    }
}
