using System.Numerics;
using System.Text.Json;
using Grove.IO;
using Grove.Nn;
using Grove.Models;
using Grove.Text;

namespace Grove.Generate.Tests;

/// <summary>Tests for loading published language models. They use tiny made-up ones in the same file format.</summary>
public sealed class LanguageModelTests : IDisposable {
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private static readonly string[] Special = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];

    /// <summary>One token for each byte that can be seen, for the space and for the line break, and the special ones.</summary>
    private static readonly string[] Tokens = [.. Enumerable.Range(33, 94).Select(value => ((char) value).ToString()), "Ġ", "Ċ", .. Special];

    private void Write(string name, object content) => File.WriteAllText(Path.Combine(folder, name), JsonSerializer.Serialize(content));

    private static Dictionary<string, object?> Config(string type, bool tied) => new() {
        ["model_type"] = type, ["hidden_size"] = 16, ["num_attention_heads"] = 4, ["num_key_value_heads"] = 2, ["num_hidden_layers"] = 2, ["intermediate_size"] = 24, ["max_position_embeddings"] = 64,
        ["vocab_size"] = Tokens.Length, ["rms_norm_eps"] = 1e-5, ["rope_theta"] = 50000.0, ["tie_word_embeddings"] = tied, ["hidden_act"] = "silu", ["rope_scaling"] = null, ["eos_token_id"] = Tokens.Length - 1
    };

    /// <summary>Writes random weights under the names of published models, spread over two files.</summary>
    private Dictionary<string, Tensor> WriteModel(string type, bool tied, object? rope = null) {
        int head = type is "qwen3" ? 6 : 4;
        Dictionary<string, object?> config = Config(type, tied);
        if (type is "qwen3") {
            config["head_dim"] = head;
        }
        config[rope is Dictionary<string, object> ? "rope_parameters" : "rope_scaling"] = rope;
        Write("config.json", config);
        Write("generation_config.json", new { eos_token_id = new[] { 96, 97 } });
        Write("tokenizer_config.json", new { chat_template = "{% if messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nbe nice<|im_end|>\n' }}{% endif %}" });
        Write("tokenizer.json", new {
            added_tokens = Special.Select(content => new { id = Array.IndexOf(Tokens, content), content, special = true }), pre_tokenizer = new { type = "ByteLevel", add_prefix_space = false },
            model = new { type = "BPE", vocab = Tokens.Index().ToDictionary(entry => entry.Item, entry => entry.Index), merges = Array.Empty<string>() }
        });
        Tensor.Seed(3);
        Dictionary<string, Tensor> tensors = new() { ["model.embed_tokens.weight"] = Tensor.Randn(Tokens.Length, 16), ["model.norm.weight"] = Tensor.Rand(16) + 0.5f };
        if (!tied) {
            tensors["lm_head.weight"] = Tensor.Randn(Tokens.Length, 16);
        }
        for (int layer = 0; layer < 2; layer++) {
            string start = $"model.layers.{layer}.";
            foreach ((string name, int[] shape) in new (string, int[])[] { ("self_attn.q_proj", [4 * head, 16]), ("self_attn.k_proj", [2 * head, 16]), ("self_attn.v_proj", [2 * head, 16]), ("self_attn.o_proj", [16, 4 * head]), ("mlp.gate_proj", [24, 16]), ("mlp.up_proj", [24, 16]), ("mlp.down_proj", [16, 24]) }) {
                tensors[$"{start}{name}.weight"] = 0.3f * Tensor.Randn(shape);
                if (type is "qwen2" && shape is [_, 16] && name[..4] is "self" && !name.Contains("o_proj")) {
                    tensors[$"{start}{name}.bias"] = Tensor.Randn(shape[0]);
                }
            }
            if (type is "qwen3") {
                tensors[$"{start}self_attn.q_norm.weight"] = Tensor.Rand(head) + 0.5f;
                tensors[$"{start}self_attn.k_norm.weight"] = Tensor.Rand(head) + 0.5f;
            }
            tensors[$"{start}input_layernorm.weight"] = Tensor.Rand(16) + 0.5f;
            tensors[$"{start}post_attention_layernorm.weight"] = Tensor.Rand(16) + 0.5f;
        }
        string[] names = [.. tensors.Keys];
        for (int part = 0; part < 2; part++) {
            Safetensors.Save(Path.Combine(folder, $"part{part}.safetensors"), names.Where((_, i) => i % 2 == part).ToDictionary(name => name, name => tensors[name]));
        }
        Write("model.safetensors.index.json", new { weight_map = names.Index().ToDictionary(entry => entry.Item, entry => $"part{entry.Index % 2}.safetensors") });
        return tensors;
    }

    /// <summary>The published calculation, written with plain loops for one text. Positions are turned as complex numbers.</summary>
    static double[] Scores(Dictionary<string, Tensor> tensors, int[] tokens, Func<double, double>? slow = null) {
        const int Size = 16, Heads = 4, Groups = 2;
        int HeadSize = tensors["model.layers.0.self_attn.q_proj.weight"].Size(0) / Heads;
        double[][] x = [.. tokens.Select(token => Row("model.embed_tokens.weight", token, Size))];
        for (int layer = 0; layer < 2; layer++) {
            string start = $"model.layers.{layer}.";
            double[][] normed = [.. x.Select(row => Norm(row, start + "input_layernorm.weight"))];
            double[][] queries = Project(normed, "self_attn.q_proj"), keys = Project(normed, "self_attn.k_proj"), values = Project(normed, "self_attn.v_proj"), joined = [.. x.Select(_ => new double[Heads * HeadSize])];
            if (tensors.ContainsKey(start + "self_attn.q_norm.weight")) {
                queries = [.. queries.Select(row => row.Chunk(HeadSize).SelectMany(part => Norm(part, start + "self_attn.q_norm.weight")).ToArray())];
                keys = [.. keys.Select(row => row.Chunk(HeadSize).SelectMany(part => Norm(part, start + "self_attn.k_norm.weight")).ToArray())];
            }
            for (int head = 0; head < Heads; head++) {
                int shared = head / (Heads / Groups);
                for (int time = 0; time < x.Length; time++) {
                    double[] weights = [.. Enumerable.Range(0, time + 1).Select(other => Math.Exp(Enumerable.Range(0, HeadSize / 2).Sum(pair
                        => (Turn(queries[time], head, pair, time) * Complex.Conjugate(Turn(keys[other], shared, pair, other))).Real) / Math.Sqrt(HeadSize)))];
                    for (int i = 0; i < HeadSize; i++) {
                        joined[time][head * HeadSize + i] = weights.Select((weight, other) => weight * values[other][shared * HeadSize + i]).Sum() / weights.Sum();
                    }
                }
            }
            x = Add(x, Project(joined, "self_attn.o_proj"));
            normed = [.. x.Select(row => Norm(row, start + "post_attention_layernorm.weight"))];
            double[][] gate = Project(normed, "mlp.gate_proj"), up = Project(normed, "mlp.up_proj");
            x = Add(x, Project([.. gate.Zip(up, (a, b) => a.Zip(b, (c, d) => c / (1 + Math.Exp(-c)) * d).ToArray())], "mlp.down_proj"));

            double[][] Project(double[][] rows, string name) {
                Tensor? bias = tensors.GetValueOrDefault($"{start}{name}.bias");
                int outputs = tensors[$"{start}{name}.weight"].Size(0);
                return [.. rows.Select(row => Enumerable.Range(0, outputs).Select(i => Dot(row, Row($"{start}{name}.weight", i, row.Length)) + (bias?.ToArray()[i] ?? 0)).ToArray())];
            }
        }
        double[] last = Norm(x[^1], "model.norm.weight");
        return [.. Enumerable.Range(0, Tokens.Length).Select(token => Dot(last, Row(tensors.ContainsKey("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight", token, Size)))];

        double[] Row(string name, int row, int width) => [.. tensors[name].ToArray()[(row * width)..((row + 1) * width)].Select(value => (double) value)];
        double[] Norm(double[] row, string name) => [.. row.Zip(Row(name, 0, row.Length), (value, scale) => value * scale / Math.Sqrt(row.Average(other => other * other) + 1e-5))];
        static double Dot(double[] a, double[] b) => a.Zip(b, (c, d) => c * d).Sum();
        static double[][] Add(double[][] a, double[][] b) => [.. a.Zip(b, (c, d) => c.Zip(d, (e, f) => e + f).ToArray())];
        // The two halves of a head are the real and the imaginary parts.
        Complex Turn(double[] row, int head, int pair, int time)
            => new Complex(row[head * HeadSize + pair], row[head * HeadSize + pair + HeadSize / 2]) * Complex.FromPolarCoordinates(1, time * (slow ?? (own => own))(Math.Pow(50000, -2.0 * pair / HeadSize)));
    }

    /// <summary>Scores are those of the published formulas, for both families, with shared and separate tables.</summary>
    [Theory]
    [InlineData("llama", true), InlineData("llama", false), InlineData("qwen2", true), InlineData("mistral", false), InlineData("qwen3", true)]
    public void MatchesTheFormulas(string type, bool tied) {
        Dictionary<string, Tensor> tensors = WriteModel(type, tied);
        LanguageModel model = LanguageModel.Load(folder);
        int[] tokens = [5, 90, 5, 33, 0, 71];
        Tensor scores = model.Network.Forward(Tensor.FromArray([.. tokens.Select(token => (float) token)], 1, tokens.Length), null, last: 1);
        Assert.Equal([1, 1, Tokens.Length], scores.Shape);
        Check.Close([.. Scores(tensors, tokens).Select(value => (float) value)], scores, 1e-3);
        Tensor all = model.Network.Forward(Tensor.FromArray([.. tokens.Select(token => (float) token)], 1, tokens.Length));
        Check.Close(scores.ToArray(), all.Slice(1, tokens.Length - 1, tokens.Length), 1e-5);
    }

    /// <summary>Stretched rotary positions follow the published formula, in the old and the new place in the settings, and with a cache.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void StretchesPositions(bool isNewer) {
        // With these limits, the first rotation stays and the second one is between the two.
        object rope = isNewer ? new Dictionary<string, object> { ["rope_type"] = "llama3", ["rope_theta"] = 50000.0, ["factor"] = 8.0, ["low_freq_factor"] = 1.0, ["high_freq_factor"] = 4.0, ["original_max_position_embeddings"] = 3000 }
            : new { rope_type = "llama3", factor = 8.0, low_freq_factor = 1.0, high_freq_factor = 4.0, original_max_position_embeddings = 3000 };
        Dictionary<string, Tensor> tensors = WriteModel("llama", true, rope);
        LanguageModel model = LanguageModel.Load(folder);
        int[] tokens = [5, 90, 5, 33, 0, 71];
        double[] expected = Scores(tensors, tokens, Slow);
        Assert.NotEqual(Slow(Math.Pow(50000, -0.5)), Math.Pow(50000, -0.5));
        Tensor input = Tensor.FromArray([.. tokens.Select(token => (float) token)], 1, tokens.Length);
        Check.Close([.. expected.Select(value => (float) value)], model.Network.Forward(input, null, last: 1), 1e-3);
        KvCache[] caches = [new(), new()];
        model.Network.Forward(input.Slice(1, 0, 4), caches);
        Check.Close([.. expected.Select(value => (float) value)], model.Network.Forward(input.Slice(1, 4, 6), caches, last: 1), 1e-3);

        static double Slow(double frequency) {
            double wave = 2 * Math.PI / frequency;
            if (wave > 3000 / 1.0) {
                return frequency / 8;
            }
            if (wave < 3000 / 4.0) {
                return frequency;
            }
            double part = (3000 / wave - 1.0) / (4.0 - 1.0);
            return (1 - part) * frequency / 8 + part * frequency;
        }
    }

    /// <summary>Answers start from the marks of the model, stop at its end tokens, and arrive in pieces.</summary>
    [Fact]
    public void AnswersInPieces() {
        WriteModel("llama", true);
        LanguageModel model = LanguageModel.Load(folder, NumberType.Int8);
        Assert.Equal([96, 97], model.StopTokens);
        int[] prompt = model.Chat!.Encode([new ChatMessage(ChatTemplate.User, "hi")]);
        Assert.Equal("system\nbe nice\nuser\nhi\nassistant\n", model.Tokenizer.Decode(prompt));
        GenerationOptions options = new() { MaxTokens = 20, StopTokens = [98] };
        string answer = string.Concat(model.Answer([new ChatMessage(ChatTemplate.User, "hi")], new Random(4), options));
        Assert.Equal(model.Tokenizer.Decode(Generator.Generate(model.Network, prompt, new Random(4), options with { StopTokens = [96, 97, 98] })), answer);
        Assert.NotEmpty(string.Concat(model.Continue("once", new Random(4), options)));
    }

    /// <summary>Writes the same model as a GGUF file, in the way of llama.cpp.</summary>
    private string WriteGguf(string type, Dictionary<string, Tensor> tensors, float[]? factors = null, string rules = "smollm", float rotaryBase = 50000) {
        const uint Whole = 4, Real = 6, Text = 8, List = 9;
        string path = Path.Combine(folder, "model.gguf");
        int head = tensors["model.layers.0.self_attn.q_proj.weight"].Size(0) / 4;
        (string Name, uint Kind, object Value)[] settings = [
            ("general.architecture", Text, type), ($"{type}.embedding_length", Whole, 16u), ($"{type}.attention.head_count", Whole, 4u), ($"{type}.attention.head_count_kv", Whole, 2u), ($"{type}.block_count", Whole, 2u),
            ($"{type}.feed_forward_length", Whole, 24u), ($"{type}.context_length", Whole, 64u), ($"{type}.attention.layer_norm_rms_epsilon", Real, 1e-5f), ($"{type}.rope.freq_base", Real, rotaryBase), ($"{type}.attention.key_length", Whole, (uint) head),
            ("tokenizer.ggml.model", Text, "gpt2"), ("tokenizer.ggml.pre", Text, rules), ("tokenizer.ggml.tokens", List, Tokens), ("tokenizer.ggml.token_type", List, Tokens.Select(token => Special.Contains(token) ? 3 : 1).ToArray()),
            ("tokenizer.ggml.merges", List, Array.Empty<string>()), ("tokenizer.ggml.eos_token_id", Whole, 96u)
        ];
        (string From, string To)[] names = [("model.embed_tokens", "token_embd"), ("model.norm", "output_norm"), ("lm_head", "output"), ("model.layers.", "blk."), ("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm"),
            ("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"), ("self_attn.o_proj", "attn_output"), ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"), ("mlp.down_proj", "ffn_down"), ("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm")];
        List<(string Name, int[] Shape, float[] Values)> weights = [];
        foreach ((string name, Tensor value) in tensors) {
            float[] values = value.ToArray();
            int groups = type is not "llama" ? 0 : name.EndsWith("q_proj.weight") ? 4 : name.EndsWith("k_proj.weight") ? 2 : 0;
            if (groups > 0) {
                // Row 0 of a head stays, then comes the first row of its second half, and so on.
                float[] turned = new float[values.Length];
                for (int row = 0; row < groups * head; row++) {
                    int place = row % head, target = row / head * head + (place < head / 2 ? 2 * place : 2 * (place - head / 2) + 1);
                    values.AsSpan(row * 16, 16).CopyTo(turned.AsSpan(target * 16));
                }
                values = turned;
            }
            weights.Add((names.Aggregate(name, (text, pair) => text.Replace(pair.From, pair.To)), value.Shape, values));
        }
        if (factors is not null) {
            weights.Add(("rope_freqs.weight", [factors.Length], factors));
        }
        using BinaryWriter writer = new(File.Create(path));
        writer.Write("GGUF"u8);
        writer.Write(3u);
        writer.Write((ulong) weights.Count);
        writer.Write((ulong) settings.Length);
        foreach ((string name, uint kind, object value) in settings) {
            WriteText(name);
            writer.Write(kind);
            switch (value) {
                case uint number: writer.Write(number); break;
                case float number: writer.Write(number); break;
                case string text: WriteText(text); break;
                case string[] texts: writer.Write(Text); writer.Write((ulong) texts.Length); Array.ForEach(texts, WriteText); break;
                case int[] numbers: writer.Write(5u); writer.Write((ulong) numbers.Length); Array.ForEach(numbers, writer.Write); break;
            }
        }
        ulong offset = 0;
        foreach ((string name, int[] shape, float[] values) in weights) {
            WriteText(name);
            writer.Write((uint) shape.Length);
            foreach (int size in shape.Reverse()) {
                writer.Write((ulong) size);
            }
            writer.Write(0u);
            writer.Write(offset);
            offset += (ulong) (values.Length * 4 + 31) / 32 * 32;
        }
        foreach ((_, _, float[] values) in weights) {
            writer.Write(new byte[(32 - writer.BaseStream.Position % 32) % 32]);
            Array.ForEach(values, writer.Write);
        }
        return path;

        void WriteText(string text) {
            byte[] bytes = System.Text.Encoding.UTF8.GetBytes(text);
            writer.Write((ulong) bytes.Length);
            writer.Write(bytes);
        }
    }

    /// <summary>A GGUF file gives the same model as the published files, whose scores are checked above.</summary>
    [Theory]
    [InlineData("llama", true), InlineData("llama", false), InlineData("qwen2", true), InlineData("qwen3", false)]
    public void ReadsGguf(string type, bool tied) {
        Dictionary<string, Tensor> tensors = WriteModel(type, tied);
        LanguageModel expected = LanguageModel.Load(folder), model = LanguageModel.LoadGguf(WriteGguf(type, tensors));
        Tensor input = Check.Of([5, 90, 5, 33, 0, 71], 1, 6);
        Check.Close(expected.Network.Forward(input).ToArray(), model.Network.Forward(input), 1e-4);
        Assert.Equal(expected.Tokenizer.Encode("it's 12 <a>\n"), model.Tokenizer.Encode("it's 12 <a>\n"));
        Assert.Equal([96, 97], model.StopTokens);
        Assert.NotNull(model.Chat);
        LanguageModel packed = LanguageModel.LoadGguf(WriteGguf(type, tensors), NumberType.Int8);
        Assert.True(packed.Network.ByteCount() < model.Network.ByteCount() / 2);
        Check.Close(LanguageModel.Load(folder, NumberType.Int8).Network.Forward(input).ToArray(), packed.Network.Forward(input), 1e-4);
    }

    /// <summary>The finished factors of stretched positions in a GGUF file are recognized, and unknown ones refused. So are unknown rules for cutting text.</summary>
    [Fact]
    public void ReadsStretchedGguf() {
        const float Base = 5_000_000;
        object rope = new Dictionary<string, object> { ["rope_type"] = "llama3", ["rope_theta"] = Base, ["factor"] = 8.0, ["low_freq_factor"] = 1.0, ["high_freq_factor"] = 4.0, ["original_max_position_embeddings"] = 8192 };
        Dictionary<string, Tensor> tensors = WriteModel("llama", true, rope);
        Tensor input = Check.Of([5, 90, 5, 33, 0, 71], 1, 6);
        LanguageModel model = LanguageModel.LoadGguf(WriteGguf("llama", tensors, [1, 8], rotaryBase: Base));
        Check.Close(LanguageModel.Load(folder).Network.Forward(input).ToArray(), model.Network.Forward(input), 1e-4);
        Assert.Contains("rope_freqs", Assert.Throws<NotSupportedException>(() => LanguageModel.LoadGguf(WriteGguf("llama", tensors, [2, 8], rotaryBase: Base))).Message);
        Assert.Contains("tekken", Assert.Throws<NotSupportedException>(() => LanguageModel.LoadGguf(WriteGguf("llama", tensors, rules: "tekken"))).Message);
    }

    /// <summary>What cannot be calculated correctly is named instead of ignored.</summary>
    [Fact]
    public void RefusesUnknownSettings() {
        WriteModel("llama", true);
        string Message(string setting, object value) {
            Dictionary<string, object?> config = Config("llama", true);
            config[setting] = value;
            Write("config.json", config);
            return Assert.ThrowsAny<Exception>(() => LanguageModel.Load(folder)).Message;
        }
        Assert.Contains("mamba", Message("model_type", "mamba"));
        Assert.Contains("rope_scaling", Message("rope_scaling", new { factor = 8 }));
        Assert.Contains("yarn", Message("rope_scaling", new { rope_type = "yarn", factor = 8 }));
        Assert.Contains("layer_types", Message("layer_types", new[] { "full_attention", "sliding_attention" }));
        Assert.Contains("hidden_act", Message("hidden_act", "gelu"));
        Assert.Contains("mlp_bias", Message("mlp_bias", true));
        Assert.Contains("missing", Message("num_hidden_layers", 3));
        Assert.Contains("vocab_size", Message("vocab_size", "many"));
        Write("config.json", Config("llama", true));
        Write("model.safetensors.index.json", new { weight_map = new Dictionary<string, string> { ["x"] = "../part0.safetensors" } });
        Assert.Throws<InvalidDataException>(() => LanguageModel.Load(folder));
    }
}
