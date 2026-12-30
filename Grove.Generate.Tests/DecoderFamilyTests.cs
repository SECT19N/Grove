using System.Text.Json;
using Grove.IO;
using Grove.Models;
using Grove.Text;

namespace Grove.Generate.Tests;

/// <summary>Tests for the families of language models after Llama. Each is written as a tiny made-up model in its published format and compared with the published formulas.</summary>
public sealed class DecoderFamilyTests : IDisposable {
    const int Size = 16, Heads = 4, Hidden = 24, Layers = 4, Words = 40, Near = 3;
    const double Epsilon = 1e-3;
    private static readonly int[] Text = [5, 30, 5, 33, 0, 21, 8, 9, 39];
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;
    private readonly Dictionary<string, Tensor> tensors = [];

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private void Write(string name, object content) => File.WriteAllText(Path.Combine(folder, name), JsonSerializer.Serialize(content));

    private void Add(string name, params int[] shape) => tensors[name] = 0.3f * Tensor.Randn(shape);

    private void Norm(string name, int size = Size) => tensors[name + ".weight"] = Tensor.Rand(size) + 0.5f;

    private Tensor Of(string name) => tensors[name + ".weight"];

    private LanguageModel Load(Dictionary<string, object> config, string[]? special = null, string? template = null, object? around = null) {
        config["vocab_size"] = Words;
        Write("config.json", config);
        string[] names = special ?? ["<|endoftext|>"];
        Write("tokenizer.json", new {
            added_tokens = names.Select((content, i) => new { id = Words - names.Length + i, content, special = true }), pre_tokenizer = new { type = "ByteLevel", add_prefix_space = false }, post_processor = around,
            model = new { type = "BPE", vocab = "abcdefghijklmnopqrstuvwxyzĊ<|>".Select((letter, id) => (letter, id)).ToDictionary(entry => entry.letter.ToString(), entry => entry.id), merges = Array.Empty<string>() }
        });
        if (template is not null) {
            File.WriteAllText(Path.Combine(folder, "chat_template.jinja"), template);
        }
        Safetensors.Save(Path.Combine(folder, "model.safetensors"), tensors);
        return LanguageModel.Load(folder);
    }

    /// <summary>Compares the scores of the whole text, and of the same text in three steps with a cache.</summary>
    private static void Compare(LanguageModel model, double[][] expected) {
        float[] scores = [.. expected.SelectMany(row => row).Select(value => (float) value)];
        Tensor input = Check.Of([.. Text.Select(token => (float) token)], 1, Text.Length);
        Check.Close(scores, model.Network.Forward(input), 2e-3);
        KvCache[] caches = [.. Enumerable.Range(0, Layers).Select(_ => new KvCache())];
        List<float> parts = [];
        foreach ((int start, int end) in new[] { (0, 5), (5, 6), (6, Text.Length) }) {
            parts.AddRange(model.Network.Forward(input.Slice(1, start, end), caches).ToArray());
        }
        Check.Close(scores, Tensor.FromArray([.. parts], 1, Text.Length, Words), 2e-3);
    }

    /// <summary>Settings and weights that most families share.</summary>
    private Dictionary<string, object> WriteLlama(string type, int groups, int head, bool isTied) {
        Tensor.Seed(12);
        Add("model.embed_tokens.weight", Words, Size);
        Norm("model.norm");
        if (!isTied) {
            Add("lm_head.weight", Words, Size);
        }
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            Add(start + "self_attn.q_proj.weight", Heads * head, Size);
            Add(start + "self_attn.k_proj.weight", groups * head, Size);
            Add(start + "self_attn.v_proj.weight", groups * head, Size);
            Add(start + "self_attn.o_proj.weight", Size, Heads * head);
            Add(start + "mlp.gate_proj.weight", Hidden, Size);
            Add(start + "mlp.up_proj.weight", Hidden, Size);
            Add(start + "mlp.down_proj.weight", Size, Hidden);
            Norm(start + "input_layernorm");
            Norm(start + "post_attention_layernorm");
        }
        return new() {
            ["model_type"] = type, ["hidden_size"] = Size, ["num_attention_heads"] = Heads, ["num_key_value_heads"] = groups, ["num_hidden_layers"] = Layers, ["intermediate_size"] = Hidden, ["max_position_embeddings"] = 64,
            ["rms_norm_eps"] = Epsilon, ["rope_theta"] = 5000, ["tie_word_embeddings"] = isTied, ["head_dim"] = head
        };
    }

    private double[][] Attention(double[][] rows, int layer, int groups, bool isNear = false, double? rotaryBase = 5000, double? scale = null, Func<double[][], string, double[][]>? norm = null) {
        string start = $"model.layers.{layer}.self_attn.";
        double[][] queries = Formulas.Dense(rows, Of(start + "q_proj")), keys = Formulas.Dense(rows, Of(start + "k_proj"));
        return Formulas.Dense(Formulas.Attend(norm?.Invoke(queries, start + "q_norm") ?? queries, norm?.Invoke(keys, start + "k_norm") ?? keys, Formulas.Dense(rows, Of(start + "v_proj")), Heads, groups,
                                              (_, query, key) => key <= query && (!isNear || query - key < Near) ? 0 : null, rotaryBase, scale), Of(start + "o_proj"));
    }

    private double[][] FeedForward(double[][] rows, int layer, Func<double, double> activation) {
        string start = $"model.layers.{layer}.mlp.";
        return Formulas.Dense(Formulas.Multiply(Formulas.Map(Formulas.Dense(rows, Of(start + "gate_proj")), activation), Formulas.Dense(rows, Of(start + "up_proj"))), Of(start + "down_proj"));
    }

    private double[][] Rms(double[][] rows, string name) => Formulas.RmsNorm(rows, Of(name), Epsilon);

    /// <summary>Llama with a window, with fixed factors, or with layers that do not know the positions.</summary>
    [Theory]
    [InlineData("mistral"), InlineData("granite"), InlineData("smollm3"), InlineData("phi3")]
    public void VariantsOfLlamaMatchTheFormulas(string type) {
        const int Groups = 2, Head = 4;
        Dictionary<string, object> config = WriteLlama(type, Groups, Head, isTied: type is "smollm3");
        bool isNear = type is "mistral" or "phi3";
        double token = 1, output = 1, score = 1;
        double? scale = null;
        if (isNear) {
            config["sliding_window"] = Near;
        } else if (type is "granite") {
            (token, output, score, scale) = (12, 0.25, 1 / 8.0, 0.125);
            config["embedding_multiplier"] = token;
            config["residual_multiplier"] = output;
            config["logits_scaling"] = 8.0;
            config["attention_multiplier"] = scale;
        } else {
            config["no_rope_layers"] = new[] { 1, 1, 0, 1 };
            config.Remove("tie_word_embeddings");
        }
        double[][] x = Formulas.Map(Formulas.Rows(Of("model.embed_tokens"), Text), value => value * token);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            x = Formulas.Add(x, Attention(Rms(x, start + "input_layernorm"), layer, Groups, isNear, type is "smollm3" && layer is 2 ? null : 5000, scale), output);
            x = Formulas.Add(x, FeedForward(Rms(x, start + "post_attention_layernorm"), layer, Formulas.Silu), output);
        }
        double[][] expected = Formulas.Map(Formulas.Dense(Rms(x, "model.norm"), Of(type is "smollm3" ? "model.embed_tokens" : "lm_head")), value => value * score);
        if (type is "phi3") {
            for (int layer = 0; layer < Layers; layer++) {
                Join($"model.layers.{layer}.self_attn.", "qkv_proj", "q_proj", "k_proj", "v_proj");
                Join($"model.layers.{layer}.mlp.", "gate_up_proj", "gate_proj", "up_proj");
            }
        }
        Compare(Load(config), expected);

        void Join(string start, string joined, params string[] parts) {
            tensors[$"{start}{joined}.weight"] = Tensor.Cat(0, [.. parts.Select(part => Of(start + part))]);
            Array.ForEach(parts, part => tensors.Remove($"{start}{part}.weight"));
        }
    }

    /// <summary>OLMo 2 has its norms after each block, and one norm for the queries of all heads together.</summary>
    [Fact]
    public void Olmo2MatchesTheFormulas() {
        const int Groups = 2, Head = 4;
        Dictionary<string, object> config = WriteLlama("olmo2", Groups, Head, isTied: false);
        double[][] x = Formulas.Rows(Of("model.embed_tokens"), Text);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            tensors.Remove(start + "input_layernorm.weight");
            Norm(start + "post_feedforward_layernorm");
            Norm(start + "self_attn.q_norm", Heads * Head);
            Norm(start + "self_attn.k_norm", Groups * Head);
            x = Formulas.Add(x, Rms(Attention(x, layer, Groups, norm: Rms), start + "post_attention_layernorm"));
            x = Formulas.Add(x, Rms(FeedForward(x, layer, Formulas.Silu), start + "post_feedforward_layernorm"));
        }
        Compare(Load(config), Formulas.Dense(Rms(x, "model.norm"), Of("lm_head")));
    }

    /// <summary>Gemma 3 has four norms per layer whose scales are stored as the distance from 1, and layers with a window have another rotary base. Both ways to write the settings give the same.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void Gemma3MatchesTheFormulas(bool isNewer) {
        const int Groups = 1, Head = 6;
        Dictionary<string, object> config = WriteLlama("gemma3_text", Groups, Head, isTied: true);
        config.Remove("tie_word_embeddings");
        config["query_pre_attn_scalar"] = 10;
        config["sliding_window"] = Near;
        config["hidden_activation"] = "gelu_pytorch_tanh";
        if (isNewer) {
            config.Remove("rope_theta");
            config["layer_types"] = new[] { "sliding_attention", "sliding_attention", "full_attention", "sliding_attention" };
            config["rope_parameters"] = new { full_attention = new { rope_type = "linear", factor = 1.0, rope_theta = 5000 }, sliding_attention = new { rope_type = "default", rope_theta = 70 } };
        } else {
            config["_sliding_window_pattern"] = 3;
            config["rope_local_base_freq"] = 70;
        }
        double[][] x = Formulas.Map(Formulas.Rows(Of("model.embed_tokens"), Text), value => value * Math.Sqrt(Size));
        tensors["model.norm.weight"] = Tensor.Randn(Size) * 0.2f;
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            foreach ((string name, int size) in new[] { ("input_layernorm", Size), ("post_attention_layernorm", Size), ("pre_feedforward_layernorm", Size), ("post_feedforward_layernorm", Size), ("self_attn.q_norm", Head), ("self_attn.k_norm", Head) }) {
                tensors[$"{start}{name}.weight"] = Tensor.Randn(size) * 0.2f;
            }
            bool isNear = layer is not 2;
            x = Formulas.Add(x, Scaled(Attention(Scaled(x, start + "input_layernorm"), layer, Groups, isNear, isNear ? 70 : 5000, 1 / Math.Sqrt(10), PerHead), start + "post_attention_layernorm"));
            x = Formulas.Add(x, Scaled(FeedForward(Scaled(x, start + "pre_feedforward_layernorm"), layer, Formulas.GeluTanh), start + "post_feedforward_layernorm"));
        }
        Compare(Load(config), Formulas.Dense(Scaled(x, "model.norm"), Of("model.embed_tokens")));

        double[][] Scaled(double[][] rows, string name) => Formulas.RmsNorm(rows, Of(name), Epsilon, added: 1);
        double[][] PerHead(double[][] rows, string name) => [.. rows.Select(row => row.Chunk(Head).SelectMany(part => Scaled([part], name)[0]).ToArray())];
    }

    /// <summary>GPT-2 keeps its matrices the other way round, joins three of them in one, and learns its positions.</summary>
    [Theory]
    [InlineData(""), InlineData("transformer.")]
    public void Gpt2MatchesTheFormulas(string prefix) {
        Tensor.Seed(13);
        Add(prefix + "wte.weight", Words, Size);
        Add(prefix + "wpe.weight", 20, Size);
        LayerNorm("ln_f");
        for (int layer = 0; layer < Layers; layer++) {
            foreach ((string name, int inputs, int outputs) in new[] { ("attn.c_attn", Size, 3 * Size), ("attn.c_proj", Size, Size), ("mlp.c_fc", Size, 4 * Size), ("mlp.c_proj", 4 * Size, Size) }) {
                Add($"{prefix}h.{layer}.{name}.weight", inputs, outputs);
                Add($"{prefix}h.{layer}.{name}.bias", outputs);
            }
            Add($"{prefix}h.{layer}.attn.bias", 1, 1, 20, 20);
            LayerNorm($"h.{layer}.ln_1");
            LayerNorm($"h.{layer}.ln_2");
        }
        double[][] x = Formulas.Add(Formulas.Rows(Of(prefix + "wte"), Text), Formulas.Rows(Of(prefix + "wpe"), Enumerable.Range(0, Text.Length)));
        for (int layer = 0; layer < Layers; layer++) {
            double[][] joined = Dense(Normed(x, $"h.{layer}.ln_1"), $"h.{layer}.attn.c_attn");
            x = Formulas.Add(x, Dense(Formulas.Attend(Part(0), Part(1), Part(2), Heads, Heads, (_, query, key) => key <= query ? 0 : null), $"h.{layer}.attn.c_proj"));
            x = Formulas.Add(x, Dense(Formulas.Map(Dense(Normed(x, $"h.{layer}.ln_2"), $"h.{layer}.mlp.c_fc"), Formulas.GeluTanh), $"h.{layer}.mlp.c_proj"));
            double[][] Part(int index) => [.. joined.Select(row => row[(index * Size)..((index + 1) * Size)])];
        }
        LanguageModel model = Load(new() { ["model_type"] = "gpt2", ["n_embd"] = Size, ["n_head"] = Heads, ["n_layer"] = Layers, ["n_positions"] = 20, ["layer_norm_epsilon"] = Epsilon, ["activation_function"] = "gelu_new" });
        Compare(model, Formulas.Dense(Normed(x, "ln_f"), Of(prefix + "wte")));
        Assert.Null(model.Chat);

        void LayerNorm(string name) {
            Norm(prefix + name);
            Add($"{prefix}{name}.bias", Size);
        }
        double[][] Normed(double[][] rows, string name) => Formulas.LayerNorm(rows, Of(prefix + name), tensors[$"{prefix}{name}.bias"], Epsilon);
        double[][] Dense(double[][] rows, string name) => Formulas.Dense(rows, Of(prefix + name).T, tensors[$"{prefix}{name}.bias"]);
    }

    /// <summary>Each family gets the marks of its published template, also if the tokenizer has the tokens of another one.</summary>
    [Theory]
    [InlineData("<bos>,<start_of_turn>,<end_of_turn>", null, "<bos>[<start_of_turn>]user\nbe nice\n\nhi[<end_of_turn>]\n[<start_of_turn>]model\nyo[<end_of_turn>]\n[<start_of_turn>]user\nok[<end_of_turn>]\n[<start_of_turn>]model\n")]
    [InlineData("<|system|>,<|user|>,<|assistant|>,<|end|>", null, "[<|system|>]be nice[<|end|>][<|user|>]hi[<|end|>][<|assistant|>]yo[<|end|>][<|user|>]ok[<|end|>][<|assistant|>]")]
    [InlineData("<|start_of_role|>,<|end_of_role|>,<|end_of_text|>", null, "[<|start_of_role|>]system[<|end_of_role|>]be nice[<|end_of_text|>]\n[<|start_of_role|>]user[<|end_of_role|>]hi[<|end_of_text|>]\n[<|start_of_role|>]assistant[<|end_of_role|>]yo[<|end_of_text|>]\n[<|start_of_role|>]user[<|end_of_role|>]ok[<|end_of_text|>]\n[<|start_of_role|>]assistant[<|end_of_role|>]")]
    [InlineData("<|endoftext|>,<|im_start|>,<|im_end|>", "{{ '<|user|>\n' }}", "[<|endoftext|>]<|system|>\nbe nice\n<|user|>\nhi\n<|assistant|>\nyo[<|endoftext|>]\n<|user|>\nok\n<|assistant|>\n")]
    [InlineData("<|endoftext|>,<|im_start|>,<|im_end|>", null, "[<|im_start|>]system\nbe nice[<|im_end|>]\n[<|im_start|>]user\nhi[<|im_end|>]\n[<|im_start|>]assistant\nyo[<|im_end|>]\n[<|im_start|>]user\nok[<|im_end|>]\n[<|im_start|>]assistant\n")]
    public void KnowsChatFormats(string special, string? template, string expected) {
        string[] names = special.Split(',');
        LanguageModel model = Load(WriteLlama("llama", 2, 4, isTied: true), names, template);
        int[] ids = model.Chat!.Encode([new(ChatTemplate.System, "be nice"), new(ChatTemplate.User, "hi"), new(ChatTemplate.Assistant, "yo"), new(ChatTemplate.User, "ok")]);
        string found = string.Concat(ids.Select(id => id >= Words - names.Length ? $"[{names[id - Words + names.Length]}]" : model.Tokenizer.Decode([id])));
        Assert.Equal(expected.Replace("<bos>[", "[<bos>][").Replace("be nice", "benice"), found);                  // this tokenizer has no space
        Assert.Contains(model.Chat.EndId, model.StopTokens);
    }

    /// <summary>A text to continue starts with the token that the tokenizer file asks for.</summary>
    [Fact]
    public void ContinuesAfterStartToken() {
        LanguageModel model = Load(WriteLlama("llama", 2, 4, isTied: true), around: new { type = "TemplateProcessing", single = new object[] { new { SpecialToken = new { id = "x", type_id = 0 } }, new { Sequence = new { id = "A", type_id = 0 } } },
            special_tokens = new Dictionary<string, object> { ["x"] = new { ids = new[] { Words - 1 } } } });
        GenerationOptions options = new() { MaxTokens = 12 };
        Assert.Equal(model.Tokenizer.Decode(Generator.Generate(model.Network, [Words - 1, .. model.Tokenizer.Encode("cat")], new Random(3), options)), string.Concat(model.Continue("cat", new Random(3), options)));
        Assert.Contains("limited scores", Assert.Throws<NotSupportedException>(() => Load(new(WriteLlama("gemma3_text", 2, 4, true)) { ["final_logit_softcapping"] = 30.0, ["sliding_window"] = 3 })).Message);
    }
}
