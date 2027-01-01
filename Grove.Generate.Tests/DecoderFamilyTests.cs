using System.Text.Json;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate.Tests;

/// <summary>Tests for the families of language models after Llama. Each is written as a tiny made-up model in its published format and compared with the published formulas.</summary>
public sealed class DecoderFamilyTests : IDisposable {
    const int Size = 16, Heads = 4, Hidden = 24, Layers = 4, Words = 40, Near = 3;
    const double Epsilon = 1e-3;
    private static readonly int[] Text = [5, 30, 5, 33, 0, 21, 8, 9, 39];
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;
    private readonly Dictionary<string, Tensor> tensors = [];
    private readonly Dictionary<string, Tensor> ggufOnly = [];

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

    /// <summary>Loads the same model from a GGUF file, as llama.cpp would write it.</summary>
    private LanguageModel LoadGguf(string kind, Dictionary<string, object> config, params (string Name, object Value)[] more) {
        bool isOld = kind is "gpt2";
        int groups = isOld ? Heads : (int) config["num_key_value_heads"];
        string[] tokens = [.. "abcdefghijklmnopqrstuvwxyzĊ<|>".Select(letter => letter.ToString())];
        tokens = [.. tokens, .. Enumerable.Range(tokens.Length, Words - tokens.Length - 1).Select(id => $"[PAD{id}]"), "<|endoftext|>"];
        Dictionary<string, object> settings = new() {
            [$"{kind}.embedding_length"] = Size, [$"{kind}.attention.head_count"] = Heads, [$"{kind}.block_count"] = Layers, [$"{kind}.feed_forward_length"] = isOld ? 4 * Size : Hidden, [$"{kind}.context_length"] = isOld ? 20 : 64,
            [$"{kind}.attention.layer_norm_{(isOld ? "" : "rms_")}epsilon"] = (float) Epsilon, ["tokenizer.ggml.model"] = "gpt2", ["tokenizer.ggml.pre"] = "gpt-2", ["tokenizer.ggml.tokens"] = tokens,
            ["tokenizer.ggml.token_type"] = Enumerable.Range(0, Words).Select(id => id is Words - 1 ? 3 : id < 30 ? 1 : 5).ToArray(), ["tokenizer.ggml.merges"] = Array.Empty<string>()
        };
        if (!isOld) {
            settings[$"{kind}.attention.head_count_kv"] = groups;
            settings[$"{kind}.rope.freq_base"] = 5000f;
        }
        foreach ((string name, object value) in more) {
            settings[$"{kind}.{name}"] = value;
        }
        string path = Path.Combine(folder, "model.gguf");
        GgufFiles.Write(path, kind, settings, tensors, Heads, groups, ggufOnly);
        return LanguageModel.LoadGguf(path);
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

    private double[][] Attention(double[][] rows, int layer, int groups, bool isNear = false, double? rotaryBase = 5000, double? scale = null, Func<double[][], string, double[][]>? norm = null,
                                 double? limit = null, int? turned = null, double[]? divisors = null, double growth = 1, Func<int, double>? ofQuery = null) {
        string start = $"model.layers.{layer}.self_attn.";
        double[][] queries = Formulas.Dense(rows, Of(start + "q_proj")), keys = Formulas.Dense(rows, Of(start + "k_proj"));
        return Formulas.Dense(Formulas.Attend(norm?.Invoke(queries, start + "q_norm") ?? queries, norm?.Invoke(keys, start + "k_norm") ?? keys, Formulas.Dense(rows, Of(start + "v_proj")), Heads, groups,
                                              (_, query, key) => key <= query && (!isNear || query - key < Near) ? 0 : null, rotaryBase, scale, 1, limit, turned, divisors, growth, ofQuery), Of(start + "o_proj"));
    }

    private double[][] FeedForward(double[][] rows, int layer, Func<double, double> activation, string inside = "") {
        string start = $"model.layers.{layer}.mlp.{inside}";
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
            config["no_rope_layers"] = new[] { 1, 1, 1, 0 };                        // the usual choice, which GGUF files do not name
            config.Remove("tie_word_embeddings");
        }
        double[][] x = Formulas.Map(Formulas.Rows(Of("model.embed_tokens"), Text), value => value * token);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            x = Formulas.Add(x, Attention(Rms(x, start + "input_layernorm"), layer, Groups, isNear, type is "smollm3" && layer is 3 ? null : 5000, scale), output);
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
        if (type is not "mistral") {
            Compare(LoadGguf(type, config, type switch {
                "granite" => [("embedding_scale", (float) token), ("residual_scale", (float) output), ("logit_scale", 8f), ("attention.scale", (float) scale!)], "phi3" => [("attention.sliding_window", Near), ("rope.dimension_count", Head)], _ => []
            }), expected);
        }

        void Join(string start, string joined, params string[] parts) {
            tensors[$"{start}{joined}.weight"] = Tensor.Cat(0, [.. parts.Select(part => Of(start + part))]);
            Array.ForEach(parts, part => tensors.Remove($"{start}{part}.weight"));
        }
    }

    /// <summary>Models that make vectors were made from language models. Qwen 3 takes that of the last token. EmbeddingGemma sees both directions, takes the average, and has two dense layers behind it.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void LanguageModelsMakeVectors(bool isGemma) {
        const int Head = 6, Window = 5, Wide = 20;
        int groups = isGemma ? 1 : 2;
        Dictionary<string, object> config = WriteLlama(isGemma ? "gemma3_text" : "qwen3", groups, Head, isTied: true);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            Norm(start + "self_attn.q_norm", Head);
            Norm(start + "self_attn.k_norm", Head);
            if (isGemma) {
                Norm(start + "pre_feedforward_layernorm");
                Norm(start + "post_feedforward_layernorm");
            }
        }
        double added = isGemma ? 1 : 0;
        int[] tokens = [0, 1, .. "fmbcfxyzqq".Select(letter => letter - 'a'), Words - 1];            // the instruction "ab", the text and the end
        double[][] x = Formulas.Map(Formulas.Rows(Of("model.embed_tokens"), tokens), value => isGemma ? value * Math.Sqrt(Size) : value);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.", own = start + "self_attn.";
            bool isNear = isGemma && layer is not 2;
            double[][] normed = Normed(x, start + "input_layernorm");
            double[][] attended = Formulas.Dense(Formulas.Attend(NormedHeads(Formulas.Dense(normed, Of(own + "q_proj")), own + "q_norm"), NormedHeads(Formulas.Dense(normed, Of(own + "k_proj")), own + "k_norm"), Formulas.Dense(normed, Of(own + "v_proj")), Heads, groups,
                (_, query, key) => isGemma ? !isNear || Math.Abs(query - key) <= Window / 2 ? 0 : null : key <= query ? 0 : null, isNear ? 70 : 5000, isGemma ? 1 / Math.Sqrt(10) : null), Of(own + "o_proj"));
            x = Formulas.Add(x, isGemma ? Normed(attended, start + "post_attention_layernorm") : attended);
            double[][] fed = FeedForward(Normed(x, start + (isGemma ? "pre_feedforward_layernorm" : "post_attention_layernorm")), layer, isGemma ? Formulas.GeluTanh : Formulas.Silu);
            x = Formulas.Add(x, isGemma ? Normed(fed, start + "post_feedforward_layernorm") : fed);
        }
        x = Normed(x, "model.norm");
        double[][] vector = isGemma ? [[.. Enumerable.Range(0, Size).Select(i => x.Average(row => row[i]))]] : [x[^1]];

        // Such files leave out the first word of the names.
        foreach (string name in tensors.Keys.ToArray()) {
            tensors[name["model.".Length..]] = tensors[name];
            tensors.Remove(name);
        }
        List<object> steps = [new { path = "", type = "sentence_transformers.models.Transformer" }, new { path = "1_Pooling", type = "sentence_transformers.models.Pooling" }];
        Directory.CreateDirectory(Path.Combine(folder, "1_Pooling"));
        Write("1_Pooling/config.json", new Dictionary<string, object> { [isGemma ? "pooling_mode_mean_tokens" : "pooling_mode_lasttoken"] = true, ["pooling_mode_cls_token"] = false, ["include_prompt"] = true });
        if (isGemma) {
            config["query_pre_attn_scalar"] = 10;
            config["sliding_window"] = Window;
            config["_sliding_window_pattern"] = 3;
            config["rope_local_base_freq"] = 70;
            config["hidden_activation"] = "gelu_pytorch_tanh";
            config["use_bidirectional_attention"] = true;
            foreach ((string path, int outputs, int inputs, bool isLast) in new[] { ("2_Dense", Wide, Size, false), ("3_Dense", Size, Wide, true) }) {
                Directory.CreateDirectory(Path.Combine(folder, path));
                Write(path + "/config.json", new { in_features = inputs, out_features = outputs, bias = isLast, activation_function = isLast ? "torch.nn.modules.activation.Tanh" : "torch.nn.modules.linear.Identity" });
                Dictionary<string, Tensor> own = new() { ["linear.weight"] = Tensor.Randn(outputs, inputs) * 0.3f };
                if (isLast) {
                    own["linear.bias"] = Tensor.Randn(outputs);
                }
                Safetensors.Save(Path.Combine(folder, path, "model.safetensors"), own);
                steps.Add(new { path, type = "sentence_transformers.models.Dense" });
                vector = Formulas.Map(Formulas.Dense(vector, own["linear.weight"], own.GetValueOrDefault("linear.bias")), isLast ? Math.Tanh : value => value);
            }
        }
        steps.Add(new { path = "9_Normalize", type = "sentence_transformers.models.Normalize" });
        config["eos_token_id"] = Words - 1;                             // Qwen fills up with the token that also ends a text
        Write("config_sentence_transformers.json", new { prompts = new { query = "ab", document = "" }, default_prompt_name = (string?) null });
        object around = new { type = "TemplateProcessing", single = new object[] { new { Sequence = new { id = "A", type_id = 0 } }, new { SpecialToken = new { id = "<|endoftext|>", type_id = 0 } } },
                              special_tokens = new Dictionary<string, object> { ["<|endoftext|>"] = new { id = "<|endoftext|>", ids = new[] { Words - 1 } } } };
        if (isGemma) {
            Assert.Contains("use_bidirectional_attention", Assert.Throws<NotSupportedException>(() => Load(config, around: around)).Message);
        } else {
            Assert.ThrowsAny<Exception>(() => Load(config, around: around));            // the names of a model that writes are others
        }
        Assert.Contains("modules.json", Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);
        Write("modules.json", steps);

        TextEncoder encoder = TextEncoder.Load(folder);
        SavedCopy.Check(folder, isChanged: isGemma);
        Assert.Equal((isGemma ? TextPooling.Mean : TextPooling.Last, true), (encoder.Pooling, encoder.Normalizes));
        Assert.Equal(["query", "document"], encoder.Prompts.Keys);
        Assert.Equal(tokens, encoder.Encode("abfmbcfxyzqq"));
        foreach (int kept in new[] { Size, 5 }) {
            double length = Math.Sqrt(vector[0].Take(kept).Sum(value => value * value));
            Tensor found = encoder.Embed(["fmbcfxyzqq", "a much longer text"], prompt: "query", size: kept);
            Assert.Equal([2, kept], found.Shape);
            Check.Close([.. vector[0].Take(kept).Select(value => (float) (value / length))], found.Slice(0, 0, 1), 1e-3);
        }
        Assert.NotEqual(encoder.Embed(["cat"]).ToArray(), encoder.Embed(["cat"], prompt: "query").ToArray());
        Assert.Contains("query, document", Assert.Throws<ArgumentException>(() => encoder.Embed(["cat"], prompt: "question")).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => encoder.Embed(["cat"], size: Size + 1));

        double[][] Normed(double[][] rows, string name) => Formulas.RmsNorm(rows, Of(name), Epsilon, added);
        double[][] NormedHeads(double[][] rows, string name) => [.. rows.Select(row => row.Chunk(Head).SelectMany(part => Formulas.RmsNorm([part], Of(name), Epsilon, added)[0]).ToArray())];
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
        double[][] expected = Formulas.Dense(Rms(x, "model.norm"), Of("lm_head"));
        Compare(Load(config), expected);
        Compare(LoadGguf("olmo2", config), expected);
    }

    /// <summary>OLMo 3 is OLMo 2 with a window in three of four layers. Only the others stretch their positions, and their queries and keys grow.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void Olmo3MatchesTheFormulas(bool isUsual) {
        const int Groups = 2, Head = 8;
        bool[] isNear = isUsual ? [true, true, true, false] : [true, false, false, true];
        Dictionary<string, object> config = WriteLlama("olmo3", Groups, Head, isTied: false);
        config["sliding_window"] = Near;
        config["rope_scaling"] = new { rope_type = "yarn", factor = 8.0, original_max_position_embeddings = 30, beta_fast = 4.0, beta_slow = 0.01, attention_factor = 1.25 };
        if (!isUsual) {
            config["layer_types"] = isNear.Select(near => near ? "sliding_attention" : "full_attention");
        }
        double[] divisors = Formulas.YarnDivisors(Head, 5000, 8, 30, 4, 0.01);
        Assert.Contains(divisors, divisor => divisor is > 1.01 and < 7.99);                                 // the test would mean little with only the two ends
        double[][] x = Formulas.Rows(Of("model.embed_tokens"), Text);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            tensors.Remove(start + "input_layernorm.weight");
            Norm(start + "post_feedforward_layernorm");
            Norm(start + "self_attn.q_norm", Heads * Head);
            Norm(start + "self_attn.k_norm", Groups * Head);
            x = Formulas.Add(x, Rms(Attention(x, layer, Groups, isNear[layer], norm: Rms, divisors: isNear[layer] ? null : divisors, growth: isNear[layer] ? 1 : 1.25), start + "post_attention_layernorm"));
            x = Formulas.Add(x, Rms(FeedForward(x, layer, Formulas.Silu), start + "post_feedforward_layernorm"));
        }
        double[][] expected = Formulas.Dense(Rms(x, "model.norm"), Of("lm_head"));
        Compare(Load(config), expected);
        (string, object)[] settings = [("attention.sliding_window", Near), ("attention.key_length", Head), ("rope.scaling.type", "yarn"), ("rope.scaling.factor", 8f), ("rope.scaling.original_context_length", 30), ("rope.scaling.yarn_beta_fast", 4f), ("rope.scaling.yarn_beta_slow", 0.01f)];
        settings = isUsual ? settings : [.. settings, ("attention.sliding_window_pattern", isNear)];
        // Older files hold the size under another name.
        Compare(LoadGguf("olmo2", config, [.. settings, ("rope.scaling.yarn_attn_factor", 1.25f)]), expected);
        Compare(LoadGguf("olmo2", config, [.. settings, ("rope.scaling.attn_factor", 1.25f), ("rope.freq_base_swa", 5000f)]), expected);
        Assert.Contains("yarn_ext_factor", Assert.Throws<NotSupportedException>(() => LoadGguf("olmo2", config, [.. settings, ("rope.scaling.yarn_ext_factor", 0.5f)])).Message);
    }

    /// <summary>Ministral 3 stretches with yarn without larger keys, and its queries grow in each block of the original length. The published files also hold a network for pictures.</summary>
    [Theory]
    [InlineData(""), InlineData("language_model."), InlineData("model.language_model.")]
    public void Ministral3MatchesTheFormulas(string inside) {
        const int Groups = 2, Head = 8, Original = 3;
        Dictionary<string, object> config = WriteLlama("ministral3", Groups, Head, isTied: true);
        config.Remove("rope_theta");
        config["rope_parameters"] = new { type = "yarn", rope_type = "yarn", rope_theta = 5000.0, factor = 16.0, original_max_position_embeddings = Original, beta_fast = 0.4, beta_slow = 0.02, mscale = 1.0, mscale_all_dim = 1.0, llama_4_scaling_beta = 0.5 };
        config["sliding_window"] = null!;
        double[] divisors = Formulas.YarnDivisors(Head, 5000, 16, Original, 0.4, 0.02);
        Assert.Contains(divisors, divisor => divisor is > 1.01 and < 15.9);
        double[][] x = Formulas.Rows(Of("model.embed_tokens"), Text);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            x = Formulas.Add(x, Attention(Rms(x, start + "input_layernorm"), layer, Groups, divisors: divisors, ofQuery: place => 1 + 0.5 * Math.Log(1 + Math.Floor(place / (double) Original))));
            x = Formulas.Add(x, FeedForward(Rms(x, start + "post_attention_layernorm"), layer, Formulas.Silu));
        }
        double[][] expected = Formulas.Dense(Rms(x, "model.norm"), Of("model.embed_tokens"));
        if (inside is "") {
            Compare(Load(config), expected);
            Compare(LoadGguf("mistral3", config, ("attention.key_length", Head), ("attention.temperature_scale", 0.5f), ("rope.scaling.type", "yarn"), ("rope.scaling.factor", 16f), ("rope.scaling.original_context_length", Original),
                ("rope.scaling.yarn_beta_fast", 0.4f), ("rope.scaling.yarn_beta_slow", 0.02f), ("rope.scaling.yarn_log_multiplier", 1f)), expected);
            // Mistral Small 3 has the same name in GGUF, without the growth and without yarn.
            LanguageModel older = LoadGguf("mistral3", config, ("attention.key_length", Head));
            config["model_type"] = "mistral";
            config["rope_theta"] = 5000;
            config.Remove("rope_parameters", out object? rotary);
            Tensor input = Tensor.FromArray([.. Text.Select(token => (float) token)], 1, Text.Length);
            Check.Close(Load(config).Network.Forward(input).ToArray(), older.Network.Forward(input), 1e-5);
            config["rope_parameters"] = rotary!;
            config["model_type"] = "llama";
            Assert.Contains("llama_4_scaling_beta", Assert.Throws<NotSupportedException>(() => Load(config)).Message);
            return;
        }
        foreach ((string name, Tensor value) in tensors.ToArray()) {
            tensors.Remove(name);
            tensors[inside is "language_model." ? inside + name : name.Replace("model.", inside)] = value;
        }
        tensors[(inside is "language_model." ? "" : "model.") + "vision_tower.patch_conv.weight"] = Tensor.Ones(2);
        tensors[(inside is "language_model." ? "" : "model.") + "multi_modal_projector.norm.weight"] = Tensor.Ones(2);
        config["vocab_size"] = Words;
        Dictionary<string, object> whole = new() { ["model_type"] = "mistral3", ["text_config"] = config, ["vision_config"] = new { model_type = "pixtral" } };
        Compare(Load(whole), expected);
        whole["quantization_config"] = new { quant_method = "fp8" };
        Assert.Contains("quantization_config", Assert.Throws<NotSupportedException>(() => Load(whole)).Message);
        whole.Remove("quantization_config");
        config["model_type"] = "mistral";
        Assert.Contains("text_config", Assert.Throws<NotSupportedException>(() => Load(whole)).Message);
    }

    /// <summary>A model whose files say nothing about long texts can be stretched while loading. The result is the same as with the recipe in its settings.</summary>
    [Fact]
    public void AnyRotaryModelCanBeStretched() {
        Dictionary<string, object> config = WriteLlama("llama", 2, 8, isTied: true);
        LanguageModel usual = Load(config), stretched = LanguageModel.Load(folder, scaling: new YarnScaling(4) { OriginalLength = 32 });
        Assert.Equal((64, 128), (usual.Network.MaxLength, stretched.Network.MaxLength));
        Assert.Equal(50, LanguageModel.Load(folder, maxLength: 50).Network.MaxLength);
        LoadGguf("llama", config, ("attention.key_length", 8));
        LanguageModel fromGguf = LanguageModel.LoadGguf(Path.Combine(folder, "model.gguf"), scaling: new YarnScaling(4) { OriginalLength = 32 }, maxLength: 100);
        Assert.Equal(100, fromGguf.Network.MaxLength);
        config["rope_scaling"] = new { type = "yarn", factor = 4.0, original_max_position_embeddings = 32 };
        float[] expected = Scores(Load(config));
        Assert.Equal(expected, Scores(stretched));
        Check.Close(expected, Tensor.FromArray(Scores(fromGguf), 1, Text.Length, Words), 1e-5);
        Assert.NotEqual(expected, Scores(usual));
        config["rope_scaling"] = new { type = "dynamic", factor = 3.0 };
        Assert.Equal(192, Load(config).Network.MaxLength);
        Assert.Throws<ArgumentOutOfRangeException>(() => LanguageModel.Load(folder, maxLength: 0));

        static float[] Scores(LanguageModel model) => model.Network.Forward(Tensor.FromArray([.. Text.Select(token => (float) token)], 1, Text.Length)).ToArray();
    }

    /// <summary>Gemma 3 has four norms per layer whose scales are stored as the distance from 1, and layers with a window have another rotary base. Both ways to write the settings give the same.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void Gemma3MatchesTheFormulas(bool isNewer) {
        const int Groups = 1, Head = 6;
        double? scoreLimit = isNewer ? 0.5 : null, finalLimit = isNewer ? 1.5 : null;              // published files have none, but the settings exist
        Dictionary<string, object> config = WriteLlama("gemma3_text", Groups, Head, isTied: true);
        config.Remove("tie_word_embeddings");
        config["query_pre_attn_scalar"] = 10;
        config["sliding_window"] = Near;
        config["hidden_activation"] = "gelu_pytorch_tanh";
        if (isNewer) {
            config.Remove("rope_theta");
            config["attn_logit_softcapping"] = scoreLimit!;
            config["final_logit_softcapping"] = finalLimit!;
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
            x = Formulas.Add(x, Scaled(Attention(Scaled(x, start + "input_layernorm"), layer, Groups, isNear, isNear ? 70 : 5000, 1 / Math.Sqrt(10), PerHead, scoreLimit), start + "post_attention_layernorm"));
            x = Formulas.Add(x, Scaled(FeedForward(Scaled(x, start + "pre_feedforward_layernorm"), layer, Formulas.GeluTanh), start + "post_feedforward_layernorm"));
        }
        double[][] expected = Formulas.Map(Formulas.Dense(Scaled(x, "model.norm"), Of("model.embed_tokens")), score => Formulas.Limit(score, finalLimit));
        Compare(Load(config), expected);
        if (isNewer) {
            return;                     // llama.cpp does not write the limit of the attention for this family
        }
        // The score factor of all but the largest model follows from the size of a head, which here is another one.
        for (int layer = 0; layer < Layers; layer++) {
            string name = $"model.layers.{layer}.self_attn.q_norm.weight";
            tensors[name] = (tensors[name] + 1f) * MathF.Sqrt(Head / 10f) - 1f;
        }
        Compare(LoadGguf("gemma3", config, ("attention.key_length", Head), ("attention.sliding_window", Near), ("rope.freq_base_swa", 70f), ("attention.sliding_window_pattern", 3)), expected);
        Compare(LoadGguf("gemma3", config, ("attention.key_length", Head), ("attention.sliding_window", Near), ("rope.freq_base_swa", 70f), ("attention.sliding_window_pattern", new[] { true, true, false, true })), expected);

        double[][] Scaled(double[][] rows, string name) => Formulas.RmsNorm(rows, Of(name), Epsilon, added: 1);
        double[][] PerHead(double[][] rows, string name) => [.. rows.Select(row => row.Chunk(Head).SelectMany(part => Scaled([part], name)[0]).ToArray())];
    }

    /// <summary>Gemma 2 limits its scores in the attention and at the end. Every other layer sees only near tokens, and the first one does.</summary>
    [Fact]
    public void Gemma2MatchesTheFormulas() {
        const int Groups = 2, Head = 6;
        const double ScoreLimit = 0.5, FinalLimit = 1.5;
        Dictionary<string, object> config = WriteLlama("gemma2", Groups, Head, isTied: true);
        config.Remove("tie_word_embeddings");
        config["query_pre_attn_scalar"] = 10;
        config["sliding_window"] = Near;
        config["hidden_act"] = config["hidden_activation"] = "gelu_pytorch_tanh";
        config["attn_logit_softcapping"] = ScoreLimit;
        config["final_logit_softcapping"] = FinalLimit;
        foreach (string name in tensors.Keys.Where(name => name.EndsWith("norm.weight")).ToArray()) {
            tensors[name] = Tensor.Randn(Size) * 0.2f;
        }
        for (int layer = 0; layer < Layers; layer++) {
            tensors[$"model.layers.{layer}.pre_feedforward_layernorm.weight"] = Tensor.Randn(Size) * 0.2f;
            tensors[$"model.layers.{layer}.post_feedforward_layernorm.weight"] = Tensor.Randn(Size) * 0.2f;
        }
        double[][] expected = Scores(ScoreLimit, FinalLimit), unlimited = Scores(null, null);
        Compare(Load(config), expected);
        config["layer_types"] = new[] { "sliding_attention", "full_attention", "sliding_attention", "full_attention" };
        Compare(Load(config), expected);
        Compare(Load(new(config) { ["attn_logit_softcapping"] = null!, ["final_logit_softcapping"] = null! }), unlimited);
        // In a GGUF file, the scores are divided by the size of a head, which here is another number.
        for (int layer = 0; layer < Layers; layer++) {
            tensors[$"model.layers.{layer}.self_attn.q_proj.weight"] *= MathF.Sqrt(Head / 10f);
        }
        Compare(LoadGguf("gemma2", config, ("attention.key_length", Head), ("attention.sliding_window", Near), ("attn_logit_softcapping", (float) ScoreLimit), ("final_logit_softcapping", (float) FinalLimit)), expected);

        double[][] Scores(double? scoreLimit, double? finalLimit) {
            double[][] x = Formulas.Map(Formulas.Rows(Of("model.embed_tokens"), Text), value => value * Math.Sqrt(Size));
            for (int layer = 0; layer < Layers; layer++) {
                string start = $"model.layers.{layer}.";
                x = Formulas.Add(x, Scaled(Attention(Scaled(x, start + "input_layernorm"), layer, Groups, layer % 2 is 0, 5000, 1 / Math.Sqrt(10), limit: scoreLimit), start + "post_attention_layernorm"));
                x = Formulas.Add(x, Scaled(FeedForward(Scaled(x, start + "pre_feedforward_layernorm"), layer, Formulas.GeluTanh), start + "post_feedforward_layernorm"));
            }
            return Formulas.Map(Formulas.Dense(Scaled(x, "model.norm"), Of("model.embed_tokens")), score => Formulas.Limit(score, finalLimit));
        }
        double[][] Scaled(double[][] rows, string name) => Formulas.RmsNorm(rows, Of(name), Epsilon, added: 1);
    }

    /// <summary>Phi-4 mini turns three quarters of each head, and texts beyond a limit turn all their positions in another way. A text that grows past it must be read again.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void Phi4MiniMatchesTheFormulas(bool isGguf) {
        const int Groups = 2, Head = 8, Turned = 6, Border = 6;
        double[] shorter = [1, 1.5, 2], longer = [1, 3, 9];
        double growth = Math.Sqrt(1 + Math.Log(64.0 / Border) / Math.Log(Border));
        Dictionary<string, object> config = WriteLlama("phi3", Groups, Head, isTied: true);
        config["partial_rotary_factor"] = 0.75;
        config["original_max_position_embeddings"] = Border;
        config["rope_scaling"] = new { type = "longrope", short_factor = shorter, long_factor = longer };
        double[][] whole = Scores(Text, longer), start = Scores(Text[..Border], shorter);
        for (int layer = 0; layer < Layers; layer++) {
            string own = $"model.layers.{layer}.";
            tensors[own + "self_attn.qkv_proj.weight"] = Tensor.Cat(0, [.. new[] { "q", "k", "v" }.Select(part => Of($"{own}self_attn.{part}_proj"))]);
            tensors[own + "mlp.gate_up_proj.weight"] = Tensor.Cat(0, Of(own + "mlp.gate_proj"), Of(own + "mlp.up_proj"));
            foreach (string part in new[] { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj" }) {
                tensors.Remove($"{own}{part}.weight");
            }
        }
        ggufOnly["rope_factors_short.weight"] = Tensor.FromArray([.. shorter.Select(value => (float) value)], 3);
        ggufOnly["rope_factors_long.weight"] = Tensor.FromArray([.. longer.Select(value => (float) value)], 3);
        Gpt network = (isGguf ? LoadGguf("phi3", config, ("attention.key_length", Head), ("rope.dimension_count", Turned), ("rope.scaling.original_context_length", Border), ("rope.scaling.attn_factor", (float) growth), ("attention.sliding_window", 0)) : Load(config)).Network;
        Assert.Equal((true, false, true), (network.KeepsCache(1, Border), network.KeepsCache(Border, Border + 1), network.KeepsCache(Border + 1, 60)));
        Tensor input = Check.Of([.. Text.Select(token => (float) token)], 1, Text.Length);
        Close(whole, network.Forward(input));
        Close(start, network.Forward(input.Slice(1, 0, Border)));
        KvCache[] caches = NewCaches();
        Close(start[..4], network.Forward(input.Slice(1, 0, 4), caches));
        Close(start[4..], network.Forward(input.Slice(1, 4, Border), caches));
        Assert.Contains("empty cache", Assert.Throws<InvalidOperationException>(() => network.Forward(input.Slice(1, Border, Text.Length), caches)).Message);
        caches = NewCaches();
        Close(whole[..7], network.Forward(input.Slice(1, 0, 7), caches));
        Close(whole[7..], network.Forward(input.Slice(1, 7, Text.Length), caches));

        // The generator reads the text again by itself, also if it starts at the limit or takes tokens back behind it.
        foreach (int length in new[] { 1, 3, Border, 8 }) {
            GenerationOptions options = new() { MaxTokens = 12, Temperature = 0 };
            int[] tokens = Generator.Generate(network, Text[..length], new Random(1), options with { UseCache = false });
            Assert.Equal(tokens, Generator.Generate(network, Text[..length], new Random(1), options));
        }
        ModelReader reader = new(network);
        List<int> text = [.. Text];
        Close(whole[^1..], Row(reader.Read(text, 1)));
        text.RemoveRange(Border, text.Count - Border);
        reader.Forget(text.Count - 1);
        Close(start[^1..], Row(reader.Read(text, 1)));

        KvCache[] NewCaches() => [.. Enumerable.Range(0, Layers).Select(_ => new KvCache())];
        Tensor Row(float[][] rows) => Tensor.FromArray(rows[0], 1, 1, Words);
        void Close(double[][] expected, Tensor found) => Check.Close([.. expected.SelectMany(row => row).Select(value => (float) value)], found, 2e-3);
        double[][] Scores(int[] tokens, double[] divisors) {
            double[][] x = Formulas.Rows(Of("model.embed_tokens"), tokens);
            for (int layer = 0; layer < Layers; layer++) {
                string own = $"model.layers.{layer}.";
                x = Formulas.Add(x, Attention(Rms(x, own + "input_layernorm"), layer, Groups, turned: Turned, divisors: divisors, growth: growth));
                x = Formulas.Add(x, FeedForward(Rms(x, own + "post_attention_layernorm"), layer, Formulas.Silu));
            }
            return Formulas.Dense(Rms(x, "model.norm"), Of("model.embed_tokens"));
        }
    }

    /// <summary>In models with experts, a router picks a few feed-forward blocks for each token. OLMoE takes their shares as they are, and Qwen 3 brings them to 1.</summary>
    [Theory]
    [InlineData("olmoe", "olmoe"), InlineData("qwen3_moe", "qwen3moe")]
    public void ModelsWithExpertsMatchTheFormulas(string type, string kind) {
        const int Groups = 2, Head = 4, Count = 5, PerToken = 2, Small = 10;
        bool isQwen = type is "qwen3_moe";
        int hidden = isQwen ? Small : Hidden;
        Dictionary<string, object> config = WriteLlama(type, Groups, Head, isTied: false);
        config["num_experts"] = Count;
        config["num_experts_per_tok"] = PerToken;
        config["norm_topk_prob"] = isQwen;
        if (isQwen) {
            config["moe_intermediate_size"] = Small;
            config["mlp_only_layers"] = Array.Empty<int>();
            config["decoder_sparse_step"] = 1;
        }
        double[][] x = Formulas.Rows(Of("model.embed_tokens"), Text);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.", own = start + "mlp.";
            Norm(start + "self_attn.q_norm", isQwen ? Head : Heads * Head);
            Norm(start + "self_attn.k_norm", isQwen ? Head : Groups * Head);
            foreach (string part in new[] { "gate", "up", "down" }) {
                tensors.Remove($"{own}{part}_proj.weight");
                for (int expert = 0; expert < Count; expert++) {
                    Add($"{own}experts.{expert}.{part}_proj.weight", part is "down" ? [Size, hidden] : [hidden, Size]);
                }
            }
            Add(own + "gate.weight", Count, Size);
            x = Formulas.Add(x, Attention(Rms(x, start + "input_layernorm"), layer, Groups, norm: isQwen ? PerHead : Rms));
            double[][] normed = Rms(x, start + "post_attention_layernorm"), scores = Formulas.Dense(normed, Of(own + "gate"));
            double[][][] results = [.. Enumerable.Range(0, Count).Select(expert => FeedForward(normed, layer, Formulas.Silu, $"experts.{expert}."))];
            x = Formulas.Add(x, [.. scores.Select((row, token) => {
                double sum = row.Sum(Math.Exp);
                (double Share, int Expert)[] chosen = [.. row.Select((score, expert) => (Math.Exp(score) / sum, expert)).OrderByDescending(entry => entry.Item1).Take(PerToken)];
                double whole = isQwen ? chosen.Sum(entry => entry.Share) : 1;
                return Enumerable.Range(0, Size).Select(i => chosen.Sum(entry => entry.Share / whole * results[entry.Expert][token][i])).ToArray();
            })]);
        }
        double[][] expected = Formulas.Dense(Rms(x, "model.norm"), Of("lm_head"));
        Compare(Load(config), expected);
        List<(string, object)> settings = [("expert_count", Count), ("expert_used_count", PerToken)];
        if (isQwen) {
            settings.Add(("expert_feed_forward_length", Small));
        }
        Compare(LoadGguf(kind, config, [.. settings]), expected);

        // The router decides which blocks run, so it stays exact.
        Gpt packed = LanguageModel.Load(folder, NumberType.Int8).Network;
        Assert.Equal(Layers, packed.NamedParameters().Count(entry => entry.Name.EndsWith("routerWeights") && entry.Value.IsTrainable));
        Assert.All(packed.NamedParameters().Where(entry => entry.Name.Contains(".expert")), entry => Assert.False(entry.Value.IsTrainable));

        foreach ((string setting, object value) in new (string, object)[] { ("mlp_only_layers", new[] { 1 }), ("decoder_sparse_step", 2), (isQwen ? "attention_bias" : "clip_qkv", isQwen ? true : 8.0) }) {
            Assert.Contains(setting, Assert.Throws<NotSupportedException>(() => Load(new(config) { [setting] = value })).Message);
        }
        Assert.Contains("num_experts_per_tok", Assert.Throws<InvalidDataException>(() => Load(new(config) { ["num_experts_per_tok"] = Count + 1 })).Message);

        double[][] PerHead(double[][] rows, string name) => [.. rows.Select(row => row.Chunk(Head).SelectMany(part => Rms([part], name)[0]).ToArray())];
    }

    /// <summary>OLMoE has the end token of OLMo 2 too, but uses another one.</summary>
    [Fact]
    public void KnowsTheEndTokenOfOlmoe() {
        const string End = "|||IP_ADDRESS|||";
        LanguageModel model = Load(new(WriteLlama("llama", 2, 4, isTied: true)) { ["eos_token_id"] = Words - 1 }, ["<|endoftext|>", End], "{{ bos_token }}{{ '<|user|>\n' }}");
        int[] ids = model.Chat!.Encode([new(ChatTemplate.User, "hi"), new(ChatTemplate.Assistant, "yo"), new(ChatTemplate.User, "ok")]);
        Assert.Equal([0, 5], ids.Index().Where(entry => entry.Item == Words - 1).Select(entry => entry.Index is 0 ? 0 : 5));
        Assert.DoesNotContain(Words - 2, ids);
        Assert.Equal(Words - 1, ids[0]);
        Assert.Equal(End, model.Tokenizer.SpecialName(Words - 1));
        Assert.Null(model.Tokenizer.SpecialName(0));
        Assert.Null(model.Tokenizer.SpecialName(Words));
    }

    /// <summary>The larger Gemma 3 models read pictures: an image network, averages of neighbouring patches, and a matrix make vectors that stand in the place of tokens. Those of one picture see each other in both directions.</summary>
    [Theory]
    [InlineData("language_model.model.", "", false), InlineData("model.language_model.", "model.", true)]
    public void Gemma3SeesPictures(string textPrefix, string otherPrefix, bool isPacked) {
        const int Groups = 1, Head = 6, Vision = 8, VisionHeads = 2, VisionHidden = 12, VisionLayers = 2, Side = 8, Patch = 2, Count = 4;
        string[] names = ["<bos>", "<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<end_of_image>", "<image_soft_token>"];
        Dictionary<string, object> text = WriteLlama("gemma3_text", Groups, Head, isTied: true);
        text.Remove("tie_word_embeddings");
        text["vocab_size"] = Words;
        text["query_pre_attn_scalar"] = 10;
        text["sliding_window"] = Near;
        text["sliding_window_pattern"] = 3;
        text["rope_local_base_freq"] = 70;
        tensors["model.norm.weight"] = Tensor.Randn(Size) * 0.2f;
        for (int layer = 0; layer < Layers; layer++) {
            foreach ((string name, int size) in new[] { ("input_layernorm", Size), ("post_attention_layernorm", Size), ("pre_feedforward_layernorm", Size), ("post_feedforward_layernorm", Size), ("self_attn.q_norm", Head), ("self_attn.k_norm", Head) }) {
                tensors[$"model.layers.{layer}.{name}.weight"] = Tensor.Randn(size) * 0.2f;
            }
        }
        const string Seen = "vision_tower.vision_model.", Bridge = "multi_modal_projector.";
        Dictionary<string, Tensor> vision = [];
        Whole("embeddings.patch_embedding", Vision, 3, Patch, Patch);
        vision[Seen + "embeddings.position_embedding.weight"] = Tensor.Randn(Side / Patch * (Side / Patch), Vision) * 0.3f;
        for (int layer = 0; layer < VisionLayers; layer++) {
            string start = $"encoder.layers.{layer}.";
            foreach (string part in new[] { "q_proj", "k_proj", "v_proj", "out_proj" }) {
                Whole($"{start}self_attn.{part}", Vision, Vision);
            }
            Whole(start + "mlp.fc1", VisionHidden, Vision);
            Whole(start + "mlp.fc2", Vision, VisionHidden);
            Whole(start + "layer_norm1", Vision);
            Whole(start + "layer_norm2", Vision);
        }
        Whole("post_layernorm", Vision);
        vision[Bridge + "mm_input_projection_weight"] = Tensor.Randn(Vision, Size) * 0.3f;
        vision[Bridge + "mm_soft_emb_norm.weight"] = Tensor.Randn(Vision) * 0.2f;

        Dictionary<string, Tensor> original = new(tensors);
        tensors.Clear();
        foreach ((string name, Tensor value) in original) {
            tensors[textPrefix + name["model.".Length..]] = value;
        }
        foreach ((string name, Tensor value) in vision) {
            tensors[otherPrefix + name] = value;
        }
        Dictionary<string, object> config = new() {
            ["model_type"] = "gemma3", ["text_config"] = text, ["mm_tokens_per_image"] = Count, ["boi_token_index"] = Words - 3, ["eoi_token_index"] = Words - 2, ["image_token_index"] = Words - 1,
            ["vision_config"] = new { model_type = "siglip_vision_model", hidden_size = Vision, intermediate_size = VisionHidden, num_hidden_layers = VisionLayers, num_attention_heads = VisionHeads, image_size = Side, patch_size = Patch, vision_use_head = false }
        };
        LanguageModel model = Load(config, names);
        Tensor[] pictures = [Tensor.Rand(3, Side, Side), Tensor.Rand(3, Side, Side)];
        double[][][] vectors = [.. pictures.Select(See)];
        foreach ((double[][] expected, Tensor picture) in vectors.Zip(pictures)) {
            Tensor found = model.ReadPicture(picture);
            Assert.Equal([Count, Size], found.Shape);
            Check.Close(Flat(expected), found, 1e-3);
            Assert.Same(found, model.ReadPicture(picture));
        }

        // Instructions, both pictures, and then the question. Everything between two special tokens is one text.
        ChatMessage[] messages = [new(ChatTemplate.System, "be"), new(ChatTemplate.User, " hi ") { Images = pictures }];
        int[] prompt = model.Chat!.Encode(messages);
        string written = string.Concat(prompt.Select(id => id >= Words - names.Length ? names[id - Words + names.Length] : model.Tokenizer.Decode([id])));
        string one = "<start_of_image>" + string.Concat(Enumerable.Repeat("<image_soft_token>", Count)) + "<end_of_image>";
        Assert.Equal($"<bos><start_of_turn>user\nbe\n\n\n\n{one}\n\n\n\n{one}\n\nhi<end_of_turn>\n<start_of_turn>model\n", written);

        int[] starts = [.. prompt.Index().Where(entry => entry.Index > 0 && entry.Item == Words - 1 && prompt[entry.Index - 1] == Words - 3).Select(entry => entry.Index)];
        InsertedVectors[] inserted = [.. starts.Zip(pictures, (start, picture) => new InsertedVectors(start, model.ReadPicture(picture)))];
        double[][] scores = Scores();
        Tensor input = Check.Of([.. prompt.Select(token => (float) token)], 1, prompt.Length);
        Check.Close(Flat(scores), model.Network.Forward(input, null, inserted: inserted), 2e-3);
        KvCache[] caches = [.. Enumerable.Range(0, Layers).Select(_ => new KvCache())];
        List<float> parts = [];
        int middle = starts[1] - 2;
        parts.AddRange(model.Network.Forward(input.Slice(1, 0, middle), caches, inserted: [inserted[0]]).ToArray());
        parts.AddRange(model.Network.Forward(input.Slice(1, middle, prompt.Length), caches, inserted: [inserted[1] with { Start = 2 }]).ToArray());
        Check.Close(Flat(scores), Tensor.FromArray([.. parts], 1, prompt.Length, Words), 2e-3);

        // The answer starts with the best token, and is the same without a cache.
        GenerationOptions options = new() { MaxTokens = 6, Temperature = 0, StopTokens = [] };
        int[] tokens = [.. Generator.Stream(model.Network, prompt, new Random(1), options, inserted)];
        Assert.Equal(Array.IndexOf(scores[^1], scores[^1].Max()), tokens[0]);
        Assert.Equal(tokens, Generator.Stream(model.Network, prompt, new Random(1), options with { UseCache = false }, inserted));
        Assert.Equal(model.Tokenizer.Decode(tokens.TakeWhile(token => !model.StopTokens.Contains(token))), string.Concat(model.Answer(messages, new Random(1), options)));
        Assert.NotEqual(Flat(scores), model.Network.Forward(input).ToArray());

        if (isPacked) {
            LanguageModel small = LanguageModel.Load(folder, NumberType.Float16);
            Check.Close(Flat(vectors[0]), small.ReadPicture(pictures[0]), 1e-2);
        }
        Assert.Contains("[3, height, width]", Assert.Throws<ArgumentException>(() => model.ReadPicture(Tensor.Rand(1, Side, Side))).Message);
        Assert.Throws<NotSupportedException>(() => model.Chat.EncodeForTraining(messages));
        Assert.Throws<ArgumentException>(() => model.Network.Forward(input, null, inserted: [inserted[0], inserted[0]]));
        Assert.Throws<ArgumentException>(() => model.Network.Forward(input, null, inserted: [inserted[0] with { Start = prompt.Length - 1 }]));
        Assert.Contains("layer_norm_eps", Assert.Throws<NotSupportedException>(() => Load(new(config) { ["vision_config"] = new { layer_norm_eps = 0.1 } }, names)).Message);

        void Whole(string name, int outputs, params int[] inputs) {
            vision[$"{Seen}{name}.weight"] = inputs.Length is 0 ? Tensor.Rand(outputs) + 0.5f : Tensor.Randn([outputs, .. inputs]) * 0.3f;
            vision[$"{Seen}{name}.bias"] = Tensor.Randn(outputs) * 0.3f;
        }
        float[] Flat(double[][] rows) => [.. rows.SelectMany(row => row).Select(value => (float) value)];

        double[][] See(Tensor picture) {
            float[] pixels = picture.ToArray(), filters = vision[Seen + "embeddings.patch_embedding.weight"].ToArray(), shift = vision[Seen + "embeddings.patch_embedding.bias"].ToArray();
            int across = Side / Patch;
            double[][] x = [.. Enumerable.Range(0, across * across).Select(patch => Enumerable.Range(0, Vision).Select(i => shift[i] + (
                from color in Enumerable.Range(0, 3) from row in Enumerable.Range(0, Patch) from column in Enumerable.Range(0, Patch)
                select (2.0 * pixels[(color * Side + patch / across * Patch + row) * Side + patch % across * Patch + column] - 1) * filters[((i * 3 + color) * Patch + row) * Patch + column]).Sum()).ToArray())];
            x = Formulas.Add(x, Formulas.Rows(vision[Seen + "embeddings.position_embedding.weight"], Enumerable.Range(0, across * across)));
            for (int layer = 0; layer < VisionLayers; layer++) {
                string start = $"encoder.layers.{layer}.";
                double[][] normed = Normed(x, start + "layer_norm1");
                x = Formulas.Add(x, Through(Formulas.Attend(Through(normed, start + "self_attn.q_proj"), Through(normed, start + "self_attn.k_proj"), Through(normed, start + "self_attn.v_proj"), VisionHeads, VisionHeads, (_, _, _) => 0), start + "self_attn.out_proj"));
                x = Formulas.Add(x, Through(Formulas.Map(Through(Normed(x, start + "layer_norm2"), start + "mlp.fc1"), Formulas.GeluTanh), start + "mlp.fc2"));
            }
            x = Normed(x, "post_layernorm");
            double[][] averages = [.. Enumerable.Range(0, Count).Select(block => Enumerable.Range(0, Vision).Select(i => (from row in Enumerable.Range(0, 2) from column in Enumerable.Range(0, 2) select x[(block / 2 * 2 + row) * across + block % 2 * 2 + column][i]).Average()).ToArray())];
            return Formulas.Dense(Formulas.RmsNorm(averages, vision[Bridge + "mm_soft_emb_norm.weight"], 1e-6, added: 1), vision[Bridge + "mm_input_projection_weight"].T);
        }
        double[][] Through(double[][] rows, string name) => Formulas.Dense(rows, vision[$"{Seen}{name}.weight"], vision[$"{Seen}{name}.bias"]);
        double[][] Normed(double[][] rows, string name) => Formulas.LayerNorm(rows, vision[$"{Seen}{name}.weight"], vision[$"{Seen}{name}.bias"], 1e-6);

        double[][] Scores() {
            double[][] x = Formulas.Map(Formulas.Rows(original["model.embed_tokens.weight"], prompt), value => value * Math.Sqrt(Size));
            for (int picture = 0; picture < 2; picture++) {
                vectors[picture].CopyTo(x, starts[picture]);
            }
            for (int layer = 0; layer < Layers; layer++) {
                string start = $"model.layers.{layer}.", own = start + "self_attn.", feed = start + "mlp.";
                bool isNear = layer is not 2;
                double[][] normed = Scaled(x, start + "input_layernorm");
                double[][] attended = Formulas.Attend(PerHead(Formulas.Dense(normed, Get(own + "q_proj")), own + "q_norm"), PerHead(Formulas.Dense(normed, Get(own + "k_proj")), own + "k_norm"), Formulas.Dense(normed, Get(own + "v_proj")), Heads, Groups,
                    (_, query, key) => key <= query && (!isNear || query - key < Near) || starts.Any(first => query >= first && query < first + Count && key >= first && key < first + Count) ? 0 : null, isNear ? 70 : 5000, 1 / Math.Sqrt(10));
                x = Formulas.Add(x, Scaled(Formulas.Dense(attended, Get(own + "o_proj")), start + "post_attention_layernorm"));
                normed = Scaled(x, start + "pre_feedforward_layernorm");
                x = Formulas.Add(x, Scaled(Formulas.Dense(Formulas.Multiply(Formulas.Map(Formulas.Dense(normed, Get(feed + "gate_proj")), Formulas.GeluTanh), Formulas.Dense(normed, Get(feed + "up_proj"))), Get(feed + "down_proj")), start + "post_feedforward_layernorm"));
            }
            return Formulas.Dense(Scaled(x, "model.norm"), original["model.embed_tokens.weight"]);
        }
        Tensor Get(string name) => original[name + ".weight"];
        double[][] Scaled(double[][] rows, string name) => Formulas.RmsNorm(rows, Get(name), Epsilon, added: 1);
        double[][] PerHead(double[][] rows, string name) => [.. rows.Select(row => row.Chunk(Head).SelectMany(part => Scaled([part], name)[0]).ToArray())];
    }

    /// <summary>The settings of gemma-3-4b-it leave out everything that has the usual value.</summary>
    [Fact]
    public void KnowsTheUsualSettingsOfGemma3() {
        using JsonDocument config = JsonDocument.Parse("""
            { "model_type": "gemma3", "boi_token_index": 255999, "eoi_token_index": 256000, "image_token_index": 262144, "mm_tokens_per_image": 256,
              "text_config": { "hidden_size": 2560, "intermediate_size": 10240, "model_type": "gemma3_text", "num_hidden_layers": 34, "rope_scaling": { "factor": 8.0, "rope_type": "linear" }, "sliding_window": 1024 },
              "vision_config": { "hidden_size": 1152, "image_size": 896, "intermediate_size": 4304, "model_type": "siglip_vision_model", "num_attention_heads": 16, "num_hidden_layers": 27, "patch_size": 14, "vision_use_head": false } }
            """);
        DecoderPlan plan = DecoderFamilies.All["gemma3"](new ModelSettings(config.RootElement, "config.json"));
        TransformerOptions options = plan.Options;
        Assert.Equal((262208, 4, 8, 256, 2560, 34, 131072), (plan.VocabularySize, plan.KeyValueHeads, options.Heads, options.HeadSize, options.Features, options.Layers, options.MaxLength));
        Assert.Equal((1_000_000f, 8f, 1 / 16f), (options.RotaryBase, Assert.IsType<LinearScaling>(options.RotaryScaling).Factor, options.Details!.AttentionScale));
        Assert.Equal((new LayerAttention(1024, 10000), new LayerAttention()), (options.LayerAttentions![0], options.LayerAttentions[5]));
        Assert.Equal(new PictureMarks(255999, 262144, 256000, 256), plan.Pictures!.Marks);
        Assert.Equal((27, 16, 1152, 4304, 896, 14), (plan.Pictures.Options.Layers, plan.Pictures.Options.Heads, plan.Pictures.Options.Features, plan.Pictures.Options.HiddenSize, plan.Pictures.Options.ImageSize, plan.Pictures.Options.PatchSize));
    }

    /// <summary>A model that only reads texts refuses pictures instead of leaving them out.</summary>
    [Fact]
    public void TextModelsRefusePictures() {
        LanguageModel model = Load(WriteLlama("llama", 2, 4, isTied: true), ["<bos>", "<start_of_turn>", "<end_of_turn>"]);
        Assert.Null(model.Pictures);
        ChatMessage message = new(ChatTemplate.User, "hi") { Images = [Tensor.Rand(3, 4, 4)] };
        Assert.Contains("cannot see pictures", Assert.Throws<NotSupportedException>(() => model.Answer([message], new Random(1))).Message);
        Assert.Throws<NotSupportedException>(() => model.ReadPicture(message.Images[0]));
        Assert.Equal(new ChatMessage(ChatTemplate.User, "hi"), new ChatMessage(ChatTemplate.User, "hi"));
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
        Dictionary<string, object> config = new() { ["model_type"] = "gpt2", ["n_embd"] = Size, ["n_head"] = Heads, ["n_layer"] = Layers, ["n_positions"] = 20, ["layer_norm_epsilon"] = Epsilon, ["activation_function"] = "gelu_new" };
        LanguageModel model = Load(config);
        double[][] expected = Formulas.Dense(Normed(x, "ln_f"), Of(prefix + "wte"));
        Compare(model, expected);
        Compare(LoadGguf("gpt2", config), expected);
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
    [InlineData("<s>,</s>,[INST],[/INST]", null, "[<s>][[INST]]hi[[/INST]]yo[</s>][[INST]]be nice\n\nok[[/INST]]")]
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

    /// <summary>Later models of Mistral have the same tokens, but write no space after them, or have others for instructions. Wrong marks would be worse than none.</summary>
    [Fact]
    public void KnowsOnlyTheEarlyFormatOfMistral() {
        Dictionary<string, object> config = WriteLlama("mistral", 2, 4, isTied: true);
        string[] names = ["<s>", "</s>", "[INST]", "[/INST]"];
        Assert.NotNull(Load(config, names, "{{ '[INST] ' + message['content'] + '[/INST]' }}").Chat);
        Assert.Null(Load(config, names, "{{ '[INST]' + message['content'] + '[/INST]' }}").Chat);
        Assert.Null(Load(config, [.. names, "[SYSTEM_PROMPT]"], "{{ '[INST] ' + message['content'] + '[/INST]' }}").Chat);
    }

    /// <summary>A text to continue starts with the token that the tokenizer file asks for.</summary>
    [Fact]
    public void ContinuesAfterStartToken() {
        LanguageModel model = Load(WriteLlama("llama", 2, 4, isTied: true), around: new { type = "TemplateProcessing", single = new object[] { new { SpecialToken = new { id = "x", type_id = 0 } }, new { Sequence = new { id = "A", type_id = 0 } } },
            special_tokens = new Dictionary<string, object> { ["x"] = new { ids = new[] { Words - 1 } } } });
        GenerationOptions options = new() { MaxTokens = 12 };
        Assert.Equal(model.Tokenizer.Decode(Generator.Generate(model.Network, [Words - 1, .. model.Tokenizer.Encode("cat")], new Random(3), options)), string.Concat(model.Continue("cat", new Random(3), options)));
    }
}
