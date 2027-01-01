using System.Text.Json;
using System.Text.Json.Nodes;
using Grove.IO;
using Grove.Models;
using Grove.Nn;

namespace Grove.Generate.Tests;

/// <summary>Tests for the families of text encoders after BERT. Each is written as a tiny made-up model in its published format and compared with the published formulas.</summary>
public sealed class EncoderFamilyTests : IDisposable {
    const int Size = 8, Heads = 2, Hidden = 12, Layers = 4, Positions = 24;
    private static readonly string[] Vocabulary = ["<s>", "<pad>", "</s>", "<unk>", "cat", "dog", "##s", "rain", "sun", "the", "a", "."];
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;
    private readonly Dictionary<string, Tensor> tensors = [];

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private void Write(string name, object content) => File.WriteAllText(Path.Combine(folder, name), JsonSerializer.Serialize(content));

    private void Add(string name, params int[] shape) => tensors[name] = 0.5f * Tensor.Randn(shape);

    private void Norm(string name, bool hasShift = true) {
        tensors[name + ".weight"] = Tensor.Rand(Size) + 0.5f;
        if (hasShift) {
            Add(name + ".bias", Size);
        }
    }

    private void WriteFiles(object config, object? around) {
        Write("config.json", config);
        Write("tokenizer.json", new {
            added_tokens = Vocabulary[..4].Index().Select(entry => new { id = entry.Index, content = entry.Item, special = true }), normalizer = new { type = "BertNormalizer", lowercase = true }, pre_tokenizer = new { type = "BertPreTokenizer" },
            post_processor = around, model = new { type = "WordPiece", unk_token = "<unk>", continuing_subword_prefix = "##", vocab = Vocabulary.Index().ToDictionary(entry => entry.Item, entry => entry.Index) }
        });
        Safetensors.Save(Path.Combine(folder, "model.safetensors"), tensors);
    }

    /// <summary>Names of the weights of one layer: query, key, value, output, first and second dense layer, and the two norms.</summary>
    private static string[] NamesOf(string type, int layer) => type switch {
        "mpnet" => [.. new[] { "attention.attn.q", "attention.attn.k", "attention.attn.v", "attention.attn.o", "intermediate.dense", "output.dense", "attention.LayerNorm", "output.LayerNorm" }.Select(name => $"encoder.layer.{layer}.{name}")],
        "distilbert" => [.. new[] { "attention.q_lin", "attention.k_lin", "attention.v_lin", "attention.out_lin", "ffn.lin1", "ffn.lin2", "sa_layer_norm", "output_layer_norm" }.Select(name => $"distilbert.transformer.layer.{layer}.{name}")],
        _ => [.. new[] { "attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "intermediate.dense", "output.dense", "attention.output.LayerNorm", "output.LayerNorm" }.Select(name => $"roberta.encoder.layer.{layer}.{name}")]
    };

    /// <summary>RoBERTa counts positions from after the padding token, MPNet adds a number for each distance, and DistilBERT is a plain smaller BERT. Vectors, tokens and the longest text are those of the published models.</summary>
    [Theory]
    [InlineData("roberta"), InlineData("xlm-roberta"), InlineData("mpnet"), InlineData("distilbert")]
    public void MatchesTheFormulas(string type) {
        Tensor.Seed(6);
        string start = type switch { "mpnet" => "", "distilbert" => "distilbert.", _ => "roberta." };
        int offset = type is "distilbert" ? 0 : 2;
        double epsilon = type is "distilbert" ? 1e-12 : 1e-3;
        Add(start + "embeddings.word_embeddings.weight", Vocabulary.Length, Size);
        Add(start + "embeddings.position_embeddings.weight", Positions, Size);
        Norm(start + "embeddings.LayerNorm");
        for (int layer = 0; layer < Layers; layer++) {
            string[] names = NamesOf(type, layer);
            foreach ((int i, string name) in names[..6].Index()) {
                (int outputs, int inputs) = i switch { 4 => (Hidden, Size), 5 => (Size, Hidden), _ => (Size, Size) };
                Add(name + ".weight", outputs, inputs);
                Add(name + ".bias", outputs);
            }
            Norm(names[6]);
            Norm(names[7]);
        }
        if (type is "mpnet") {
            Add("encoder.relative_attention_bias.weight", 32, Heads);
        } else if (type is not "distilbert") {
            Add("roberta.embeddings.token_type_embeddings.weight", 1, Size);
            Add("lm_head.dense.weight", Size, Size);
        }
        object around = type is "mpnet" ? new { type = "RobertaProcessing", sep = new object[] { "</s>", 2 }, cls = new object[] { "<s>", 0 } }
            : new { type = "TemplateProcessing", single = new object[] { new { SpecialToken = new { id = "<s>", type_id = 0 } }, new { Sequence = new { id = "A", type_id = 0 } }, new { SpecialToken = new { id = "</s>", type_id = 0 } } },
                    special_tokens = new Dictionary<string, object> { ["<s>"] = new { id = "<s>", ids = new[] { 0 } }, ["</s>"] = new { id = "</s>", ids = new[] { 2 } } } };
        WriteFiles(type is "distilbert" ? new { model_type = type, dim = Size, n_heads = Heads, n_layers = Layers, hidden_dim = Hidden, max_position_embeddings = Positions, vocab_size = Vocabulary.Length, activation = "gelu", pad_token_id = 1 }
            : new { model_type = type, hidden_size = Size, num_attention_heads = Heads, num_hidden_layers = Layers, intermediate_size = Hidden, max_position_embeddings = Positions, vocab_size = Vocabulary.Length, layer_norm_eps = epsilon, hidden_act = "gelu", type_vocab_size = 1, pad_token_id = 1 },
            type is "xlm-roberta" ? null : around);

        TextEncoder encoder = TextEncoder.Load(folder);
        SavedCopy.Check(folder);
        Assert.Equal(Positions - offset, encoder.MaxLength);
        Assert.Equal(encoder.MaxLength, encoder.Encode(string.Join(' ', Enumerable.Repeat("sun", 50))).Length);
        const string Text = "The dogs. a cat the rain the sun . . dogs a a";
        int[] tokens = encoder.Encode(Text);
        Assert.Equal([0, 9, 5, 6, 11, 10], tokens[..6]);
        Assert.Equal(2, tokens[^1]);

        double[][] x = Formulas.Add(Formulas.Rows(tensors[start + "embeddings.word_embeddings.weight"], tokens), Formulas.Rows(tensors[start + "embeddings.position_embeddings.weight"], Enumerable.Range(offset, tokens.Length)));
        if (tensors.TryGetValue(start + "embeddings.token_type_embeddings.weight", out Tensor? kinds)) {
            x = Formulas.Add(x, Formulas.Rows(kinds, tokens.Select(_ => 0)));
        }
        x = Normed(x, start + "embeddings.LayerNorm");
        for (int layer = 0; layer < Layers; layer++) {
            string[] names = NamesOf(type, layer);
            x = Normed(Formulas.Add(x, Dense(Formulas.Attend(Dense(x, names[0]), Dense(x, names[1]), Dense(x, names[2]), Heads, Heads, Extra), names[3])), names[6]);
            x = Normed(Formulas.Add(x, Dense(Formulas.Map(Dense(x, names[4]), Formulas.Gelu), names[5])), names[7]);
        }
        double[] mean = [.. Enumerable.Range(0, Size).Select(i => x.Average(row => row[i]))];
        double length = Math.Sqrt(mean.Sum(value => value * value));
        // The other text is longer, so there is padding too.
        Tensor found = encoder.Embed([Text, Text + " the rain rain rain"]).Slice(0, 0, 1);
        Check.Close([.. mean.Select(value => (float) (value / length))], found, 1e-4);
        if (type is not "mpnet") {
            CompareClasses(x);
        }

        double[][] Dense(double[][] rows, string name) => Formulas.Dense(rows, tensors[name + ".weight"], tensors[name + ".bias"]);
        double[][] Normed(double[][] rows, string name) => Formulas.LayerNorm(rows, tensors[name + ".weight"], tensors[name + ".bias"], epsilon);
        double? Extra(int head, int query, int key) {
            if (type is not "mpnet") {
                return 0;
            }
            int distance = Math.Abs(query - key), group = distance < 8 ? distance : (int) (8 + Math.Log(distance / 8.0) / Math.Log(16) * 8);
            return tensors["encoder.relative_attention_bias.weight"].ToArray()[(key > query ? group + 16 : group) * Heads + head];
        }
    }

    static readonly object Around = new { type = "BertProcessing", sep = new object[] { "</s>", 2 }, cls = new object[] { "<s>", 0 } };
    const string Sentence = "The dogs. a cat the rain the sun . . dogs a a";

    /// <summary>Compares the average of the expected vectors with what the encoder finds, also next to a longer text.</summary>
    private TextEncoder Compare(double[][] expected, string longer = " the rain rain rain") {
        double[] mean = [.. Enumerable.Range(0, Size).Select(i => expected.Average(row => row[i]))];
        double length = Math.Sqrt(mean.Sum(value => value * value));
        TextEncoder encoder = TextEncoder.Load(folder);
        SavedCopy.Check(folder);
        Check.Close([.. mean.Select(value => (float) (value / length))], encoder.Embed([Sentence, Sentence + longer]).Slice(0, 0, 1), 1e-4);
        return encoder;
    }

    /// <summary>Adds the last layers of a classifier to the files, and compares its chances with the formulas.</summary>
    /// <param name="vectors">Expected vector of each token of the sentence.</param>
    /// <param name="isMean">Whether the average is used instead of the first token.</param>
    private void CompareClasses(double[][] vectors, bool isMean = false) {
        string path = Path.Combine(folder, "config.json");
        JsonNode config = JsonNode.Parse(File.ReadAllText(path))!;
        string type = (string) config["model_type"]!;
        config["id2label"] = new JsonObject { ["0"] = "no", ["1"] = "yes", ["2"] = "maybe" };
        if (type is "modernbert") {
            config["classifier_pooling"] = isMean ? "mean" : "cls";
        }
        File.WriteAllText(path, config.ToJsonString());
        (string dense, Func<double, double> activation, string output) = type switch {
            "distilbert" => ("pre_classifier", value => Math.Max(0, value), "classifier"), "deberta-v2" => ("pooler.dense", Formulas.Gelu, "classifier"), "modernbert" => ("head.dense", Formulas.Gelu, "classifier"),
            "electra" => ("classifier.dense", Formulas.Gelu, "classifier.out_proj"), _ => ("classifier.dense", (Func<double, double>) Math.Tanh, "classifier.out_proj")
        };
        AddDense(dense, Size, Size, hasBias: type is not "modernbert");
        AddDense(output, 3, Size);
        double[][] row = Formulas.Map(Dense([isMean ? [.. Enumerable.Range(0, Size).Select(i => vectors.Average(vector => vector[i]))] : vectors[0]], dense), activation);
        if (type is "modernbert") {
            Norm("head.norm", hasShift: false);
            row = Formulas.LayerNorm(row, tensors["head.norm.weight"], null, 1e-3);
        }
        Safetensors.Save(Path.Combine(folder, "model.safetensors"), tensors);
        double[] powers = [.. Dense(row, output)[0].Select(Math.Exp)];
        TextScorer scorer = TextScorer.Load(folder);
        Assert.Equal(["no", "yes", "maybe"], scorer.Labels);
        Check.Close([.. powers.Select(power => (float) (power / powers.Sum()))], scorer.Classify([Sentence, Sentence + " the rain rain"]).Slice(0, 0, 1), 1e-4);
    }

    private double[][] Dense(double[][] rows, string name) => Formulas.Dense(rows, tensors[name + ".weight"], tensors.GetValueOrDefault(name + ".bias"));

    private void AddDense(string name, int outputs, int inputs, bool hasBias = true) {
        Add(name + ".weight", outputs, inputs);
        if (hasBias) {
            Add(name + ".bias", outputs);
        }
    }

    static readonly int[] SentenceTokens = [0, 9, 5, 6, 11, 10, 4, 9, 7, 9, 8, 11, 11, 5, 6, 10, 10, 2];

    /// <summary>ELECTRA and ALBERT have token vectors of 6 numbers in a network of 8. The four layers of ALBERT use only two sets of weights.</summary>
    [Theory]
    [InlineData("electra"), InlineData("albert")]
    public void SmallerTokenVectorsMatchTheFormulas(string type) {
        Tensor.Seed(16);
        const int Small = 6;
        bool isAlbert = type is "albert";
        string start = type + ".", map = start + (isAlbert ? "encoder.embedding_hidden_mapping_in" : "embeddings_project");
        Add(start + "embeddings.word_embeddings.weight", Vocabulary.Length, Small);
        Add(start + "embeddings.position_embeddings.weight", Positions, Small);
        Add(start + "embeddings.token_type_embeddings.weight", 2, Small);
        tensors[start + "embeddings.LayerNorm.weight"] = Tensor.Rand(Small) + 0.5f;
        Add(start + "embeddings.LayerNorm.bias", Small);
        AddDense(map, Size, Small);
        AddDense(isAlbert ? "predictions.dense" : "discriminator_predictions.dense", Size, Size);
        string[] Names(int layer) => isAlbert ? [.. new[] { "attention.query", "attention.key", "attention.value", "attention.dense", "ffn", "ffn_output", "attention.LayerNorm", "full_layer_layer_norm" }.Select(name => $"albert.encoder.albert_layer_groups.{layer / 2}.albert_layers.0.{name}")]
            : [.. NamesOf("roberta", layer).Select(name => name.Replace("roberta.", "electra."))];
        for (int layer = 0; layer < Layers; layer += isAlbert ? 2 : 1) {
            foreach ((int i, string name) in Names(layer).Index()) {
                if (i >= 6) {
                    Norm(name);
                } else {
                    AddDense(name, i is 4 ? Hidden : Size, i is 5 ? Hidden : Size);
                }
            }
        }
        Dictionary<string, object> config = new() {
            ["model_type"] = type, ["embedding_size"] = Small, ["hidden_size"] = Size, ["num_attention_heads"] = Heads, ["num_hidden_layers"] = Layers, ["intermediate_size"] = Hidden, ["max_position_embeddings"] = Positions, ["vocab_size"] = Vocabulary.Length,
            ["layer_norm_eps"] = 1e-3, ["hidden_act"] = isAlbert ? "gelu_new" : "gelu", ["type_vocab_size"] = 2, ["pad_token_id"] = 1, ["num_hidden_groups"] = 2, ["inner_group_num"] = 1
        };
        WriteFiles(config, Around);

        double[][] x = Formulas.Add(Formulas.Rows(tensors[start + "embeddings.word_embeddings.weight"], SentenceTokens), Formulas.Rows(tensors[start + "embeddings.position_embeddings.weight"], Enumerable.Range(0, SentenceTokens.Length)));
        x = Normed(Formulas.Add(x, Formulas.Rows(tensors[start + "embeddings.token_type_embeddings.weight"], SentenceTokens.Select(_ => 0))), start + "embeddings.LayerNorm");
        x = Dense(x, map);
        for (int layer = 0; layer < Layers; layer++) {
            string[] names = Names(layer);
            x = Normed(Formulas.Add(x, Dense(Formulas.Attend(Dense(x, names[0]), Dense(x, names[1]), Dense(x, names[2]), Heads, Heads, (_, _, _) => 0), names[3])), names[6]);
            x = Normed(Formulas.Add(x, Dense(Formulas.Map(Dense(x, names[4]), isAlbert ? Formulas.GeluTanh : Formulas.Gelu), names[5])), names[7]);
        }
        Assert.Equal(SentenceTokens, Compare(x).Encode(Sentence));
        if (!isAlbert) {
            CompareClasses(x);
        }

        config["inner_group_num"] = 2;
        config["embedding_size"] = Size;
        WriteFiles(config, Around);
        Assert.Contains(isAlbert ? "inner_group_num" : "wrong shape", Assert.ThrowsAny<Exception>(() => TextEncoder.Load(folder)).Message);

        double[][] Normed(double[][] rows, string name) => Formulas.LayerNorm(rows, tensors[name + ".weight"], tensors[name + ".bias"], 1e-3);
    }

    /// <summary>T5 has no start token, heads of their own size, scores that are not divided, and only distances instead of positions. Later versions have gates.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void T5MatchesTheFormulas(bool isGated) {
        Tensor.Seed(17);
        const int Head = 3, Groups = 8, Farthest = 10;
        Add("shared.weight", Vocabulary.Length, Size);
        tensors["encoder.embed_tokens.weight"] = tensors["shared.weight"];
        Add("decoder.final_layer_norm.weight", Size);
        Add("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", Groups, Heads);
        Norm("encoder.final_layer_norm", hasShift: false);
        string[] first = isGated ? ["wi_0", "wi_1"] : ["wi"];
        for (int layer = 0; layer < Layers; layer++) {
            string attention = $"encoder.block.{layer}.layer.0.", feed = $"encoder.block.{layer}.layer.1.";
            foreach (string name in new[] { "q", "k", "v" }) {
                AddDense($"{attention}SelfAttention.{name}", Heads * Head, Size, hasBias: false);
            }
            AddDense(attention + "SelfAttention.o", Size, Heads * Head, hasBias: false);
            foreach (string name in first) {
                AddDense($"{feed}DenseReluDense.{name}", Hidden, Size, hasBias: false);
            }
            AddDense(feed + "DenseReluDense.wo", Size, Hidden, hasBias: false);
            Norm(attention + "layer_norm", hasShift: false);
            Norm(feed + "layer_norm", hasShift: false);
        }
        WriteFiles(new { model_type = "t5", d_model = Size, num_heads = Heads, d_kv = Head, num_layers = Layers, d_ff = Hidden, n_positions = Positions, vocab_size = Vocabulary.Length, layer_norm_epsilon = 1e-3, pad_token_id = 1,
                         feed_forward_proj = isGated ? "gated-gelu" : "relu", relative_attention_num_buckets = Groups, relative_attention_max_distance = Farthest },
                   new { type = "TemplateProcessing", single = new object[] { new { Sequence = new { id = "A", type_id = 0 } }, new { SpecialToken = new { id = "</s>", type_id = 0 } } }, special_tokens = new Dictionary<string, object> { ["</s>"] = new { id = "</s>", ids = new[] { 2 } } } });

        float[] distances = tensors["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].ToArray();
        double[][] x = Formulas.Rows(tensors["shared.weight"], SentenceTokens[1..]);
        for (int layer = 0; layer < Layers; layer++) {
            string attention = $"encoder.block.{layer}.layer.0.", feed = $"encoder.block.{layer}.layer.1.";
            double[][] normed = Normed(x, attention + "layer_norm");
            x = Formulas.Add(x, Dense(Formulas.Attend(Dense(normed, attention + "SelfAttention.q"), Dense(normed, attention + "SelfAttention.k"), Dense(normed, attention + "SelfAttention.v"), Heads, Heads,
                                                      (head, query, key) => distances[Formulas.T5Group(query, key, Groups, Farthest) * Heads + head], scale: 1), attention + "SelfAttention.o"));
            normed = Normed(x, feed + "layer_norm");
            double[][] hidden = Formulas.Map(Dense(normed, feed + "DenseReluDense." + first[0]), isGated ? Formulas.GeluTanh : value => Math.Max(0, value));
            x = Formulas.Add(x, Dense(isGated ? Formulas.Multiply(hidden, Dense(normed, feed + "DenseReluDense.wi_1")) : hidden, feed + "DenseReluDense.wo"));
        }
        Assert.Equal(SentenceTokens[1..], Compare(Normed(x, "encoder.final_layer_norm")).Encode(Sentence));

        double[][] Normed(double[][] rows, string name) => Formulas.RmsNorm(rows, tensors[name + ".weight"], 1e-3);
    }

    /// <summary>DeBERTa adds how well contents fit distances and how well distances fit contents. The text is long enough for distances that share a group.</summary>
    [Fact]
    public void DebertaMatchesTheFormulas() {
        Tensor.Seed(18);
        const int Buckets = 8, Farthest = 12, Head = Size / Heads;
        Add("deberta.embeddings.word_embeddings.weight", Vocabulary.Length, Size);
        Norm("deberta.embeddings.LayerNorm");
        Add("deberta.encoder.rel_embeddings.weight", 2 * Buckets, Size);
        Norm("deberta.encoder.LayerNorm");
        AddDense("pooler.dense", Size, Size);
        AddDense("classifier", 3, Size);
        string[] Names(int layer) => [.. NamesOf("roberta", layer).Select(name => name.Replace("roberta.", "deberta.").Replace(".query", ".query_proj").Replace(".key", ".key_proj").Replace(".value", ".value_proj"))];
        for (int layer = 0; layer < Layers; layer++) {
            foreach ((int i, string name) in Names(layer).Index()) {
                if (i >= 6) {
                    Norm(name);
                } else {
                    AddDense(name, i is 4 ? Hidden : Size, i is 5 ? Hidden : Size);
                }
            }
        }
        Dictionary<string, object> config = new() {
            ["model_type"] = "deberta-v2", ["hidden_size"] = Size, ["num_attention_heads"] = Heads, ["num_hidden_layers"] = Layers, ["intermediate_size"] = Hidden, ["max_position_embeddings"] = Positions, ["vocab_size"] = Vocabulary.Length, ["layer_norm_eps"] = 1e-3,
            ["hidden_act"] = "gelu", ["type_vocab_size"] = 0, ["pad_token_id"] = 1, ["relative_attention"] = true, ["position_buckets"] = Buckets, ["max_relative_positions"] = Farthest, ["norm_rel_ebd"] = "layer_norm", ["share_att_key"] = true,
            ["pos_att_type"] = "p2c|c2p", ["position_biased_input"] = false
        };
        WriteFiles(config, Around);

        double[][] table = Normed(Formulas.Rows(tensors["deberta.encoder.rel_embeddings.weight"], Enumerable.Range(0, 2 * Buckets)), "deberta.encoder.LayerNorm");
        double[][] x = Normed(Formulas.Rows(tensors["deberta.embeddings.word_embeddings.weight"], SentenceTokens), "deberta.embeddings.LayerNorm");
        double scale = 1 / Math.Sqrt(3 * Head);
        for (int layer = 0; layer < Layers; layer++) {
            string[] names = Names(layer);
            double[][] queries = Dense(x, names[0]), keys = Dense(x, names[1]), farQueries = Dense(table, names[0]), farKeys = Dense(table, names[1]);
            double Extra(int head, int query, int key) {
                int group = Formulas.DebertaGroup(query - key, Buckets, Farthest);
                return scale * Enumerable.Range(head * Head, Head).Sum(i => queries[query][i] * farKeys[group][i] + farQueries[group][i] * keys[key][i]);
            }
            x = Normed(Formulas.Add(x, Dense(Formulas.Attend(queries, keys, Dense(x, names[2]), Heads, Heads, (head, query, key) => Extra(head, query, key), scale: scale), names[3])), names[6]);
            x = Normed(Formulas.Add(x, Dense(Formulas.Map(Dense(x, names[4]), Formulas.Gelu), names[5])), names[7]);
        }
        Compare(x);
        CompareClasses(x);

        config["pos_att_type"] = new[] { "p2c", "c2p" };
        WriteFiles(config, Around);
        Compare(x);
        foreach ((string setting, object? value) in new (string, object?)[] { ("pos_att_type", "c2p"), ("share_att_key", false), ("position_biased_input", null), ("conv_kernel_size", 3), ("norm_rel_ebd", "none"), ("position_buckets", -1), ("relative_attention", false) }) {
            WriteFiles(config.Where(entry => entry.Key != setting).Append(KeyValuePair.Create(setting, value!)).ToDictionary(), Around);
            Assert.Contains(setting, Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);
        }

        double[][] Normed(double[][] rows, string name) => Formulas.LayerNorm(rows, tensors[name + ".weight"], tensors[name + ".bias"], 1e-3);
    }

    /// <summary>Nomic and GTE turn queries and keys and have gates, but keep the norms of BERT. GTE has offsets and GELU, and stretches its positions.</summary>
    [Theory]
    [InlineData("nomic_bert"), InlineData("gte")]
    public void TurnedBertsMatchTheFormulas(string type) {
        Tensor.Seed(19);
        bool isGte = type is "gte";
        const double Stretch = 1.5;
        Add("embeddings.word_embeddings.weight", Vocabulary.Length, Size);
        if (!isGte) {
            Add("embeddings.token_type_embeddings.weight", 2, Size);
        }
        string first = isGte ? "embeddings.LayerNorm" : "emb_ln";
        Norm(first);
        string[] Names(int layer) => [.. (isGte ? new[] { "attention.qkv_proj", "attention.o_proj", "mlp.up_gate_proj", "mlp.down_proj", "attn_ln", "mlp_ln" } : ["attn.Wqkv", "attn.out_proj", "mlp.fc", "mlp.fc2", "norm1", "norm2"]).Select(name => $"encoder.layer{(isGte ? "" : "s")}.{layer}.{name}")];
        for (int layer = 0; layer < Layers; layer++) {
            string[] names = Names(layer);
            AddDense(names[0], 3 * Size, Size, isGte);
            AddDense(names[1], Size, Size, isGte);
            AddDense(names[2], 2 * Hidden, Size, false);                // the values that are multiplied, and then the gates
            AddDense(names[3], Size, Hidden, isGte);
            Norm(names[4]);
            Norm(names[5]);
        }
        double[][] x = Formulas.Rows(tensors["embeddings.word_embeddings.weight"], SentenceTokens);
        x = Normed(isGte ? x : Formulas.Add(x, Formulas.Rows(tensors["embeddings.token_type_embeddings.weight"], SentenceTokens.Select(_ => 0))), first);
        for (int layer = 0; layer < Layers; layer++) {
            string[] names = Names(layer);
            double[][] joined = Dense(x, names[0]), both;
            double[][] Part(double[][] rows, int from, int size) => [.. rows.Select(row => row[from..(from + size)])];
            x = Normed(Formulas.Add(x, Dense(Formulas.Attend(Part(joined, 0, Size), Part(joined, Size, Size), Part(joined, 2 * Size, Size), Heads, Heads, (_, _, _) => 0, 900, stretch: isGte ? Stretch : 1), names[1])), names[4]);
            both = Dense(x, names[2]);
            x = Normed(Formulas.Add(x, Dense(Formulas.Multiply(Part(both, 0, Hidden), Formulas.Map(Part(both, Hidden, Hidden), isGte ? Formulas.Gelu : Formulas.Silu)), names[3])), names[5]);
        }
        for (int layer = 0; layer < Layers && !isGte; layer++) {
            string name = Names(layer)[2];
            tensors[name + "11.weight"] = tensors[name + ".weight"].Slice(0, 0, Hidden);
            tensors[name + "12.weight"] = tensors[name + ".weight"].Slice(0, Hidden, 2 * Hidden);
            tensors.Remove(name + ".weight");
        }
        Dictionary<string, object> config = isGte ? new() {
            ["model_type"] = type, ["hidden_size"] = Size, ["num_attention_heads"] = Heads, ["num_hidden_layers"] = Layers, ["intermediate_size"] = Hidden, ["max_position_embeddings"] = Positions, ["layer_norm_eps"] = 1e-3, ["hidden_act"] = "gelu",
            ["type_vocab_size"] = 0, ["rope_parameters"] = new { rope_type = "linear", factor = Stretch, rope_theta = 900 }
        } : new() {
            ["model_type"] = type, ["n_embd"] = Size, ["n_head"] = Heads, ["n_layer"] = Layers, ["n_inner"] = Hidden, ["n_positions"] = Positions, ["layer_norm_epsilon"] = 1e-3, ["activation_function"] = "swiglu", ["type_vocab_size"] = 2, ["rotary_emb_base"] = 900,
            ["rotary_scaling_factor"] = null!
        };
        config["vocab_size"] = Vocabulary.Length;
        config["pad_token_id"] = 1;
        WriteFiles(config, Around);
        Compare(x);
        config[isGte ? "rope_parameters" : "qkv_proj_bias"] = isGte ? new { rope_type = "yarn" } : true;
        WriteFiles(config, Around);
        Assert.Contains(isGte ? "yarn" : "qkv_proj_bias", Assert.Throws<NotSupportedException>(() => TextEncoder.Load(folder)).Message);

        double[][] Normed(double[][] rows, string name) => Formulas.LayerNorm(rows, tensors[name + ".weight"], tensors[name + ".bias"], 1e-3);
    }

    /// <summary>ModernBERT joins several weights in one, and most of its layers see only near tokens and turn them with another base.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void ModernBertMatchesTheFormulas(bool isNewer) {
        Tensor.Seed(8);
        const int Near = 6;
        Add("model.embeddings.tok_embeddings.weight", Vocabulary.Length, Size);
        Norm("model.embeddings.norm", hasShift: false);
        Norm("model.final_norm", hasShift: false);
        Add("head.dense.weight", Size, Size);
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            Add(start + "attn.Wqkv.weight", 3 * Size, Size);
            Add(start + "attn.Wo.weight", Size, Size);
            Add(start + "mlp.Wi.weight", 2 * Hidden, Size);
            Add(start + "mlp.Wo.weight", Size, Hidden);
            Norm(start + "mlp_norm", hasShift: false);
            if (layer > 0) {
                Norm(start + "attn_norm", hasShift: false);
            }
        }
        Dictionary<string, object> config = new() {
            ["model_type"] = "modernbert", ["hidden_size"] = Size, ["num_attention_heads"] = Heads, ["num_hidden_layers"] = Layers, ["intermediate_size"] = Hidden, ["max_position_embeddings"] = 40, ["vocab_size"] = Vocabulary.Length,
            ["norm_eps"] = 1e-3, ["hidden_activation"] = "gelu", ["pad_token_id"] = 1, ["local_attention"] = Near
        };
        if (isNewer) {
            config["layer_types"] = new[] { "full_attention", "sliding_attention", "sliding_attention", "full_attention" };
            config["rope_parameters"] = new { full_attention = new { rope_type = "yarn", rope_theta = 900, factor = 4.0, original_max_position_embeddings = 30, attention_factor = 1.5 }, sliding_attention = new { rope_type = "linear", rope_theta = 50, factor = 2.0 } };
        } else {
            config["global_attn_every_n_layers"] = 3;
            config["global_rope_theta"] = 900;
            config["local_rope_theta"] = 50;
        }
        WriteFiles(config, new { type = "BertProcessing", sep = new object[] { "</s>", 2 }, cls = new object[] { "<s>", 0 } });
        TextEncoder encoder = TextEncoder.Load(folder);
        SavedCopy.Check(folder);
        const string Text = "The dogs. a cat the rain the sun . . dogs a a";
        int[] tokens = encoder.Encode(Text);
        double[][] x = Normed(Formulas.Rows(tensors["model.embeddings.tok_embeddings.weight"], tokens), "model.embeddings.norm");
        for (int layer = 0; layer < Layers; layer++) {
            string start = $"model.layers.{layer}.";
            bool isWhole = layer is 0 or 3;
            double[][] normed = layer is 0 ? x : Normed(x, start + "attn_norm"), joined = Formulas.Dense(normed, tensors[start + "attn.Wqkv.weight"]);
            double[][] Part(double[][] rows, int from, int size) => [.. rows.Select(row => row[from..(from + size)])];
            x = Formulas.Add(x, Formulas.Dense(Formulas.Attend(Part(joined, 0, Size), Part(joined, Size, Size), Part(joined, 2 * Size, Size), Heads, Heads,
                                                               (_, query, key) => isWhole || Math.Abs(query - key) <= Near / 2 ? 0 : null, isWhole ? 900 : 50, stretch: isNewer && !isWhole ? 2 : 1,
                                                               divisors: isNewer && isWhole ? Formulas.YarnDivisors(Size / Heads, 900, 4, 30) : null, growth: isNewer && isWhole ? 1.5 : 1), tensors[start + "attn.Wo.weight"]));
            double[][] both = Formulas.Dense(Normed(x, start + "mlp_norm"), tensors[start + "mlp.Wi.weight"]);
            x = Formulas.Add(x, Formulas.Dense(Formulas.Multiply(Formulas.Map(Part(both, 0, Hidden), Formulas.Gelu), Part(both, Hidden, Hidden)), tensors[start + "mlp.Wo.weight"]));
        }
        x = Normed(x, "model.final_norm");
        double[] mean = [.. Enumerable.Range(0, Size).Select(i => x.Average(row => row[i]))];
        double length = Math.Sqrt(mean.Sum(value => value * value));
        Check.Close([.. mean.Select(value => (float) (value / length))], encoder.Embed([Text, Text + " the rain rain rain"]).Slice(0, 0, 1), 1e-4);
        CompareClasses(x, isMean: isNewer);
        if (isNewer) {
            // The recipe can also be chosen while loading.
            config["rope_parameters"] = new { full_attention = new { rope_theta = 900 }, sliding_attention = new { rope_type = "linear", rope_theta = 50, factor = 2.0 } };
            WriteFiles(config, new { type = "BertProcessing", sep = new object[] { "</s>", 2 }, cls = new object[] { "<s>", 0 } });
            TextEncoder stretched = TextEncoder.Load(folder, scaling: new YarnScaling(4) { OriginalLength = 30, SizeFactor = 1.5f });
            Assert.Equal(120, stretched.MaxLength);
            Assert.Equal(encoder.Embed([Text]).ToArray(), stretched.Embed([Text]).ToArray());
            Assert.NotEqual(encoder.Embed([Text]).ToArray(), TextEncoder.Load(folder).Embed([Text]).ToArray());
        }

        double[][] Normed(double[][] rows, string name) => Formulas.LayerNorm(rows, tensors[name + ".weight"], null, 1e-3);
    }
}
