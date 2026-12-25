using Grove.IO;
using Grove.Nn;

namespace Grove.Models.Tests;

/// <summary>Tests for the image and text model. None of them needs a download.</summary>
public class SiglipTests {
    static readonly SiglipOptions Tiny = new() { Features = 8, Heads = 2, Layers = 2, HiddenSize = 12, ImageSize = 8, PatchSize = 4, VocabularySize = 20, TextLength = 5 };

    /// <summary>Tensors with the published names and shapes, but tiny.</summary>
    static Dictionary<string, Tensor> TinyWeights() {
        Dictionary<string, Tensor> tensors = new() { ["logit_scale"] = Tensor.Full(1.5f, 1), ["logit_bias"] = Tensor.Full(-2, 1) };
        void Layer(string name, int outputs, params int[] inputs) {
            tensors[name + ".weight"] = Tensor.Randn([outputs, .. inputs]);
            tensors[name + ".bias"] = Tensor.Randn(outputs);
        }
        void Vector(string name) {
            tensors[name + ".weight"] = Tensor.Rand(8) + 0.5f;
            tensors[name + ".bias"] = Tensor.Randn(8);
        }
        foreach (string part in new[] { "vision_model", "text_model" }) {
            for (int i = 0; i < Tiny.Layers; i++) {
                string layer = $"{part}.encoder.layers.{i}.";
                Vector(layer + "layer_norm1");
                Vector(layer + "layer_norm2");
                foreach (string projection in new[] { "q_proj", "k_proj", "v_proj", "out_proj" }) {
                    Layer(layer + "self_attn." + projection, 8, 8);
                }
                Layer(layer + "mlp.fc1", 12, 8);
                Layer(layer + "mlp.fc2", 8, 12);
            }
        }
        Layer("vision_model.embeddings.patch_embedding", 8, 3, 4, 4);
        tensors["vision_model.embeddings.position_embedding.weight"] = Tensor.Randn(4, 8);
        Vector("vision_model.post_layernorm");
        tensors["vision_model.head.probe"] = Tensor.Randn(1, 1, 8);
        Layer("vision_model.head.attention.in_proj", 24, 8);
        tensors["vision_model.head.attention.in_proj_weight"] = tensors["vision_model.head.attention.in_proj.weight"];
        tensors["vision_model.head.attention.in_proj_bias"] = tensors["vision_model.head.attention.in_proj.bias"];
        tensors.Remove("vision_model.head.attention.in_proj.weight");
        tensors.Remove("vision_model.head.attention.in_proj.bias");
        Layer("vision_model.head.attention.out_proj", 8, 8);
        Vector("vision_model.head.layernorm");
        Layer("vision_model.head.mlp.fc1", 12, 8);
        Layer("vision_model.head.mlp.fc2", 8, 12);
        tensors["text_model.embeddings.token_embedding.weight"] = Tensor.Randn(20, 8);
        tensors["text_model.embeddings.position_embedding.weight"] = Tensor.Randn(5, 8);
        Vector("text_model.final_layer_norm");
        Layer("text_model.head", 8, 8);
        return tensors;
    }

    static Siglip Load(Dictionary<string, Tensor> tensors) {
        string path = Path.GetTempFileName();
        try {
            Safetensors.Save(path, tensors);
            return Siglip.Load(path, Tiny);
        } finally {
            File.Delete(path);
        }
    }

    /// <summary>The published calculation, written out by hand with the names of the file.</summary>
    sealed class Reference(Dictionary<string, Tensor> file) {
        Tensor Linear(string name, Tensor input) => input.MatMul(file[name + ".weight"].T) + file[name + ".bias"];

        Tensor Norm(string name, Tensor input) {
            Tensor centered = input - input.Mean(-1, keepDim: true);
            return centered / (centered.Square().Mean(-1, keepDim: true) + 1e-6f).Sqrt() * file[name + ".weight"] + file[name + ".bias"];
        }

        Tensor Mlp(string name, Tensor input) => Linear(name + ".fc2", Activations.GeluTanh(Linear(name + ".fc1", input)));

        static Tensor Attend(Tensor queries, Tensor keys, Tensor values) {
            Tensor[] heads = [.. Enumerable.Range(0, 2).Select(head => {
                Tensor Part(Tensor all) => all.Slice(2, head * 4, head * 4 + 4);
                return Activations.Softmax(Part(queries).MatMul(Part(keys).T) / 2f, -1).MatMul(Part(values));
            })];
            return Tensor.Cat(2, heads);
        }

        Tensor Encode(string part, Tensor hidden) {
            for (int i = 0; i < 2; i++) {
                string layer = $"{part}.encoder.layers.{i}.";
                Tensor normed = Norm(layer + "layer_norm1", hidden);
                hidden = hidden + Linear(layer + "self_attn.out_proj", Attend(Linear(layer + "self_attn.q_proj", normed), Linear(layer + "self_attn.k_proj", normed), Linear(layer + "self_attn.v_proj", normed)));
                hidden = hidden + Mlp(layer + "mlp", Norm(layer + "layer_norm2", hidden));
            }
            return hidden;
        }

        static Tensor Unit(Tensor vectors) => vectors / vectors.Square().Sum(-1, keepDim: true).Sqrt();

        public Tensor Images(Tensor images) {
            const string Head = "vision_model.head.";
            Tensor patches = Convolution.Conv((images - 0.5f) / 0.5f, file["vision_model.embeddings.patch_embedding.weight"], file["vision_model.embeddings.patch_embedding.bias"], stride: 4);
            Tensor hidden = patches.Reshape(images.Size(0), 8, 4).T + file["vision_model.embeddings.position_embedding.weight"];
            hidden = Norm("vision_model.post_layernorm", Encode("vision_model", hidden));
            Tensor weights = file[Head + "attention.in_proj_weight"], bias = file[Head + "attention.in_proj_bias"];
            Tensor Project(int part, Tensor input) => input.MatMul(weights.Slice(0, part * 8, part * 8 + 8).T) + bias.Slice(0, part * 8, part * 8 + 8);
            Tensor probe = file[Head + "probe"].Expand(images.Size(0), 1, 8);
            Tensor seen = Linear(Head + "attention.out_proj", Attend(Project(0, probe), Project(1, hidden), Project(2, hidden)));
            return Unit((seen + Mlp(Head + "mlp", Norm(Head + "layernorm", seen))).Reshape(-1, 8));
        }

        public Tensor Texts(int[][] texts) {
            Tensor table = file["text_model.embeddings.token_embedding.weight"];
            Tensor hidden = Tensor.Cat(0, [.. texts.Select(text => Tensor.Cat(0, [.. text.Select(id => table.Slice(0, id, id + 1))]).Unsqueeze(0))]);
            hidden = Norm("text_model.final_layer_norm", Encode("text_model", hidden + file["text_model.embeddings.position_embedding.weight"]));
            return Unit(Linear("text_model.head", hidden.Slice(1, 4, 5)).Reshape(-1, 8));
        }
    }

    /// <summary>A file with the published names gives the same scores as the published calculation. Square weights that were not turned would show up here.</summary>
    [Fact]
    public void MatchesThePublishedCalculation() {
        Tensor.Seed(5);
        Dictionary<string, Tensor> file = TinyWeights();
        Siglip model = Load(file);
        Tensor images = Tensor.Rand(3, 3, 8, 8);
        int[][] texts = [[4, 9, 1, 0, 0], [7, 1, 0, 0, 0]];
        Reference reference = new(file);
        Tensor imageVectors = reference.Images(images), textVectors = reference.Texts(texts);
        IReadOnlyDictionary<string, Tensor> outputs = model.Forward(new Dictionary<string, Tensor> { ["images"] = images, ["texts"] = Tensor.FromArray([.. texts.SelectMany(text => text).Select(id => (float) id)], 2, 5) });
        Check.Close([.. imageVectors.ToArray()], outputs["images"].ToArray(), 1e-5);
        Check.Close([.. textVectors.ToArray()], outputs["texts"].ToArray(), 1e-5);
        Check.Close([.. (imageVectors.MatMul(textVectors.T) * MathF.Exp(1.5f) - 2f).ToArray()], outputs["scores"].ToArray(), 1e-4);
    }

    /// <summary>The two parts can have different number types, and a checkpoint keeps them.</summary>
    [Fact]
    public void PartsCanHaveDifferentTypes() {
        Tensor.Seed(6);
        Siglip model = Load(TinyWeights()), again = new(Tiny);
        Tensor images = Tensor.Rand(2, 3, 8, 8), texts = Check.Of([4, 9, 1, 0, 0, 7, 1, 0, 0, 0], 2, 5);
        float[] before = model.Compare(model.EmbedImages(images), model.EmbedTexts(texts)).ToArray();
        long size = model.ByteCount();
        model.Quantize(name => name.StartsWith("vision.", StringComparison.Ordinal) ? NumberType.Float16 : NumberType.Int8);
        Assert.All(model.NamedParameters().Where(entry => entry.Value.Packed is not null), entry => Assert.Equal(entry.Name.StartsWith("vision.", StringComparison.Ordinal) ? NumberType.Float16 : NumberType.Int8, entry.Value.Packed!.Type));
        Assert.True(model.ByteCount() < 0.65 * size);
        float[] after = model.Compare(model.EmbedImages(images), model.EmbedTexts(texts)).ToArray();
        Assert.All(before.Zip(after), pair => Assert.Equal(pair.First, pair.Second, 0.5f));
        string path = Path.GetTempFileName();
        try {
            Checkpoint.Save(path, model);
            again.Build();
            Checkpoint.Load(path, again);
        } finally {
            File.Delete(path);
        }
        Assert.Equal(after, again.Compare(again.EmbedImages(images), again.EmbedTexts(texts)).ToArray());
    }

    /// <summary>Wrong sizes would give silent nonsense, so they are refused.</summary>
    [Fact]
    public void RefusesWrongSizes() {
        Siglip model = new(Tiny);
        Assert.Contains("[images, 3, 8, 8]", Assert.Throws<ArgumentException>(() => model.EmbedImages(Tensor.Zeros(1, 3, 12, 8))).Message);
        Assert.Contains("[texts, 5]", Assert.Throws<ArgumentException>(() => model.EmbedTexts(Tensor.Zeros(1, 3))).Message);
    }

    /// <summary>Matrices are turned only where Grove keeps them the other way round, and joined tensors need a fitting size.</summary>
    [Fact]
    public void TurnsAndSplitsForeignWeights() {
        Module model = Sequential.Named(("dense", new Dense(3)), ("gate", new SwiGlu(3, 5)));
        model.Build(Tensor.Zeros(1, 3));
        Dictionary<string, Tensor> file = new() { ["dense.weights"] = Tensor.Randn(3, 3), ["dense.bias"] = Tensor.Randn(3), ["gate.outputWeights"] = Tensor.Randn(3, 5), ["gate.both"] = Tensor.Randn(10, 3) };
        Dictionary<string, Tensor> split = WeightMap.Split(file, "both$", "inputWeights", "gateWeights");
        WeightMap.Load(split, model, name => name, outputsFirst: true);
        Dictionary<string, Tensor> loaded = model.NamedParameters().ToDictionary(entry => entry.Name, entry => entry.Value.Value);
        Assert.Equal(file["dense.weights"].ToArray(), loaded["dense.weights"].ToArray());
        Assert.Equal(file["gate.outputWeights"].T.ToArray(), loaded["gate.outputWeights"].ToArray());
        Assert.Equal(file["gate.both"].Slice(0, 5, 10).T.ToArray(), loaded["gate.gateWeights"].ToArray());
        Assert.Throws<InvalidDataException>(() => WeightMap.Split(file, "both$", "a", "b", "c"));
        Assert.Throws<InvalidDataException>(() => WeightMap.Load(split, model, name => name));
    }
}
