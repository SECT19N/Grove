using System.Reflection;
using System.Text.RegularExpressions;
using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;
using Module = Grove.Nn.Module;

namespace Grove.Models.Tests;

/// <summary>Tests for saving a model with its structure, and for training in one line.</summary>
public class ModelFileTests {
    static readonly Tensor Graph = Check.Of([0, 1, 0, 1, 0, 1, 0, 1, 0], 3, 3);
    static readonly TransformerOptions Small = new() { Features = 8, Heads = 2, Layers = 2, MaxLength = 6, Dropout = 0.1f, HiddenSize = 12 };
    static readonly int[] Image = [2, 4, 8, 8], Table = [2, 4], Sequence = [2, 5, 4], Tokens = [2, 6];

    /// <summary>One or more examples of every module in Grove, with the shape of its input.</summary>
    static readonly (Module Module, int[] Shape)[] Examples = [
        (new Dense(3, Activations.GeluTanh, false), Table), (new Dense(2), Table), (new Embedding(10, 3), Tokens), (new Flatten(), Image), (new Sequential(new Dense(3), new Relu(), new Dense(2)), Table),
        (Sequential.Named(("body", new Dense(3)), ("head", new Dense(2))), Table), (new Residual(new Dense(4)), Table), (new Concatenate(1, new Dense(2), new Dense(3)), Table), (new Concatenate(new Dense(2), new Dense(3)), Table),
        (new Repeat(2, () => new Dense(4)), Table), (new Identity(), Table), (new Reshape(2, 2), Table), (new Permute(0, 2, 1), Sequence), (new Bilinear(3), Table), (new Maxout(2, 3), Table),
        (new MixtureOfExperts(3, 2, () => new FeedForward(4)), Sequence), (new GraphConv(4, Graph), [3, 2]), (new GraphAttention(4, Graph), [3, 2]), (new WeightNorm(new Dense(3)), Table), (new SpectralNorm(new Dense(3), 5), Table),
        (new Mamba(4, 3, 2, 1), Sequence), (new NormalizeChannels([0.1f, 0.2f, 0.3f, 0.4f], [1, 2, 3, 4]), Image),
        (new Conv1D(3, 3, 2, 1), Sequence), (new Conv2D(4, 3, 2, 1, 2, 2, false), Image), (new Conv3D(2, 2), [1, 2, 3, 3, 3]), (new ConvTranspose1D(3, 3, 2, 1), Sequence), (new ConvTranspose2D(4, 2, 2), Image), (new ConvTranspose3D(2, 2), [1, 2, 3, 3, 3]),
        (new MaxPool1D(2), Sequence), (new MaxPool2D(3, 2, 1), Image), (new MaxPool3D(2), [1, 2, 4, 4, 4]), (new AvgPool1D(2, 1), Sequence), (new AvgPool2D(2), Image), (new AvgPool3D(2), [1, 2, 4, 4, 4]),
        (new GlobalAvgPool(), Image), (new GlobalMaxPool(), Image), (new Upsample(2, true), Image), (new AdaptiveAvgPool(3, 2), Image), (new AdaptiveMaxPool(3, 2), Image), (new Pad(2, PadMode.Reflect), Image), (new PixelShuffle(2), Image),
        (new DepthwiseSeparableConv(5, 3, 2, 1), Image), (new SqueezeExcite(2), Image), (new ResidualBlock(6, 2), Image),
        (new BottleneckBlock(3, 2, 2), Image), (new InvertedResidual(4, 8, 5, 1, 2, Activations.HardSwish, Activations.Relu, Activations.HardSigmoid), Image), (new InvertedResidual(6, 4, 3, 2), Image),
        (new ConvNextBlock(3, 2, 0.5f, 0.1f), Image), (new ChannelNorm(1e-3f), Image), (new ClassToken(), Sequence), (new TakeToken(2), Sequence),
        (new BatchNorm(0.2f, 1e-3f), Image), (new GroupNorm(2), Image), (new InstanceNorm(1e-3f), Image), (new LayerNorm(1e-2f), Table), (new RmsNorm(1e-2f), Table),
        (new Dropout(0.3f), Table), (new AlphaDropout(0.3f), Table), (new SpatialDropout(0.3f), Image), (new DropPath(0.3f), Table), (new GaussianDropout(0.3f), Table), (new GaussianNoise(0.3f), Table),
        (new Rnn(3, 2), Sequence), (new Lstm(3, 1, true), Sequence), (new Gru(3, 2, true), Sequence),
        (new MultiHeadAttention(4, 2, true, 1, true, true), Sequence), (new AttentionPooling(4, 2, 6, Activations.Relu, 1e-3f), Sequence), (new FeedForward(4, 6, Activations.Silu), Sequence), (new SwiGlu(4), Sequence), (new SwiGlu(4, 5), Sequence),
        (new TransformerEncoderLayer(4, 2, 6, 0.1f, true, false, true, 1, true, Activations.Relu, 1e-3f), Sequence), (new TransformerDecoderLayer(4, 2, 6, 0.1f), Sequence), (new TransformerDecoderLayer(4, 2, attentionBias: true), Sequence),
        (new PositionalEmbedding(7), Sequence), (new SinusoidalEncoding(), Sequence), (new PatchEmbedding(4, 5), Image),
        (new Relu(), Table), (new Gelu(), Table), (new Silu(), Table), (new Sigmoid(), Table), (new Tanh(), Table), (new Selu(), Table), (new Relu6(), Table), (new Softplus(), Table), (new Mish(), Table), (new HardSwish(), Table),
        (new HardTanh(), Table), (new HardSigmoid(), Table), (new Softsign(), Table), (new Swish(), Table), (new Celu(0.5f), Table), (new Elu(0.5f), Table), (new LeakyRelu(0.2f), Table), (new PRelu(4, 0.1f), Table), (new Glu(1), Table),
        (new Softmax(0), Table), (new LogSoftmax(1), Table), (new GumbelSoftmax(0.5f, true), Table),
        (Networks.Mlp([5, 4], 3, () => new Gelu(), 0.2f, true), Table), (Networks.LeNet(3), [2, 1, 28, 28]), (Networks.Cnn(3, [4, 8]), Image), (Networks.ResNet(3, [1, 1], 4), Image), (new UNet(3, 4, 2), Image), (new UNet(3, 8, 1, groupNorm: true), Image), (UNet.On(new Sequential(new Conv2D(4, 3, 2, 1), new ResidualBlock(6, 2)), 3), Image),
        (new Gpt(10, new TransformerOptions { Features = 8, Heads = 2, Layers = 1, RotaryBase = 500, NormEpsilon = 0.1f, QueryBias = true, SeparateOutput = true }, modern: true), Tokens),
        (new Gpt(10, new TransformerOptions { Features = 8, Heads = 2, Layers = 1, HeadSize = 6, QueryNorms = true, RotaryScaling = new Llama3Scaling(8) { OriginalLength = 40 } }, modern: true), Tokens),
        (new MultiHeadAttention(4, 2, rotary: true, rotaryScaling: new LinearScaling(2), headSize: 6, queryNormEpsilon: 1e-3f, queryGrowth: new QueryGrowth(0.5f, 1)), Sequence),
        (new Gpt(10, Small with { Layers = 2, RotaryScaling = new YarnScaling(4) { OriginalLength = 3, SizeFactor = 1.3f, WholePairs = false }, LayerAttentions = [new LayerAttention(), new LayerAttention(2, 50) { RotaryScaling = new DynamicScaling(2) { OriginalLength = 2, Step = 3 } }],
            Details = new LayerDetails { QueryGrowth = new QueryGrowth(0.5f, 2) } }, modern: true), Tokens),
        (new Gpt(10, Small with { RotaryScaling = new ProportionalScaling(0.5f) { Factor = 2 } }, modern: true), Tokens),
        (new Gpt(10, Small with { Layers = 3, DistinctLayers = 1 }), Tokens),
        (new Gpt(10, Small with { ScoreLimit = 2, RotaryScaling = new LongRopeScaling([1], [3]) { OriginalLength = 2, SizeFactor = 1.2f },
            Details = new LayerDetails { ScoreLimit = 0.5f, RotarySize = 2, Experts = new LayerExperts(4, 2, SharesAddToOne: false) } }, modern: true), Tokens),
        (new PictureReader(new SiglipOptions { Features = 8, Heads = 2, Layers = 1, HiddenSize = 12, ImageSize = 8, PatchSize = 2 }, tokens: 4, features: 6), [2, 3, 8, 8]),
        (new Gpt(10, Small with { Layers = 2, Details = new LayerDetails { Placement = NormPlacement.Around, AttentionScale = 0.3f, OutputFactor = 0.5f, JointQueryNorms = true }, QueryNorms = true, TokenFactor = 2, ScoreFactor = 0.5f,
            Activation = FeedForwardActivation.GeluTanh, LayerAttentions = [new LayerAttention(2, 50), new LayerAttention(Rotary: false)] }, modern: true), Tokens),
        (new Bert(10, Small with { Rotary = true, Segments = 0, Activation = FeedForwardActivation.Gelu, Details = new LayerDetails { Norm = NormKind.LayerWithoutShift, Window = 2 } }), Tokens),
        (new Bert(10, Small with { NormsLast = true, Segments = 1, DistanceGroups = 32 }), Tokens),
        (new Bert(10, Small with { TokenSize = 5, DistanceVectors = 16, FarthestDistance = 9, Positions = PositionKind.None, NormsLast = true }), Tokens),
        (new Bert(10, Small with { Positions = PositionKind.Rotary, Gated = true, NormsLast = true, AttentionBias = false, HeadSize = 6, Details = new LayerDetails { Norm = NormKind.Layer, FeedForwardBias = true } }), Tokens),
        (new Bert(10, Small with { Positions = PositionKind.None, TokenNorm = true, DistanceGroups = 8, FarthestDistance = 5, Activation = FeedForwardActivation.Relu, Details = new LayerDetails { Norm = NormKind.Rms, FeedForwardBias = false } }), Tokens),
        (new Gpt(10, Small with { BothDirections = true }, modern: true, paddingId: 5), Tokens), (new TextClassifier(new Gpt(10, Small, modern: true, paddingId: 5), 3), Tokens),
        (new FeedForward(4, 6, useBias: false), Sequence), (new SwiGlu(4, 5, outputBias: true), Sequence),
        (new Whisper(9, Small, Small with { MaxLength = 5 }), [2, 3, 8]), (new SpeechReader(5, 8), [2, 7, 6]), (Networks.AudioCnn(3, [4, 8]), [2, 1, 8, 12]),
        (new Detector(new Sequential(new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1)), 2, 8), [2, 3, 16, 16]),
        (new Autoencoder(new Dense(2), new Dense(4)), Table), (new Vae(new Dense(4), new Dense(4), 2), Table), (new Gpt(10, Small, true, 1), Tokens), (new Gpt(10, Small), Tokens), (new Bert(10, Small, 1), Tokens), (new Bert(10, Small with { NormsLast = true, NormEpsilon = 0.1f }), Tokens),
        (new TextClassifier(new Bert(10, Small), 3, 0.2f), Tokens), (new VisionTransformer(3, 4, Small), Image), (new LoraLayer(new Dense(3), 2, 4), Table),
        (new QuantizationAware(new Dense(3), 6), Table), (new QuantizationAware(new Dense(3), NumberType.Ternary), Table)
    ];

    static T WithFile<T>(Func<string, T> use) {
        string path = Path.GetTempFileName();
        try {
            return use(path);
        } finally {
            File.Delete(path);
        }
    }

    static Module Reload(Module model) => WithFile(path => {
        ModelFile.Save(path, model);
        return ModelFile.Load(path);
    });

    /// <summary>Every module gives the same output after it was saved and loaded without any code.</summary>
    [Fact]
    public void EveryModuleComesBack() {
        List<string> problems = [];
        foreach ((Module module, int[] shape) in Examples) {
            Tensor.Seed(1);
            Tensor input = shape == Tokens ? Check.Of([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8], shape) : Tensor.Rand(shape);
            try {
                module.Build(input);
                module.SetTraining(false);
                Module loaded = Reload(module);
                Tensor.Seed(2);
                float[] expected = module.Forward(input).ToArray();
                Tensor.Seed(2);
                if (loaded.GetType() != module.GetType() || !expected.SequenceEqual(loaded.Forward(input).ToArray())) {
                    problems.Add($"{module.GetType().Name}: other output");
                }
            } catch (Exception error) when (error is not OutOfMemoryException) {
                problems.Add($"{module.GetType().Name}: {error.Message}");
            }
        }
        Assert.True(problems.Count is 0, string.Join("\n", problems));
    }

    /// <summary>A new layer must be added to the list above. The others need special inputs or cannot be saved.</summary>
    [Fact]
    public void NoModuleIsForgotten() {
        Type[] special = [typeof(Lambda), typeof(Siglip), typeof(Seq2Seq), typeof(Gan), typeof(TimeConditioned), typeof(MaskDetector), typeof(ClassConditioned)];
        IEnumerable<string> all = ((Assembly[]) [typeof(Module).Assembly, typeof(Networks).Assembly, typeof(Trainer).Assembly]).SelectMany(assembly => assembly.GetExportedTypes())
            .Where(type => type.IsSubclassOf(typeof(Module)) && !type.IsAbstract).Except(special).Select(type => type.Name);
        Assert.Empty(all.Except(Examples.Select(example => example.Module.GetType().Name)));
    }

    /// <summary>A detector with masks finds the same after loading.</summary>
    [Fact]
    public void KeepsDetectorsWithMasks() {
        Tensor.Seed(1);
        MaskDetector model = new(new Detector(new Sequential(new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1), new Conv2D(4, 3, 2, 1)), 2, 8), 6, 16);
        Dictionary<string, Tensor> photo = new() { [MaskDetector.Image] = Tensor.Rand(1, 3, 16, 16) };
        model.Build(photo);
        model.SetTraining(false);
        MaskDetector loaded = Assert.IsType<MaskDetector>(Reload(model));
        foreach ((string name, Tensor expected) in model.Forward(photo)) {
            Assert.Equal(expected.ToArray(), loaded.Forward(photo)[name].ToArray());
        }
    }

    /// <summary>A model that takes wishes draws the same after loading.</summary>
    [Fact]
    public void KeepsModelsWithWishes() {
        Tensor.Seed(1);
        ClassConditioned model = new(new TimeConditioned(new UNet(1, filters: 4, depth: 1, groupNorm: true), 4), 3, 6);
        model.Build(Tensor.Zeros(1, 1, 8, 8));
        ClassConditioned loaded = Assert.IsType<ClassConditioned>(Reload(model));
        float[] Drawn(ClassConditioned own) {
            Tensor.Seed(2);
            return new Diffusion(own.Forward, 10).Sample([3, 1, 8, 8], wish: Tensor.FromArray([0, 1, 2], 3), strength: 2).ToArray();
        }
        Assert.Equal(Drawn(model), Drawn(loaded));
    }

    /// <summary>Models with named inputs, notes, and smaller number types.</summary>
    [Fact]
    public void KeepsNamesNotesAndTypes() {
        Siglip model = new(new SiglipOptions { Features = 8, Heads = 2, Layers = 1, HiddenSize = 12, ImageSize = 8, PatchSize = 4, VocabularySize = 20, TextLength = 5 });
        model.Build();
        model.Quantize(name => name.StartsWith("vision.", StringComparison.Ordinal) ? NumberType.Float16 : NumberType.Int8);
        SavedModel saved = WithFile(path => {
            ModelFile.Save(path, model, new Dictionary<string, string> { ["classes"] = "cat,dog" });
            return ModelFile.Open(path);
        });
        Assert.Equal("cat,dog", saved.Notes.Single(entry => entry.Key is "classes").Value);
        Assert.Single(saved.Notes);
        Dictionary<string, Tensor> inputs = new() { ["images"] = Tensor.Rand(3, 3, 8, 8), ["texts"] = Tensor.Ones(2, 5) };
        Assert.Equal(model.Forward(inputs)["scores"].ToArray(), Assert.IsType<Siglip>(saved.Model).Forward(inputs)["scores"].ToArray());
        Assert.Equal(model.ByteCount(), saved.Model.ByteCount());
    }

    /// <summary>A layer that keeps its settings in the usual way.</summary>
    public sealed class OwnLayer(int units, float factor) : Module {
        readonly Dense dense = new(units);

        /// <inheritdoc/>
        protected override Tensor Run(Tensor input) {
            if (Children.Count is 0) {
                AddChild(dense, "dense");
            }
            return factor * dense.Forward(input) + units;
        }
    }

    /// <summary>A layer that loses its settings.</summary>
    public sealed class Forgetful : Module {
        /// <summary>Creates the layer.</summary>
        /// <param name="units">Not kept.</param>
        public Forgetful(int units) => AddChild(new Dense(units), "dense");

        /// <inheritdoc/>
        protected override Tensor Run(Tensor input) => Children[0].Value.Forward(input);
    }

    /// <summary>Own layers work, a layer used twice stays one layer, and what cannot be saved says why.</summary>
    [Fact]
    public void OwnLayersAndClearErrors() {
        Dense shared = new(4);
        Sequential model = new(shared, new OwnLayer(4, 0.5f), shared);
        Tensor input = Tensor.Rand(2, 4);
        float[] expected = model.Forward(input).ToArray();
        Module loaded = Reload(model);
        Assert.Equal(expected, loaded.Forward(input).ToArray());
        Assert.Equal(model.Parameters().Count(), loaded.Parameters().Count());

        string Problem(Module broken) {
            broken.Build(input);
            return Assert.Throws<NotSupportedException>(() => Reload(broken)).Message;
        }
        Assert.Contains("Remember(new { units })", Problem(new Forgetful(3)));
        Assert.Contains("Lambda", Problem(new Lambda(tensor => tensor)));
        Assert.Contains("activation", Problem(new Dense(3, tensor => tensor * 2f)));
        Assert.Throws<InvalidOperationException>(() => Reload(new Dense(3)));
        WithFile(path => {
            Checkpoint.Save(path, model);
            return Assert.Throws<InvalidDataException>(() => ModelFile.Load(path));
        });
    }

    /// <summary>Files from before a setting was added still open, and the setting has its usual value.</summary>
    [Fact]
    public void OpensOlderFiles() => WithFile(path => {
        Sequential model = new(new TransformerEncoderLayer(4, 2, 6, rotary: true));
        Tensor input = Tensor.Rand(2, 5, 4);
        float[] expected = model.Forward(input).ToArray();
        ModelFile.Save(path, model);
        (Dictionary<string, Tensor> tensors, Dictionary<string, string> texts) = Safetensors.Load(path);
        string older = Regex.Replace(texts["structure"], ",\"(rotaryScaling|headSize|queryNorms|normsLast)\":(null|false)", "");
        Assert.DoesNotContain("headSize", older);
        Safetensors.Save(path, tensors, new Dictionary<string, string>(texts) { ["structure"] = older });
        Assert.Equal(expected, ModelFile.Load(path).Forward(input).ToArray());
        return 0;
    });

    /// <summary>In older files, all recipes for long texts were one type. They turn into the recipe that calculates the same. A file can only name recipes.</summary>
    [Fact]
    public void OpensOlderRecipes() {
        (RotaryScaling Recipe, string Older)[] recipes = [
            (new LinearScaling(2), "{\"Factor\":2,\"LowFactor\":null,\"HighFactor\":4,\"OriginalLength\":8192,\"ShortDivisors\":null,\"LongDivisors\":null,\"SizeFactor\":1}"),
            (new Llama3Scaling(8) { LowFactor = 0.01f, HighFactor = 0.5f, OriginalLength = 40 }, "{\"Factor\":8,\"LowFactor\":0.01,\"HighFactor\":0.5,\"OriginalLength\":40,\"ShortDivisors\":null,\"LongDivisors\":null,\"SizeFactor\":1}"),
            (new LongRopeScaling([1, 2], [3, 5]) { OriginalLength = 4, SizeFactor = 1.2f }, "{\"Factor\":1,\"LowFactor\":null,\"HighFactor\":4,\"OriginalLength\":4,\"ShortDivisors\":[1,2],\"LongDivisors\":[3,5],\"SizeFactor\":1.2}")
        ];
        foreach ((RotaryScaling recipe, string older) in recipes) {
            WithFile(path => {
                Gpt model = new(10, Small with { RotaryScaling = recipe }, modern: true);
                Tensor input = Check.Of([3, 1, 4, 1, 5, 9], 1, 6);
                model.SetTraining(false);
                float[] expected = model.Forward(input).ToArray();
                ModelFile.Save(path, model);
                (Dictionary<string, Tensor> tensors, Dictionary<string, string> texts) = Safetensors.Load(path);
                string now = Regex.Match(texts["structure"], "\"RotaryScaling\":(\\{[^}]*\\})").Groups[1].Value;
                Assert.StartsWith($"{{\"type\":\"Grove.Nn.{recipe.GetType().Name}, Grove.Nn\"", now);
                Safetensors.Save(path, tensors, new Dictionary<string, string>(texts) { ["structure"] = texts["structure"].Replace(now, older) });
                Assert.Equal(expected, ModelFile.Load(path).Forward(input).ToArray());
                Safetensors.Save(path, tensors, new Dictionary<string, string>(texts) { ["structure"] = texts["structure"].Replace($"Grove.Nn.{recipe.GetType().Name}, Grove.Nn", "Grove.Nn.Dense, Grove.Nn") });
                Assert.Contains("There is no recipe", Assert.Throws<InvalidDataException>(() => ModelFile.Load(path)).Message);
                return 0;
            });
        }
    }

    /// <summary>A file can only make modules, nothing else.</summary>
    [Fact]
    public void RefusesOtherTypes() => WithFile(path => {
        Safetensors.Save(path, new Dictionary<string, Tensor>(), new Dictionary<string, string> { ["inputs"] = "{\"input\":[1,2]}", ["structure"] = "{\"id\":0,\"type\":\"System.Diagnostics.Process, System.Diagnostics.Process\",\"settings\":{}}" });
        Assert.Contains("There is no layer", Assert.Throws<InvalidDataException>(() => ModelFile.Load(path)).Message);
        return 0;
    });

    /// <summary>The short form trains, checks and predicts, and the same optimizer can be used again.</summary>
    [Fact]
    public void ShortFormLearns() {
        Tensor.Seed(1);
        TensorDataset points = SyntheticData.Blobs(new Random(1));
        Module model = Networks.Mlp([16], 3);
        AdamW optimizer = new(0.01f);
        List<EpochResult> history = model.Fit(points.Inputs, points.Targets, new CrossEntropyLoss(), epochs: 5, validationShare: 0.2, optimizer: optimizer, quiet: true);
        Assert.Equal(5, history.Count);
        Assert.True(history[^1].Metrics["accuracy"] > 0.9);
        Assert.Equal(0.01f, optimizer.LearningRate);
        Assert.True(model.Evaluate(points, new CrossEntropyLoss()).Metrics["accuracy"] > 0.9);
        Assert.Equal([points.Count, 3], model.Predict(points.Inputs).Shape);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Fit(points.Inputs, points.Targets, new CrossEntropyLoss(), validationShare: 1));
    }
}
