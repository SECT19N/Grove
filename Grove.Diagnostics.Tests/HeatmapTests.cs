using Grove.Metrics;
using Grove.Models;
using Grove.Nn;

namespace Grove.Diagnostics.Tests;

/// <summary>Tests for heatmaps. All models are tiny and untrained, or have weights set by hand.</summary>
public class HeatmapTests {
    static readonly TransformerOptions Small = new() { Features = 8, Heads = 2, Layers = 2, HiddenSize = 12, MaxLength = 6, Dropout = 0 };
    static readonly SiglipOptions TinySiglip = new() { Features = 8, Heads = 2, Layers = 2, HiddenSize = 12, ImageSize = 8, PatchSize = 4, VocabularySize = 20, TextLength = 5 };

    /// <summary>Built like VitTiny: a class token in front, and only this token is read.</summary>
    static Sequential ClassTokenVit() => Sequential.Named(
        ("stem", new Sequential(new PatchEmbedding(4, 8), new ClassToken(), new PositionalEmbedding(7))),
        ("stage1", new Sequential(new TransformerEncoderLayer(8, 2, 12), new TransformerEncoderLayer(8, 2, 12))),
        ("norm", new LayerNorm()), ("pool", new TakeToken()), ("head", new Dense(3)));

    static Sequential Backbone() => new(new Sequential(new Conv2D(8, 3, 2, 1), new BatchNorm(), new Relu()), new ResidualBlock(16, 2), new ResidualBlock(24, 2), new ResidualBlock(32, 2), new GlobalAvgPool());

    /// <summary>Class 0 counts bright pixels, and class 1 counts them against itself.</summary>
    static Sequential BrightnessModel() {
        Sequential model = new(new Conv2D(1, 3, padding: 1, useBias: false), new Relu(), new MaxPool2D(2), new GlobalAvgPool(), new Dense(2, useBias: false));
        model.Build(Tensor.Zeros(1, 1, 16, 16));
        Parameter[] weights = [.. model.Parameters()];
        weights[0].Value = Tensor.Ones(weights[0].Shape);
        weights[1].Value = Check.Of([1, -1], 2, 1);
        return model;
    }

    /// <summary>A dark image with a bright square of 4 by 4 pixels.</summary>
    static Tensor Spot(int top, int left) {
        float[] pixels = new float[16 * 16];
        for (int i = 0; i < 16; i++) {
            pixels[(top + i / 4) * 16 + left + i % 4] = 1;
        }
        return Tensor.FromArray(pixels, 1, 16, 16);
    }

    static void CheckUsable(Heatmap map, int height, int width) {
        Assert.Equal([height, width], map.Values.Shape);
        Assert.All(map.Values.ToArray(), value => Assert.True(float.IsFinite(value)));
    }

    /// <summary>All methods that explain a score find the only thing that matters, wherever it is.</summary>
    [Theory]
    [InlineData(2, 10)]
    [InlineData(10, 4)]
    public void FindsTheSpot(int top, int left) {
        Module model = BrightnessModel();
        Tensor image = Spot(top, left);
        foreach (Heatmap map in new[] { Heatmaps.GradCam(model, image), Heatmaps.IntegratedGradients(model, image, steps: 4), Heatmaps.Occlusion(model, image) }) {
            Assert.Equal(0, map.ClassId);
            Check.Close(model.Forward(image.Unsqueeze(0)).ToArray()[0], map.Score!.Value);
            int best = (int) map.Values.Reshape(-1).Argmax(0).Item();
            Assert.InRange(best / 16, top, top + 3);
            Assert.InRange(best % 16, left, left + 3);
            Assert.True(map.Values.Slice(0, top, top + 4).Slice(1, left, left + 4).Mean().Item() > 3 * map.Values.Mean().Item());
        }
        Assert.True(Heatmaps.Occlusion(model, image, classId: 1).Values.Min().Item() < 0);              // the spot speaks against class 1
        Assert.All(Heatmaps.GradCam(model, image, classId: 1).Values.ToArray(), value => Assert.Equal(0, value));
    }

    /// <summary>The parts of integrated gradients add up to the difference of the scores.</summary>
    [Fact]
    public void IntegratedGradientsAddUp() {
        Tensor.Seed(3);
        Module model = new Sequential(new Conv2D(4, 3, padding: 1), new Tanh(), new GlobalAvgPool(), new Dense(2));
        Tensor image = Tensor.Rand(2, 6, 5), baseline = Tensor.Full(0.5f, 2, 6, 5);
        Heatmap map = Heatmaps.IntegratedGradients(model, image, 1, steps: 40, baseline);
        float Score(Tensor input) => model.Forward(input.Unsqueeze(0)).ToArray()[1];
        Check.Close(Score(image) - Score(baseline), map.Values.Sum().Item(), 1e-3);
    }

    /// <summary>For a transformer, the map is the sum of features times mean slopes, placed in rows and columns.</summary>
    [Fact]
    public void GradCamOfClassToken() {
        Tensor.Seed(5);
        Sequential model = ClassTokenVit();
        Tensor image = Tensor.Rand(1, 3, 8, 12);
        Heatmap map = Heatmaps.GradCam(model, image, 2);
        CheckUsable(map, 8, 12);

        Sequential stage = (Sequential) model["stage1"];
        Tensor hidden = stage["0"].Forward(model["stem"].Forward(image)).TrackGradient();
        model["head"].Forward(model["pool"].Forward(model["norm"].Forward(stage["1"].Forward(hidden)))).Slice(1, 2, 3).Sum().Backward();
        float[] features = hidden.ToArray(), slopes = hidden.Grad!.ToArray(), expected = new float[6];
        for (int feature = 0; feature < 8; feature++) {
            float mean = Enumerable.Range(1, 6).Sum(token => slopes[token * 8 + feature]) / 6;
            for (int patch = 0; patch < 6; patch++) {
                expected[patch] += mean * features[(patch + 1) * 8 + feature];
            }
        }
        expected = Array.ConvertAll(expected, value => Math.Max(value, 0));
        Assert.Contains(expected, value => value > 0);
        Check.Close(Heatmaps.Resize(Check.Of(expected, 2, 3), 8, 12).ToArray(), map.Values);
        Check.Close(map.Values.ToArray(), Heatmaps.GradCam(model, image, 2, layer: "stage1.0").Values);
        Assert.Throws<InvalidOperationException>(() => Heatmaps.GradCam(model, image, 2, layer: "stage1"));     // after the last layer, only the class token matters
        Assert.Throws<ArgumentException>(() => Heatmaps.GradCam(model, image, 2, layer: "head"));
    }

    /// <summary>Rollout multiplies the attention of the layers, with half of each token kept by the shortcut.</summary>
    [Fact]
    public void RolloutByHand() {
        Tensor.Seed(6);
        Sequential model = ClassTokenVit();
        Tensor image = Tensor.Rand(1, 3, 8, 12);
        model.Build(image);
        List<float[]> layers = [];
        foreach ((_, Module layer) in ((Sequential) model["stage1"]).Children) {
            ((MultiHeadAttention) layer.Children.First(child => child.Name is "attention").Value).WatchWeights(weights => layers.Add(weights.ToArray()));
        }
        model.Forward(image);
        double Share(int layer, int to, int from) => ((layers[layer][to * 7 + from] + layers[layer][49 + to * 7 + from]) / 2 + (to == from ? 1 : 0)) / 2;
        float[] expected = [.. Enumerable.Range(1, 6).Select(patch => (float) Enumerable.Range(0, 7).Sum(token => Share(1, 0, token) * Share(0, token, patch)))];
        Heatmap map = Heatmaps.AttentionRollout(model, image);
        Check.Close(Heatmaps.Resize(Check.Of(expected, 2, 3), 8, 12).ToArray(), map.Values);
        Assert.Null(map.Score);
    }

    /// <summary>A model that looks everywhere equally has an even map, which leaves the image as it is.</summary>
    [Fact]
    public void EvenAttention() {
        VisionTransformer model = new(3, 4, Small);
        Tensor image = Tensor.Rand(3, 8, 12);
        model.Build(image.Unsqueeze(0));
        foreach ((string name, Parameter weight) in model.NamedParameters().Where(entry => entry.Name.EndsWith("queryWeights", StringComparison.Ordinal))) {
            weight.Value = Tensor.Zeros(weight.Shape);
        }
        Heatmap map = Heatmaps.AttentionRollout(model, image);
        Assert.All(map.Values.ToArray(), value => Check.Close(1.0 / 6, value));
        Check.Close(image.ToArray(), map.Over(image));
    }

    /// <summary>Every kind of convolutional classifier works without naming a layer.</summary>
    [Fact]
    public void ConvolutionalClassifiers() {
        Tensor.Seed(1);
        Module[] models = [
            Networks.Cnn(3, [4, 8]), Networks.LeNet(3), Networks.ResNet(3, [1, 1], 4), Networks.ResNet(3, [1, 1], 4, bottleneck: true), new Sequential(Backbone(), new Dense(3)),
            new Sequential(new Conv2D(8, 3, 2, 1), new InvertedResidual(8, 16, 3, 1, 4), new GlobalAvgPool(), new Dense(3)),
            new Sequential(new Conv2D(8, 4, stride: 4), new ChannelNorm(), new ConvNextBlock(), new GlobalAvgPool(), new LayerNorm(), new Dense(3))
        ];
        foreach (Module model in models) {
            Tensor image = Tensor.Rand(3, 32, 32);
            // Of all classes, at least one has a region that speaks for it.
            Heatmap[] maps = [.. Enumerable.Range(0, 3).Select(id => Heatmaps.GradCam(model, image, id))];
            Assert.All(maps, map => CheckUsable(map, 32, 32));
            Assert.Contains(maps, map => map.Values.Max().Item() > 0);
            CheckUsable(Heatmaps.IntegratedGradients(model, image, steps: 2), 32, 32);
            CheckUsable(Heatmaps.Occlusion(model, image, window: 16), 32, 32);
        }
    }

    /// <summary>Transformers that average their patches, with images that are not square.</summary>
    [Fact]
    public void Transformers() {
        Tensor.Seed(2);
        VisionTransformer model = new(3, 4, Small);
        Tensor image = Tensor.Rand(3, 12, 8);
        CheckUsable(Heatmaps.GradCam(model, image), 12, 8);
        CheckUsable(Heatmaps.AttentionRollout(model, image), 12, 8);
        CheckUsable(Heatmaps.IntegratedGradients(model, image, steps: 2), 12, 8);
        CheckUsable(Heatmaps.Occlusion(model, image, window: 4), 12, 8);
    }

    /// <summary>For models with a class per pixel, the pixels of one class are explained together.</summary>
    [Fact]
    public void Segmentation() {
        Tensor.Seed(4);
        Tensor image = Tensor.Rand(3, 32, 32);
        foreach (Module model in new Module[] { new UNet(3, 4, 2), UNet.On(Backbone(), 3) }) {
            Heatmap map = Heatmaps.GradCam(model, image);
            CheckUsable(map, 32, 32);
            CheckUsable(Heatmaps.Occlusion(model, image, map.ClassId, window: 16), 32, 32);
        }
    }

    /// <summary>The bottom of a U-Net is read, and not its output.</summary>
    [Fact]
    public void ReadsTheDeepestLayer() {
        Tensor.Seed(4);
        Module model = new UNet(3, 4, 2);
        Tensor image = Tensor.Rand(3, 16, 16);
        Check.Close(Heatmaps.GradCam(model, image, layer: "bottom").Values.ToArray(), Heatmaps.GradCam(model, image).Values);
    }

    /// <summary>One box of a detector is followed, and its score is the one that was found.</summary>
    [Fact]
    public void DetectedObject() {
        Tensor.Seed(7);
        Detector model = new(Backbone(), 2, 16);
        Tensor image = Tensor.Rand(3, 64, 64);
        Detection found = model.Find(image.Unsqueeze(0), leastScore: 0)[0];
        Func<Tensor, Tensor> score = model.ScoreOf(image, found);
        Heatmap map = Heatmaps.GradCam(model, image, score);
        CheckUsable(map, 64, 64);
        Check.Close(found.Score, 1 / (1 + Math.Exp(-map.Score!.Value)));
        CheckUsable(Heatmaps.Occlusion(model, image, score, window: 32), 64, 64);
        Assert.Contains("score", Assert.Throws<ArgumentException>(() => Heatmaps.GradCam(model, image)).Message);
    }

    /// <summary>For the match of an image and a text, only the image half is read, even if the text runs too.</summary>
    [Fact]
    public void ImageAndText() {
        Tensor.Seed(8);
        Siglip model = new(TinySiglip);
        model.Build();
        Tensor image = Tensor.Rand(3, 8, 8), text = Check.Of([1, 2, 3, 0, 0], 5);
        Heatmap map = Heatmaps.GradCam(model, image, model.ScoreOf(text));
        CheckUsable(map, 8, 8);
        Heatmap both = Heatmaps.GradCam(model, image, images => model.Compare(model.EmbedImages(images), model.EmbedTexts(text.Unsqueeze(0))));
        Check.Close(map.Values.ToArray(), both.Values);
        Heatmap rollout = Heatmaps.AttentionRollout(model, image, model.EmbedImages);
        CheckUsable(rollout, 8, 8);
        Check.Close(1, rollout.Values.ToArray()[0] + rollout.Values.ToArray()[7] + rollout.Values.ToArray()[56] + rollout.Values.ToArray()[63]);  // the four patches share all attention
    }

    /// <summary>The model is the same afterwards, also after an error, and frozen weights are no problem.</summary>
    [Fact]
    public void LeavesTheModelAlone() {
        Module model = Networks.Cnn(2, [4]);
        Tensor image = Tensor.Rand(1, 8, 8);
        model.Forward(image.Unsqueeze(0)).Sum().Backward();
        float[][] before = [.. model.Parameters().Select(weight => weight.Grad!.ToArray())];
        float[][] buffers = [.. model.NamedBuffers().Select(buffer => buffer.Value.Value.ToArray())];
        Heatmaps.GradCam(model, image, 0);
        Heatmaps.IntegratedGradients(model, image, 0, steps: 2);
        Assert.Equal(before, model.Parameters().Select(weight => weight.Grad!.ToArray()));
        Assert.Equal(buffers, model.NamedBuffers().Select(buffer => buffer.Value.Value.ToArray()));
        Assert.True(model.IsTraining);
        Assert.Contains("1.0", Assert.Throws<ArgumentException>(() => Heatmaps.GradCam(new Sequential(new Flatten(), new Sequential(new Dense(2))), image, 0, layer: "wrong")).Message);
        Assert.Throws<ArgumentException>(() => Heatmaps.GradCam(model, image, classId: 5));
        Assert.True(model.IsTraining);
        float[] free = Heatmaps.GradCam(model, image, 0).Values.ToArray();
        model.Freeze();
        Check.Close(free, Heatmaps.GradCam(model, image, 0).Values);
    }

    /// <summary>What cannot work says so.</summary>
    [Fact]
    public void ClearErrors() {
        Module model = Networks.Cnn(2, [4]);
        Tensor image = Tensor.Rand(1, 8, 8);
        Assert.Throws<ArgumentException>(() => Heatmaps.AttentionRollout(model, image));
        Assert.Throws<ArgumentException>(() => Heatmaps.GradCam(Networks.Mlp([4], 2), image));
        Assert.Throws<ArgumentException>(() => Heatmaps.GradCam(model, Tensor.Rand(2, 1, 8, 8)));
        Assert.Throws<ArgumentOutOfRangeException>(() => Heatmaps.Occlusion(model, image, window: 2, stride: 3));
        CheckUsable(Heatmaps.Occlusion(Networks.Mlp([4], 2), image), 8, 8);
        using IDisposable pause = Autograd.NoGrad();
        Assert.Throws<InvalidOperationException>(() => Heatmaps.GradCam(model, image));
        CheckUsable(Heatmaps.Occlusion(model, image), 8, 8);
    }

    /// <summary>The picture has colors where the map is high and is unchanged where it is zero or below.</summary>
    [Fact]
    public void Picture() {
        Tensor gray = Tensor.Full(0.5f, 1, 2, 2);
        float[] drawn = new Heatmap(Check.Of([1, 0, -5, 0.5f], 2, 2)).Over(gray, 1).ToArray();
        Assert.Equal(12, drawn.Length);
        for (int channel = 0; channel < 3; channel++) {
            Check.Close(0.5, drawn[channel * 4 + 1]);
            Check.Close(0.5, drawn[channel * 4 + 2]);
        }
        Assert.True(drawn[0] > 0.9f && drawn[4] > 0.9f);                    // yellow
        Assert.All(new Heatmap(Tensor.Randn(4, 6)).Over(Tensor.Rand(3, 8, 9)).ToArray(), value => Assert.InRange(value, 0, 1));
        Tensor color = Tensor.Rand(3, 4, 4);
        Check.Close(color.ToArray(), new Heatmap(Tensor.Zeros(4, 4)).Over(color));
    }
}
