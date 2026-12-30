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

    /// <summary>Squares of a 16 by 16 image that fit the places of the spot.</summary>
    static ImageRegions Squares(int side) => new([.. Enumerable.Range(0, 256).Select(i => (i / 16 + 2) / side * (16 / side + 1) + (i % 16 + 2) / side)], (16 / side + 1) * (16 / side + 1));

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
        Heatmap[] maps = [
            Heatmaps.GradCam(model, image), Heatmaps.GradCamPlusPlus(model, image), Heatmaps.LayerCam(model, image), Heatmaps.ScoreCam(model, image), Heatmaps.IntegratedGradients(model, image, steps: 4),
            Heatmaps.IntegratedGradients(model, image, steps: 4, baseline: Baselines.Blurred(image)), Heatmaps.Occlusion(model, image), Heatmaps.Occlusion(model, image, cover: Cover.Blur),
            Heatmaps.Xrai(model, image, steps: 2), Heatmaps.Lime(model, image, regions: Squares(4)), Heatmaps.Shap(model, image, regions: Squares(4))
        ];
        foreach (Heatmap map in maps) {
            Assert.Equal(0, map.ClassId);
            Check.Close(model.Forward(image.Unsqueeze(0)).ToArray()[0], map.Score!.Value);
            int best = (int) map.Values.Reshape(-1).Argmax(0).Item();
            Assert.InRange(best / 16, top, top + 3);
            Assert.InRange(best % 16, left, left + 3);
            Assert.True(map.Values.Slice(0, top, top + 4).Slice(1, left, left + 4).Mean().Item() > 3 * map.Values.Mean().Item());
        }
        // Its cells do not end where the spot ends, so the best place may be just beside it.
        int near = (int) Heatmaps.Rise(model, image, masks: 400).Values.Reshape(-1).Argmax(0).Item();
        Assert.InRange(near / 16, top - 1, top + 4);
        Assert.InRange(near % 16, left - 1, left + 4);
        Assert.True(Heatmaps.EigenCam(model, image).Values.Slice(0, top, top + 4).Slice(1, left, left + 4).Mean().Item() > 0);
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

    /// <summary>With a slope that is the same everywhere, Grad-CAM, Grad-CAM++ and LayerCAM differ only by a factor. With other slopes, LayerCAM is features times slopes.</summary>
    [Fact]
    public void WeightsOfLayers() {
        Tensor.Seed(9);
        Tensor image = Tensor.Rand(1, 1, 6, 6), factors = Tensor.Randn(1, 1, 6, 6);
        Module model = new Sequential(new Relu());
        Heatmap[] even = [Heatmaps.GradCam(model, image, input => model.Forward(input).Sum()), Heatmaps.GradCamPlusPlus(model, image, input => model.Forward(input).Sum()), Heatmaps.LayerCam(model, image, input => model.Forward(input).Sum())];
        float[] first = image.ToArray();
        // Each of the 36 places has the share 1 / (2 + sum of the features).
        float factor = 36 / (2 + first.Sum());
        Check.Close(first, even[0].Values);
        Check.Close(Array.ConvertAll(first, value => value * factor), even[1].Values);
        Check.Close(first, even[2].Values);
        Heatmap uneven = Heatmaps.LayerCam(model, image, input => (model.Forward(input) * factors).Sum());
        Check.Close((image * factors).Maximum(Tensor.Zeros(1)).ToArray(), uneven.Values);
    }

    /// <summary>The strongest pattern of a layer with one real pattern is this pattern.</summary>
    [Fact]
    public void StrongestPattern() {
        Tensor pattern = Tensor.Rand(1, 1, 4, 4);
        Module model = new Sequential(new Lambda(input => Tensor.Cat(1, input * 2f, input * -1f, input * 2f)));
        Check.Close((pattern * 3f).ToArray(), Heatmaps.EigenCam(model, pattern).Values, 1e-3);       // the length of (2, -1, 2) is 3
    }

    /// <summary>Gradient rollout, by hand: only attention that raised the score is followed.</summary>
    [Fact]
    public void GradientRolloutByHand() {
        Tensor.Seed(6);
        Sequential model = ClassTokenVit();
        Tensor image = Tensor.Rand(1, 3, 8, 12);
        model.Build(image);
        List<Tensor> layers = [];
        foreach ((_, Module layer) in ((Sequential) model["stage1"]).Children) {
            ((MultiHeadAttention) layer.Children.First(child => child.Name is "attention").Value).WatchWeights(layers.Add);
        }
        model.SetTraining(false);
        float[][] slopes = Array.ConvertAll(model.Forward(image.TrackGradient()).Slice(1, 1, 2).Sum().GradientsOf([.. layers]), slope => slope.ToArray());
        float[][] weights = [.. layers.Select(layer => layer.ToArray())];
        double Raised(int layer, int to, int from) => (Math.Max(0, weights[layer][to * 7 + from] * slopes[layer][to * 7 + from]) + Math.Max(0, weights[layer][49 + to * 7 + from] * slopes[layer][49 + to * 7 + from])) / 2;
        float[] expected = [.. Enumerable.Range(1, 6).Select(patch => (float) (Raised(0, 0, patch) + Raised(1, 0, patch) + Enumerable.Range(0, 7).Sum(token => Raised(1, 0, token) * Raised(0, token, patch))))];
        Assert.Contains(expected, value => value > 0);
        Heatmap map = Heatmaps.GradientRollout(model, image, 1);
        Check.Close(Heatmaps.Resize(Check.Of(expected, 2, 3), 8, 12).ToArray(), map.Values, 1e-6);
        Assert.Equal(1, map.ClassId);
    }

    /// <summary>The largest flow equals the smallest cut, found by trying all cuts of small networks.</summary>
    [Fact]
    public void LargestFlow() {
        const int Width = 3, Layers = 3;
        Random random = new(3);
        for (int trial = 0; trial < 20; trial++) {
            float[][] pipes = [.. Enumerable.Range(0, Layers).Select(layer => (float[]) [.. Enumerable.Range(0, layer is 0 ? Width : Width * Width).Select(_ => random.Next(3) is 0 ? 0 : random.NextSingle())])];
            float smallest = float.PositiveInfinity;
            for (int cut = 0; cut < 1 << (Width * Layers); cut++) {
                bool Near(int layer, int node) => (cut >> (layer * Width + node) & 1) is 1;
                if (Near(Layers - 1, 1)) {
                    continue;                                               // the target must be on the far side
                }
                float size = Enumerable.Range(0, Width).Where(node => !Near(0, node)).Sum(node => pipes[0][node]);
                for (int layer = 1; layer < Layers; layer++) {
                    size += Enumerable.Range(0, Width * Width).Where(pipe => Near(layer - 1, pipe / Width) && !Near(layer, pipe % Width)).Sum(pipe => pipes[layer][pipe]);
                }
                smallest = Math.Min(smallest, size);
            }
            Check.Close(smallest, LayeredFlow.Largest(pipes, Width, 1));
        }
    }

    /// <summary>For a model that is a plain sum, LIME and SHAP find exactly what each region adds.</summary>
    [Fact]
    public void RegionsOfASum() {
        Tensor.Seed(2);
        Tensor image = Tensor.Rand(1, 16, 16), factors = Tensor.Randn(1, 1, 16, 16);
        Module model = new Sequential(new Flatten());
        ImageRegions regions = ImageRegions.Of(image, 9);
        float mean = image.Mean().Item();
        float[] parts = new float[regions.Count];
        foreach ((int pixel, float value) in image.ToArray().Index()) {
            parts[regions.Ids[pixel]] += (value - mean) * factors.ToArray()[pixel];
        }
        float[] expected = Array.ConvertAll(regions.Ids, id => parts[id]);
        Tensor Score(Tensor input) => (input * factors).Sum();
        Check.Close(expected, Heatmaps.Shap(model, image, Score, orders: 1, regions).Values, 1e-3);
        Check.Close(expected, Heatmaps.Lime(model, image, Score, samples: 100, regions).Values, 2e-2);
    }

    /// <summary>The parts of SHAP add up, also for a model that is no sum.</summary>
    [Fact]
    public void ShapAddsUp() {
        Tensor.Seed(3);
        Module model = new Sequential(new Conv2D(4, 3, padding: 1), new Tanh(), new GlobalAvgPool(), new Dense(2));
        Tensor image = Tensor.Rand(3, 12, 10);
        ImageRegions regions = ImageRegions.Of(image, 6);
        Heatmap map = Heatmaps.Shap(model, image, 0, orders: 2, regions);
        float parts = Enumerable.Range(0, regions.Count).Sum(id => map.Values.ToArray()[Array.IndexOf(regions.Ids, id)]);
        Tensor covered = image.Mean(-1, keepDim: true).Mean(-2, keepDim: true).Expand(3, 12, 10);
        Check.Close(map.Score!.Value - model.Forward(covered.Unsqueeze(0)).ToArray()[0], parts, 1e-3);
    }

    /// <summary>The slope of a plain sum is the same with any noise.</summary>
    [Fact]
    public void SmoothSlopes() {
        Tensor factors = Tensor.Randn(1, 2, 4, 4), image = Tensor.Rand(2, 4, 4);
        Heatmap map = Heatmaps.SmoothGrad(new Sequential(new Flatten()), image, input => (input * factors).Sum(), copies: 3);
        Check.Close(factors.Abs().Sum(1).ToArray(), map.Values);
    }

    /// <summary>Regions cover the image, follow a clear edge, and join to the best mean first.</summary>
    [Fact]
    public void Regions() {
        Tensor halves = Tensor.FromArray([.. Enumerable.Range(0, 20 * 20).Select(i => i % 20 < 7 ? 0f : 1f)], 1, 20, 20);
        ImageRegions regions = ImageRegions.Of(halves, 4);
        Assert.Equal(Enumerable.Range(0, regions.Count), regions.Ids.Distinct().Order());
        Assert.Empty(regions.Ids.Where((_, i) => i % 20 < 7).Intersect(regions.Ids.Where((_, i) => i % 20 >= 7)));
        Assert.Equal(1, ImageRegions.Of(halves, 1).Count);
        // The small region wins first, and the large one keeps the mean of the rest.
        Check.Close([9, 1, 1, 4], Tensor.FromArray(Heatmaps.JoinRegions([9, 0, 2, 4], [new ImageRegions([0, 1, 1, 2], 3), new ImageRegions([0, 0, 0, 0], 1)]), 4));
    }

    /// <summary>A blur keeps an even image and the mean, and removes details.</summary>
    [Fact]
    public void EmptyImages() {
        Assert.All(Baselines.Blurred(Tensor.Full(0.3f, 2, 7, 9)).ToArray(), value => Check.Close(0.3, value));
        float[] blurred = Baselines.Blurred(Spot(6, 6), 2).ToArray();
        Check.Close(16, blurred.Sum(), 0.05);
        Assert.InRange(blurred.Max(), 0.2f, 0.7f);
        Check.Close(blurred[7 * 16 + 5], blurred[5 * 16 + 7]);
        Assert.All(Baselines.Noise(Tensor.Zeros(3, 4, 4), new Random(1)).ToArray(), value => Assert.InRange(value, 0, 1));
    }

    /// <summary>All variations run on every kind of model that they are for.</summary>
    [Fact]
    public void VariationsOnAllModels() {
        Tensor.Seed(11);
        Siglip siglip = new(TinySiglip);
        siglip.Build();
        Detector detector = new(Backbone(), 2, 16);
        Tensor street = Tensor.Rand(3, 64, 64), text = Check.Of([1, 2, 3, 0, 0], 5);
        UNet pixels = new(1, 4, 2);
        (Module Model, Tensor Image, Func<Tensor, Tensor>? Score)[] cases = [
            (ClassTokenVit(), Tensor.Rand(3, 8, 12), null), (new VisionTransformer(3, 4, Small), Tensor.Rand(3, 12, 8), null), (Networks.Cnn(3, [4, 8]), Tensor.Rand(3, 16, 16), null),
            (pixels, Tensor.Rand(3, 16, 16), input => pixels.Forward(input).Sum()), (siglip, Tensor.Rand(3, 8, 8), siglip.ScoreOf(text)), (detector, street, detector.ScoreOf(street, detector.Find(street.Unsqueeze(0), 0)[0]))
        ];
        foreach ((Module model, Tensor image, Func<Tensor, Tensor>? given) in cases) {
            Func<Tensor, Tensor> score = given ?? (input => model.Forward(input).Slice(1, 0, 1).Sum());
            List<Heatmap> maps = [
                Heatmaps.GradCamPlusPlus(model, image, score), Heatmaps.LayerCam(model, image, score), Heatmaps.ScoreCam(model, image, score, channels: 3), Heatmaps.EigenCam(model, image, score),
                Heatmaps.SmoothGrad(model, image, score, copies: 2), Heatmaps.Xrai(model, image, score, steps: 1), Heatmaps.Rise(model, image, score, masks: 4, cover: Cover.Blur),
                Heatmaps.Lime(model, image, score, samples: 6), Heatmaps.Shap(model, image, score, orders: 1, ImageRegions.Of(image, 4))
            ];
            if (model is VisionTransformer or Siglip || model == cases[0].Model) {
                maps.AddRange([Heatmaps.GradientRollout(model, image, score), Heatmaps.AttentionFlow(model, image, score)]);
            } else {
                Assert.Throws<ArgumentException>(() => Heatmaps.GradientRollout(model, image, score));
            }
            Assert.All(maps, map => CheckUsable(map, image.Size(1), image.Size(2)));
        }
    }
}
