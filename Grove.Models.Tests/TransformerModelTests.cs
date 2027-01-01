using Grove.Nn;
using Grove.Optim;

namespace Grove.Models.Tests;

/// <summary>Tests for the transformers and the models that make new samples.</summary>
public class TransformerModelTests {
    static readonly TransformerOptions Small = new() { Features = 32, Heads = 4, Layers = 2, MaxLength = 16 };

    static float Train(Module model, Optimizer optimizer, int steps, Func<Tensor> loss) {
        float last = 0;
        for (int i = 0; i < steps; i++) {
            Tensor value = loss();
            model.ZeroGrad();
            value.Backward();
            optimizer.Step(model.Parameters());
            last = value.Item();
        }
        return last;
    }

    static Tensor RandomIds(Random random, int low, int high, params int[] shape)
        => Tensor.FromArray([.. Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float) random.Next(low, high))], shape);

    /// <summary>Layers with shared weights calculate the same as separate layers with equal weights, and each shared weight collects the gradients of all its uses.</summary>
    /// <param name="distinct">Layers with weights of their own.</param>
    /// <param name="order">Which of them runs at each place.</param>
    [Theory]
    [InlineData(1, new[] { 0, 0, 0, 0 }), InlineData(2, new[] { 0, 0, 1, 1 }), InlineData(3, new[] { 0, 0, 1, 2 })]
    public void SharedLayersMatchEqualSeparateLayers(int distinct, int[] order) {
        Tensor ids = Check.Of([1, 2, 3, 4, 5, 6], 2, 3);
        Tensor.Seed(3);
        Gpt shared = new(10, Small with { Layers = 4, DistinctLayers = distinct }, modern: true), separate = new(10, Small with { Layers = 4 }, modern: true);
        shared.Build(ids);
        separate.Build(ids);
        Dictionary<string, Parameter> own = shared.NamedParameters().ToDictionary(entry => entry.Name, entry => entry.Value);
        string Source(string name) => name.StartsWith("layer") ? $"layer{order[name[5] - '0']}{name[6..]}" : name;
        foreach ((string name, Parameter value) in separate.NamedParameters()) {
            value.Value = own[Source(name)].Value.Detach();
        }
        Assert.Equal(4, shared.LayerCount);
        Assert.Equal(distinct, shared.NamedParameters().Where(entry => entry.Name.StartsWith("layer")).Select(entry => entry.Name.Split('.')[0]).Distinct().Count());
        Tensor output = shared.Forward(ids), expected = separate.Forward(ids);
        Check.Close(expected.ToArray(), output);
        output.Square().Mean().Backward();
        expected.Square().Mean().Backward();
        foreach (IGrouping<string, (string Name, Parameter Value)> uses in separate.NamedParameters().GroupBy(entry => Source(entry.Name))) {
            Check.Close(uses.Select(entry => entry.Value.Grad).Aggregate((sum, next) => sum + next).ToArray(), own[uses.Key].Grad);
        }
    }

    /// <summary>Every transformer can share its layers, and learns with them.</summary>
    [Fact]
    public void AllTransformersCanShareLayers() {
        TransformerOptions options = Small with { Layers = 3, DistinctLayers = 1 };
        Tensor ids = Check.Of([1, 2, 3, 4, 5, 6], 2, 3);
        int Count(Module model, Tensor sample) {
            model.Build(sample);
            return model.Parameters().Sum(parameter => parameter.Shape.Aggregate(1, (product, size) => product * size));
        }
        Assert.Equal(Count(new Bert(10, Small with { Layers = 1 }), ids), Count(new Bert(10, options), ids));
        Assert.Equal(Count(new Seq2Seq(10, 2, Small with { Layers = 1 }), ids), Count(new Seq2Seq(10, 2, options), ids));
        Tensor images = Tensor.Randn(2, 3, 8, 8);
        Assert.Equal(Count(new VisionTransformer(3, 4, Small with { Layers = 1 }), images), Count(new VisionTransformer(3, 4, options), images));
        foreach (int wrong in new[] { 0, 4, -1 }) {
            Assert.Throws<ArgumentException>(() => new Gpt(10, options with { DistinctLayers = wrong }));
        }
        Gpt model = new(10, options, modern: true);
        Tensor wanted = Check.Of([2, 3, 4, 5, 6, 7], 2, 3);
        float loss = Train(model, new AdamW(0.003f), 60, () => Losses.MaskedCrossEntropy(model.Forward(ids), wanted));
        Assert.True(loss < 0.1, $"loss {loss}");
    }

    /// <summary>A GPT learns to count upward, and later tokens never change earlier scores.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void GptLearnsToCount(bool modern) {
        Tensor.Seed(1);
        Random random = new(1);
        Gpt model = new(10, Small, modern);
        Tensor Rows(Tensor starts, int shift) {
            float[] first = starts.ToArray();
            return Tensor.FromArray([.. first.SelectMany(start => Enumerable.Range(0, 8).Select(i => (start + i + shift) % 10))], first.Length, 8);
        }
        float loss = Train(model, new AdamW(0.003f), 120, () => {
            Tensor starts = RandomIds(random, 0, 10, 16);
            return Losses.MaskedCrossEntropy(model.Forward(Rows(starts, 0)), Rows(starts, 1));
        });
        Assert.True(loss < 0.1, $"loss {loss}");
        Tensor one = Check.Of([1, 2, 3, 4], 1, 4), other = Check.Of([1, 2, 3, 9], 1, 4);
        Check.Close(model.Forward(one).Slice(1, 0, 3).ToArray(), model.Forward(other).Slice(1, 0, 3));
        Assert.Throws<ArgumentException>(() => model.Forward(Tensor.Zeros(1, 17)));
    }

    /// <summary>Padding changes nothing, and the classifier learns from it.</summary>
    [Fact]
    public void BertIgnoresPadding() {
        Tensor.Seed(2);
        Bert model = new(20, Small);
        float[] alone = model.Encode(Check.Of([5, 6, 7], 1, 3)).ToArray();
        Check.Close(alone, model.Encode(Check.Of([5, 6, 7, 0, 0], 1, 5)).Slice(1, 0, 3));
        Assert.Equal([1, 3, 20], model.Forward(Check.Of([5, 6, 7], 1, 3)).Shape);

        // The class is whether token 7 appears anywhere.
        Random random = new(2);
        TextClassifier classifier = new(model, 2, dropout: 0);
        float loss = Train(classifier, new AdamW(0.002f), 150, () => {
            Tensor input = RandomIds(random, 0, 12, 32, 6);
            Tensor text = Tensor.Where(input.Eq(7), Tensor.Full(8, 1), input).Slice(1, 0, 5);
            Tensor label = RandomIds(random, 0, 2, 32);
            Tensor last = Tensor.Where(label, Tensor.Full(7, 1), Tensor.Full(9, 1)).Unsqueeze(1);
            return Losses.MaskedCrossEntropy(classifier.Forward(Tensor.Cat(1, text, last)), label);
        });
        Assert.True(loss < 0.1, $"loss {loss}");
    }

    /// <summary>The less common parts learn too: from some tokens, a network guesses the hidden one, which is always the one before.</summary>
    [Fact]
    public void LessCommonPartsLearn() {
        TransformerOptions[] kinds = [
            Small with { TokenSize = 12, Positions = PositionKind.None, DistanceVectors = 16, NormsLast = true, Dropout = 0 },
            Small with { Positions = PositionKind.Rotary, Gated = true, Dropout = 0, Details = new LayerDetails { Norm = NormKind.Layer, FeedForwardBias = true } },
            Small with { Positions = PositionKind.None, DistanceGroups = 8, HeadSize = 5, Dropout = 0, Activation = FeedForwardActivation.Relu, Details = new LayerDetails { Norm = NormKind.Rms, FeedForwardBias = false } }
        ];
        foreach (TransformerOptions options in kinds) {
            Tensor.Seed(4);
            Random random = new(4);
            Bert model = new(12, options);
            float loss = Train(model, new AdamW(0.004f), 250, () => {
                Tensor input = RandomIds(random, 2, 12, 32, 6);
                Tensor hidden = Tensor.Cat(1, input.Slice(1, 0, 3), Tensor.Ones(32, 1), input.Slice(1, 4, 6));
                return Losses.MaskedCrossEntropy(model.Forward(hidden).Slice(1, 3, 4).Squeeze(1), input.Slice(1, 2, 3).Squeeze(1));
            });
            Assert.True(loss < 0.3, $"loss {loss} with {options}");
            Assert.All(model.NamedParameters(), entry => Assert.True(entry.Value.Grad is not null, entry.Name));
        }
    }

    /// <summary>The vectors of a language model do not depend on padding, on either side of the text. With both directions, later tokens matter.</summary>
    [Theory]
    [InlineData(false), InlineData(true)]
    public void GptMakesVectors(bool isBoth) {
        Tensor.Seed(5);
        Gpt model = new(20, Small with { BothDirections = isBoth, Dropout = 0 }, modern: true, paddingId: 0);
        float[] alone = model.Encode(Check.Of([5, 6, 7], 1, 3)).ToArray();
        Check.Close(alone, model.Encode(Check.Of([5, 6, 7, 0, 0], 1, 5)).Slice(1, 0, 3));
        Check.Close(alone, model.Encode(Check.Of([5, 6, 7, 9, 9], 1, 5), mask: Check.Of([1, 1, 1, 0, 0], 1, 5)).Slice(1, 0, 3));
        Check.Close(alone, model.Encode(Check.Of([0, 0, 5, 6, 7], 1, 5)).Slice(1, 2, 5), 1e-4);
        Assert.Equal(!isBoth, alone[..16].Zip(model.Encode(Check.Of([5, 6, 8], 1, 3)).ToArray(), (a, b) => Math.Abs(a - b)).Max() < 1e-6);
        Assert.Throws<ArgumentException>(() => model.Encode(Check.Of([5], 1, 1), segments: Check.Of([0], 1, 1)));
        if (isBoth) {
            Assert.Throws<ArgumentException>(() => model.Forward(Check.Of([5], 1, 1), []));
        }
    }

    /// <summary>A vision transformer learns which half of the image is bright.</summary>
    [Fact]
    public void VisionTransformerLearns() {
        Tensor.Seed(3);
        Random random = new(3);
        VisionTransformer model = new(2, patchSize: 4, Small);
        float loss = Train(model, new AdamW(0.002f), 60, () => {
            Tensor label = RandomIds(random, 0, 2, 16);
            Tensor bright = label.Reshape(16, 1, 1, 1) + Tensor.Zeros(16, 1, 4, 8);
            return Losses.MaskedCrossEntropy(model.Forward(Tensor.Cat(2, bright, 1f - bright) + 0.3f * Tensor.Randn(16, 1, 8, 8)), label);
        });
        Assert.True(loss < 0.1, $"loss {loss}");
    }

    /// <summary>A sequence model learns to reverse, which needs attention to the source.</summary>
    [Fact]
    public void Seq2SeqLearnsToReverse() {
        Tensor.Seed(4);
        Random random = new(4);
        Seq2Seq model = new(10, sourceLength: 5, Small with { Layers = 1 });
        float loss = Train(model, new AdamW(0.005f), 250, () => {
            (Tensor Input, Tensor Target)[] samples = [.. Enumerable.Range(0, 32).Select(_ => {
                int[] source = [.. Enumerable.Range(0, random.Next(1, 6)).Select(_ => random.Next(3, 10))];
                return model.CreateSample(source, [.. source.Reverse()], 6, startId: 1, endId: 2);
            })];
            return Losses.MaskedCrossEntropy(model.Forward(Tensor.Stack(0, [.. samples.Select(sample => sample.Input)])), Tensor.Stack(0, [.. samples.Select(sample => sample.Target)]));
        });
        Assert.True(loss < 0.15, $"loss {loss}");
        Assert.Throws<ArgumentException>(() => model.CreateSample([1, 1, 1, 1, 1, 1], [], 6, 1, 2));
    }

    /// <summary>A GAN moves its samples toward the real ones.</summary>
    [Fact]
    public void GanFindsTheData() {
        Tensor.Seed(5);
        Gan model = new(Networks.Mlp([32], 2), Networks.Mlp([32], 1, () => new LeakyRelu(0.2f)), codeSize: 4);
        AdamW generator = new(0.002f), discriminator = new(0.002f);
        for (int i = 0; i < 500; i++) {
            Tensor real = 0.3f * Tensor.Randn(64, 2) + Check.Of([2, -1], 1, 2);
            model.TrainStep(real, generator, discriminator);
        }
        float[] center = model.Sample(500).Mean(0).ToArray();
        Assert.True(MathF.Abs(center[0] - 2) < 0.6 && MathF.Abs(center[1] + 1) < 0.6, $"center {center[0]}, {center[1]}");
    }

    /// <summary>For data from a known normal distribution the perfect model is a formula. All samplers must then give that distribution back.</summary>
    [Theory]
    [InlineData(false, null, 0.0), InlineData(false, null, 1.0), InlineData(true, null, 1.0), InlineData(true, 100, 0.0)]
    public void DiffusionSamplersAreExact(bool cosine, int? steps, double noise) {
        Tensor.Seed(6);
        const float Center = 0.5f, Spread = 0.2f;
        Diffusion? process = null;
        process = new Diffusion((noisy, times) => {
            float kept = (float) process!.AlphaBar[(int) times.ToArray()[0]];
            return MathF.Sqrt(1 - kept) * (noisy - MathF.Sqrt(kept) * Center) / (kept * Spread * Spread + 1 - kept);
        }, 500, cosine);
        Tensor samples = process.Sample([4000, 1], steps, noise, clip: false);
        float mean = samples.Mean().Item(), deviation = MathF.Sqrt((samples - mean).Square().Mean().Item());
        Assert.True(MathF.Abs(mean - Center) < 0.02 && MathF.Abs(deviation - Spread) < 0.02, $"mean {mean}, deviation {deviation}");
    }

    /// <summary>With the right velocity, the image comes back exactly, and the loss of a perfect model is 0.</summary>
    [Fact]
    public void DiffusionWithVelocityIsExact() {
        Tensor.Seed(5);
        Tensor clean = Tensor.Rand(4, 3) * 2f - 1f;
        Diffusion? process = null;
        process = new Diffusion((noisy, times) => {
            Tensor kept = Tensor.FromArray([.. times.ToArray().Select(time => (float) process!.AlphaBar[(int) time])], 4, 1);
            Tensor noise = (noisy - kept.Sqrt() * clean) / (1f - kept).Sqrt();
            return kept.Sqrt() * noise - (1f - kept).Sqrt() * clean;
        }, 50, cosine: true, velocity: true);
        Check.Close(clean.ToArray(), process.Sample([4, 3], 10), 1e-3);
        Assert.Equal(0, process.Loss(clean, new Random(1)).Item(), 1e-4);
    }

    /// <summary>A diffusion model learns two points, and works on images too.</summary>
    [Fact]
    public void DiffusionLearns() {
        Tensor.Seed(7);
        Random random = new(7);
        TimeConditioned model = new(Networks.Mlp([64, 64], 1));
        Diffusion process = new(model.Forward, 50);
        Train(model, new AdamW(0.003f), 800, () => process.Loss(RandomIds(random, 0, 2, 128, 1) * 1.6f - 0.8f, random));
        float[] samples = process.Sample([300, 1]).ToArray();
        Assert.True(samples.Count(value => MathF.Abs(MathF.Abs(value) - 0.8f) < 0.2f) > 240, "most samples should be near -0.8 or 0.8");
        Assert.InRange(samples.Count(value => value > 0), 80, 220);

        TimeConditioned images = new(new UNet(3, filters: 4, depth: 1), 4);
        Assert.Equal([2, 3, 8, 8], new Diffusion(images.Forward, 5).Sample([2, 3, 8, 8], noise: 1).Shape);
    }

    /// <summary>Two classes with known bell curves, and a perfect model for them. The class decides where the samples end up, and the model gets "no wish" and a strength of 1 as they are meant.</summary>
    [Fact]
    public void WishesReachTheModel() {
        Tensor.Seed(6);
        const float Spread = 0.2f;
        List<float[]> asked = [];
        Diffusion? process = null;
        process = new Diffusion((noisy, times, wish) => {
            asked.Add(wish.ToArray());
            float kept = (float) process!.AlphaBar[(int) times.ToArray()[0]];
            return MathF.Sqrt(1 - kept) * (noisy - MathF.Sqrt(kept) * wish.Reshape(-1, 1)) / (kept * Spread * Spread + 1 - kept);
        }, 500);
        // The class is the center here. So "no wish" has the center -1, and strength 3 gives the center -1 + 3 * (c + 1).
        Tensor wanted = Tensor.Cat(0, Tensor.Zeros(2000), Tensor.Full(2, 2000));
        foreach ((float strength, float first, float second) in new[] { (1f, 0f, 2f), (3f, 2f, 8f), (0f, -1f, -1f) }) {
            asked.Clear();
            Tensor samples = process.Sample([4000, 1], 100, clip: false, wish: wanted, strength: strength);
            Assert.Equal(first, samples.Slice(0, 0, 2000).Mean().Item(), 0.03);
            Assert.Equal(second, samples.Slice(0, 2000, 4000).Mean().Item(), 0.03);
            Assert.Equal(strength is 1 ? 100 : 200, asked.Count);
        }
        asked.Clear();
        Assert.Equal(-1, process.Sample([2000, 1], 50, clip: false).Mean().Item(), 0.03);
        Assert.All(asked, row => Assert.All(row, value => Assert.Equal(-1, value)));
    }

    /// <summary>Some wishes are left out while learning, whole rows at a time. Wishes can have several numbers.</summary>
    [Fact]
    public void WishesAreForgotten() {
        Tensor.Seed(6);
        Tensor seen = Tensor.Zeros(1);
        Diffusion process = new((noisy, _, wish) => {
            seen = wish;
            return noisy;
        }, 10, noWish: Tensor.FromArray([7, 8], 2));
        process.Loss(Tensor.Randn(1000, 3), new Random(1), Tensor.Zeros(1000, 2), forget: 0.3);
        float[][] rows = [.. seen.ToArray().Chunk(2)];
        Assert.All(rows, row => Assert.True(row is [0, 0] or [7, 8]));
        Assert.InRange(rows.Count(row => row[0] is 7), 250, 350);
        process.Loss(Tensor.Randn(4, 3), new Random(1));
        Assert.Equal([7, 8, 7, 8, 7, 8, 7, 8], seen.ToArray());
    }

    /// <summary>A model learns two classes, and draws the wanted one.</summary>
    [Fact]
    public void DrawsTheWantedClass() {
        Tensor.Seed(7);
        Random random = new(7);
        ClassConditioned model = new(new TimeConditioned(Networks.Mlp([64, 64], 1)), 2, 4);
        Diffusion process = new(model.Forward, 50);
        Train(model, new AdamW(0.003f), 800, () => {
            Tensor classes = RandomIds(random, 0, 2, 128);
            return process.Loss(classes.Reshape(128, 1) * 1.6f - 0.8f, random, classes);
        });
        foreach (float strength in (float[]) [1, 2]) {
            float[] samples = process.Sample([200, 1], wish: Tensor.Cat(0, Tensor.Zeros(100), Tensor.Ones(100)), strength: strength).ToArray();
            Assert.True(samples.Index().Count(sample => MathF.Abs(sample.Item - (sample.Index < 100 ? -0.8f : 0.8f)) < 0.25f) > 190, "nearly all samples should show the wanted class");
        }
        Assert.InRange(process.Sample([200, 1]).ToArray().Count(value => value > 0), 50, 150);
    }

    /// <summary>The kept part stays exactly the same, the rest changes, and a change of 0 does nothing.</summary>
    [Fact]
    public void RedrawKeepsTheRest() {
        Tensor.Seed(8);
        ClassConditioned network = new(new TimeConditioned(new UNet(1, filters: 4, depth: 1), 4), 3, 4);
        Diffusion process = new(network.Forward, 20);
        Tensor image = Tensor.Rand(2, 1, 8, 8) * 2f - 1f, mask = Tensor.Cat(2, Tensor.Zeros(1, 1, 4, 8), Tensor.Ones(1, 1, 4, 8));
        foreach ((double change, double noise, Tensor? wish) in new[] { (1, 0, null), (0.5, 1, Tensor.FromArray([0, 2], 2)) }) {
            Tensor changed = process.Redraw(image, change, mask, sampleSteps: 10, noise: noise, wish: wish, strength: 2);
            Assert.Equal(image.Slice(2, 0, 4).ToArray(), changed.Slice(2, 0, 4).ToArray());
            Assert.True((image - changed).Slice(2, 4, 8).Abs().Mean().Item() > 0.05f);
        }
        Assert.Equal(image.ToArray(), process.Redraw(image, 0).ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => process.Redraw(image, 1.5));
    }

    /// <summary>The smaller the change, the closer the result stays to the image. For a perfect model, a formula says how close.</summary>
    [Fact]
    public void SmallChangesStayClose() {
        Tensor.Seed(9);
        Diffusion? process = null;
        process = new Diffusion((noisy, times) => {
            float kept = (float) process!.AlphaBar[(int) times.ToArray()[0]];
            return MathF.Sqrt(1 - kept) * noisy / (kept * 0.25f + 1 - kept);                         // for samples with middle 0 and width 0.5
        }, 200, cosine: true);
        Tensor image = Tensor.Randn(2000, 1) * 0.5f;
        foreach ((double change, int step) in new[] { (0.1, 19), (0.4, 79), (0.7, 139), (1, 199) }) {
            // Without new noise, removing it only shrinks the noisy samples back to the width 0.5.
            double kept = process.AlphaBar[step], shrink = 0.5 / Math.Sqrt(0.25 * kept + 1 - kept);
            double expected = Math.Sqrt(0.25 * Math.Pow(1 - shrink * Math.Sqrt(kept), 2) + (1 - kept) * shrink * shrink);
            Assert.Equal(expected, (process.Redraw(image, change, clip: false) - image).Square().Mean().Sqrt().Item(), 0.03);
        }
    }

    /// <summary>Wishes that do not fit give an error that says why.</summary>
    [Fact]
    public void WrongWishesAreRefused() {
        TimeConditioned plain = new(Networks.Mlp([4], 1));
        Assert.Contains("takes no wish", Assert.Throws<ArgumentException>(() => new Diffusion(plain.Forward, 5).Sample([2, 1], wish: Tensor.Zeros(2))).Message);
        ClassConditioned model = new(new TimeConditioned(Networks.Mlp([4], 1)), 3);
        Diffusion process = new(model.Forward, 5);
        Assert.Throws<ArgumentException>(() => process.Sample([2, 1], wish: Tensor.Zeros(3)));
        Assert.Throws<ArgumentException>(() => process.Loss(Tensor.Zeros(2, 1), new Random(1), Tensor.Zeros(2, 1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => process.Sample([2, 1], wish: Tensor.Full(3, 2)));
    }

    /// <summary>Distances have the groups of the published formula of T5: exact up to 7, then wider and wider, and 16 more for later positions.</summary>
    [Fact]
    public void SortsDistances() {
        Tensor groups = Positions.DistanceGroups(200);
        float[] first = groups.Slice(1, 0, 1).ToArray(), row = groups.Slice(0, 0, 1).ToArray();       // later queries looking back, and the first query looking ahead
        Assert.Equal([0, 1, 7, 8, 8, 9, 10, 15, 15], new[] { 0, 1, 7, 8, 11, 12, 16, 127, 199 }.Select(i => first[i]));
        Assert.Equal([0, 17, 23, 24, 31], new[] { 0, 1, 7, 8, 199 }.Select(i => row[i]));
    }

    /// <summary>A window hides far positions. Changing one of them changes nothing, but changing a near one does.</summary>
    [Fact]
    public void WindowHidesFarTokens() {
        Tensor.Seed(2);
        Bert model = new(20, Small with { Layers = 1, Segments = 0, Rotary = true, Details = new LayerDetails { Window = 3 } });
        float[] tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        float[] Fourth(int changed) {
            float[] other = [.. tokens];
            other[changed] = 19;
            return model.Encode(Tensor.FromArray(other, 1, 8)).Slice(1, 3, 4).ToArray();
        }
        float[] usual = model.Encode(Tensor.FromArray(tokens, 1, 8)).Slice(1, 3, 4).ToArray();
        Assert.Equal(usual, Fourth(0));
        Assert.Equal(usual, Fourth(6));
        Assert.NotEqual(usual, Fourth(1));
        Assert.NotEqual(usual, Fourth(5));
    }

    /// <summary>Windows, layers with their own rotary positions and all other details give the same scores with and without a cache, token by token or in larger steps.</summary>
    [Theory]
    [InlineData(1), InlineData(3)]
    public void DetailsWorkWithCache(int step) {
        Tensor.Seed(4);
        Gpt model = new(10, Small with {
            Layers = 3, LayerAttentions = [new LayerAttention(Window: 3, RotaryBase: 100), new LayerAttention(Rotary: false), new LayerAttention(Window: 2)], TokenFactor = 3, ScoreFactor = 0.5f, QueryNorms = true,
            Details = new LayerDetails { Placement = NormPlacement.Around, OutputFactor = 0.7f, AttentionScale = 0.4f }
        }, modern: true);
        Tensor input = Tensor.FromArray([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 9);
        float[] whole = model.Forward(input).ToArray();
        Cache[] caches = [new(), new(), new()];
        List<float> parts = [];
        for (int start = 0; start < 9; start += step) {
            parts.AddRange(model.Forward(input.Slice(1, start, start + step), caches).ToArray());
        }
        Check.Close(whole, Tensor.FromArray([.. parts], 1, 9, 10), 1e-4);
        Assert.Throws<ArgumentException>(() => new Gpt(10, Small with { Layers = 2, LayerAttentions = [new LayerAttention()] }, modern: true));
    }

    private sealed class Cache : IKeyValueCache {
        private Tensor? keys, values;

        public int Length => keys?.Size(2) ?? 0;

        public (Tensor Keys, Tensor Values) Append(Tensor newKeys, Tensor newValues) {
            keys = keys is null ? newKeys : Tensor.Cat(2, keys, newKeys);
            values = values is null ? newValues : Tensor.Cat(2, values, newValues);
            return (keys, values);
        }
    }
}
