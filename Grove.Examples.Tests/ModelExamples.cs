using Grove.Diagnostics;
using Grove.Generate;

namespace Grove.Examples.Tests;

public class ModelExamples : Example {
    private static double Share(Tensor scores, Tensor labels) => scores.Argmax(1).Eq(labels).Mean().Item();

    [Fact]
    public void Ready() {
        #region Networks
        Module forTables = Networks.Mlp([64, 32], outputs: 3);  // [batch, columns]
        Module forImages = Networks.Cnn(classCount: 10);  // [batch, channels, height, width]
        Module larger = Networks.ResNet(classCount: 10, filters: 16);

        Tensor scores = forImages.Forward(Tensor.Rand(2, 3, 32, 32));  // [2, 10]
        #endregion
        Assert.Equal([2, 10], scores.Shape);
        Assert.Equal([2, 3], forTables.Forward(Tensor.Randn(2, 5)).Shape);
        Assert.Equal([2, 10], larger.Forward(Tensor.Rand(2, 3, 32, 32)).Shape);
    }

    [Fact]
    public void Boosted() {
        #region BoostedTrees
        TensorDataset data = SyntheticData.Moons(new Random(1));  // [400, 2] numbers and 2 classes
        BoostedTrees trees = BoostedTrees.FitClasses(data.Inputs, data.Targets, classCount: 2, new BoostingOptions { Rounds = 50 });
        Tensor classes = trees.Predict(data.Inputs).Argmax(1);
        // For numbers instead of classes: BoostedTrees.FitValues(inputs, targets)
        #endregion
        Assert.True(classes.Eq(data.Targets).Mean().Item() > 0.95);
    }

    [Fact]
    public void Forest() {
        #region RandomForest
        TensorDataset data = SyntheticData.Moons(new Random(1));
        RandomForest forest = RandomForest.FitClasses(data.Inputs, data.Targets, classCount: 2, new Random(1), treeCount: 50);
        Tensor classes = forest.Predict(data.Inputs).Argmax(1);
        #endregion
        Assert.True(classes.Eq(data.Targets).Mean().Item() > 0.95);
    }

    [Fact]
    public void Line() {
        #region LinearRegression
        TensorDataset data = SyntheticData.LinearRegression(new Random(1), count: 200, weights: [3, -1], bias: 2);
        LinearRegression line = LinearRegression.Fit(data.Inputs, data.Targets);
        // line.Weights is about 3 and -1, line.Bias about 2: you can read what the model has learned.
        #endregion
        Check.Close([3, -1], line.Weights, 0.1);
        Check.Close([2], line.Bias, 0.1);
    }

    [Fact]
    public void LinearClasses() {
        #region LogisticRegression
        TensorDataset data = SyntheticData.Blobs(new Random(1));  // 3 separate clouds of points
        LogisticRegression model = LogisticRegression.Fit(data.Inputs, data.Targets, classCount: 3);
        Tensor classes = model.Predict(data.Inputs).Argmax(1);
        #endregion
        Assert.True(classes.Eq(data.Targets).Mean().Item() > 0.8);
    }

    [Fact]
    public void Similar() {
        #region NearestNeighbors
        TensorDataset data = SyntheticData.Moons(new Random(1));
        NearestNeighbors model = NearestNeighbors.FitClasses(data.Inputs, data.Targets, classCount: 2, neighbors: 5);
        Tensor classes = model.Predict(Tensor.Randn(3, 2)).Argmax(1);  // what most of the 5 closest points are
        #endregion
        Assert.Equal([3], classes.Shape);
        Assert.True(Share(model.Predict(data.Inputs), data.Targets) > 0.95);
    }

    [Fact]
    public void Bayes() {
        #region NaiveBayes
        TensorDataset data = SyntheticData.Blobs(new Random(1));
        NaiveBayes model = NaiveBayes.Fit(data.Inputs, data.Targets, classCount: 3);
        Tensor classes = model.Predict(data.Inputs).Argmax(1);
        #endregion
        Assert.True(classes.Eq(data.Targets).Mean().Item() > 0.8);
    }

    [Fact]
    public void Groups() {
        #region KMeans
        Tensor customers = SyntheticData.Blobs(new Random(1), pointsPerClass: 50, classes: 3).Inputs;
        KMeans groups = KMeans.Fit(customers, groups: 3, new Random(1));

        Tensor group = groups.Assign(customers);  // 0, 1 or 2 for each customer
        Tensor typical = groups.Centers;  // [3, 2]: the middle of each group
        #endregion
        Assert.Equal([150], group.Shape);
        Assert.Equal([3, 2], typical.Shape);
    }

    [Fact]
    public void Shapes() {
        #region Dbscan
        Tensor points = SyntheticData.Moons(new Random(1), noise: 0.05f).Inputs;  // two bent shapes that KMeans would cut wrongly
        Tensor group = Dbscan.Fit(points, radius: 0.2f);  // 0 and 1, and -1 for points that belong to no group
        #endregion
        Check.Close(1, group.Max().Item());
    }

    [Fact]
    public void Clouds() {
        #region GaussianMixture
        Tensor normal = Tensor.Randn(500, 2);
        GaussianMixture mixture = GaussianMixture.Fit(normal, groups: 1, new Random(1));

        Tensor density = mixture.LogDensity(Tensor.FromArray([0, 0, 6, 6], 2, 2));  // high for the first, very low for the second
        #endregion
        float[] values = density.ToArray();
        Assert.True(values[0] > values[1] + 10);
    }

    [Fact]
    public void Unusual() {
        #region IsolationForest
        Tensor machines = Tensor.Randn(500, 4);  // measurements of working machines
        IsolationForest forest = IsolationForest.Fit(machines, new Random(1));

        Tensor scores = forest.Score(Tensor.FromArray([0, 0, 0, 0, 8, 8, 8, 8], 2, 4));
        // The second one is above 0.6, so look at that machine.
        #endregion
        float[] values = scores.ToArray();
        Assert.True(values[0] < 0.5 && values[1] > 0.6);
    }

    [Fact]
    public void FewerColumns() {
        #region Pca
        Tensor hidden = Tensor.Randn(200, 2);
        Tensor table = hidden.MatMul(Tensor.Randn(2, 10));  // 10 columns that really hold only 2 different things

        Pca pca = Pca.Fit(table, components: 2);
        Tensor reduced = pca.Transform(table);  // [200, 2], for example to draw it
        float kept = pca.ExplainedShare.Sum().Item();  // 1: nothing was lost
        #endregion
        Assert.Equal([200, 2], reduced.Shape);
        Check.Close(1, kept, 1e-3);
    }

    [Fact]
    public void Squeeze() {
        #region Autoencoder
        Tensor table = Tensor.Randn(256, 20);
        Autoencoder model = new(Networks.Mlp([16], 4), Networks.Mlp([16], 20));  // 20 numbers to 4 and back
        model.Fit(table, table, new MseLoss(), epochs: 3);  // the target is the input itself

        Tensor codes = model.Encode(table);  // [256, 4]
        #endregion
        Assert.Equal([256, 4], codes.Shape);
    }

    [Fact]
    public void Variational() {
        #region Vae
        Tensor data = Tensor.Randn(256, 8);
        Vae model = new(Networks.Mlp([32], 2 * 2), Networks.Mlp([32], 8), codeSize: 2);  // the encoder gives mean and spread, so twice the size
        model.Fit(data, data, new VaeLoss(model), epochs: 3);

        Tensor made = model.Sample(5);  // [5, 8]: new samples that were never in the data
        #endregion
        Assert.Equal([5, 8], made.Shape);
    }

    [Fact]
    public void Compete() {
        #region Gan
        Gan gan = new(generator: Networks.Mlp([32], 2), discriminator: Networks.Mlp([32], 1), codeSize: 8);
        AdamW forGenerator = new(0.001f, beta1: 0.5f), forDiscriminator = new(0.001f, beta1: 0.5f);

        for (int step = 0; step < 20; step++) {  // thousands in real life
            Tensor real = Tensor.Randn(64, 2) + 3;
            (float generatorLoss, float discriminatorLoss) = gan.TrainStep(real, forGenerator, forDiscriminator);
        }
        Tensor made = gan.Sample(10);  // [10, 2]
        #endregion
        Assert.Equal([10, 2], made.Shape);
    }

    [Fact]
    public void Denoise() {
        #region Diffusion
        TimeConditioned network = new(Networks.Mlp([64], 2));
        Diffusion process = new(network.Forward, steps: 100, cosine: true);
        network.Forward(Tensor.Zeros(1, 2), Tensor.Zeros(1));  // creates the weights
        Parameter[] weights = [.. network.NamedParameters().Select(weight => weight.Value)];
        AdamW optimizer = new(0.001f);

        for (int step = 0; step < 20; step++) {  // thousands in real life
            network.ZeroGrad();
            process.Loss(Tensor.Randn(64, 2).Clamp(-1, 1), new Random(step)).Backward();
            optimizer.Step(weights);
        }
        Tensor made = process.Sample([10, 2], sampleSteps: 20);  // starts from noise: [10, 2]
        #endregion
        Assert.Equal([10, 2], made.Shape);
    }

    [Fact]
    public void DrawOnRequest() {
        #region ClassConditioned
        ClassConditioned network = new(new TimeConditioned(new UNet(1, filters: 8, depth: 2, groupNorm: true)), classCount: 10);
        Diffusion process = new(network.Forward, steps: 200, cosine: true, velocity: true);

        // One update of your own loop. The images go from -1 to 1.
        Tensor images = Tensor.Rand(8, 1, 28, 28) * 2f - 1f, labels = Tensor.FromArray([3, 1, 4, 1, 5, 9, 2, 6], 8);
        process.Loss(images, new Random(1), wish: labels).Backward();

        Tensor sevens = process.Sample([2, 1, 28, 28], sampleSteps: 5, wish: Tensor.Full(7, 2), strength: 2);
        // Draw only the lower half again. The upper half stays exactly the same.
        Tensor lower = Tensor.Cat(2, Tensor.Zeros(1, 1, 14, 28), Tensor.Ones(1, 1, 14, 28));
        Tensor changed = process.Redraw(images, change: 1, mask: lower, sampleSteps: 5, wish: labels);
        #endregion
        Assert.Equal([2, 1, 28, 28], sevens.Shape);
        Assert.Equal(images.Slice(2, 0, 14).ToArray(), changed.Slice(2, 0, 14).ToArray());
    }

    [Fact]
    public void WithExperts() {
        #region LayerExperts
        // Every layer has 8 feed-forward blocks, and each token uses 2 of them.
        Gpt model = new(vocabularySize: 100, new TransformerOptions { Features = 32, Layers = 2, HiddenSize = 48, Details = new LayerDetails { Experts = new LayerExperts(Count: 8, PerToken: 2) } }, modern: true);
        Tensor scores = model.Forward(Tensor.FromArray([5, 17, 42], 1, 3));  // [1, 3, 100]
        #endregion
        Assert.Equal([1, 3, 100], scores.Shape);
    }

    [Fact]
    public void PicturesInText() {
        #region PictureReader
        // 16 x 16 pixels in patches of 4 make 16 patches, and groups of 4 become one vector.
        PictureReader reader = new(new SiglipOptions { Features = 32, Heads = 4, Layers = 2, HiddenSize = 64, ImageSize = 16, PatchSize = 4 }, tokens: 4, features: 64);
        Tensor vectors = reader.Forward(Tensor.Rand(1, 3, 16, 16));  // [1, 4, 64]

        // They take the places 1 to 4 of the text.
        Gpt model = new(vocabularySize: 100, new TransformerOptions { Features = 64, Layers = 2 }, modern: true);
        Tensor text = Tensor.FromArray([7, 0, 0, 0, 0, 12, 31], 1, 7);
        Tensor scores = model.Forward(text, caches: null, inserted: [new InsertedVectors(1, vectors.Squeeze(0))]);  // [1, 7, 100]
        #endregion
        Assert.Equal([1, 7, 100], scores.Shape);
    }

    [Fact]
    public void Writer() {
        #region Gpt
        Gpt model = new(vocabularySize: 100, new TransformerOptions { Features = 64, Heads = 4, Layers = 2, MaxLength = 32 }, modern: true);
        Tensor scores = model.Forward(Tensor.Zeros(1, 10));  // [1, 10, 100]: at each place, a score for every possible next token
        #endregion
        Assert.Equal([1, 10, 100], scores.Shape);
    }

    [Fact]
    public void LongTexts() {
        #region RotaryScaling
        // Made for 32 tokens, and now for 128. The weights of a trained model stay the same.
        RotaryScaling recipe = new YarnScaling(4) { OriginalLength = 32 };
        Gpt model = new(vocabularySize: 100, new TransformerOptions { Features = 64, Layers = 2, MaxLength = 128, RotaryScaling = recipe }, modern: true);
        Tensor scores = model.Forward(Tensor.Zeros(1, 100));  // [1, 100, 100]
        #endregion
        Assert.Equal([1, 100, 100], scores.Shape);
    }

    [Fact]
    public void OwnRecipe() {
        #region RotaryRecipes
        // Models whose config.json says "rope_type": "halves" now load.
        RotaryRecipes.Register("halves", settings => settings.Factor is float factor ? new HalvesScaling(factor) : null);
        #endregion
        Assert.Contains("halves", RotaryRecipes.Names);
        Assert.Equal([1, 0.25f], new HalvesScaling(4).Factors(new RotaryHead(4, 10000), 1));
    }

    /// <summary>Slows the slower half of the pairs down and leaves the faster one.</summary>
    public sealed record HalvesScaling(float Factor) : RotaryScaling {
        public override float[] Factors(RotaryHead head, int length) => [.. Enumerable.Range(0, head.Pairs).Select(pair => pair < head.Pairs / 2 ? 1 : 1 / Factor)];
    }

    [Fact]
    public void SortTexts() {
        #region TextClassifier
        Bert encoder = new(vocabularySize: 1000, new TransformerOptions { Features = 64, Heads = 4, Layers = 2, MaxLength = 32 });
        TextClassifier model = new(encoder, classCount: 3);
        Tensor scores = model.Forward(Tensor.Ones(2, 10));  // 2 texts of 10 token ids: [2, 3]
        #endregion
        Assert.Equal([2, 3], scores.Shape);
    }

    [Fact]
    public void Patches() {
        #region VisionTransformer
        VisionTransformer model = new(classCount: 10, patchSize: 8, new TransformerOptions { Features = 64, Heads = 4, Layers = 2 });
        Tensor scores = model.Forward(Tensor.Rand(2, 3, 32, 32));  // [2, 10]; images are cut into 16 squares
        #endregion
        Assert.Equal([2, 10], scores.Shape);
    }

    [Fact]
    public void Segment() {
        #region UNet
        UNet model = new(classCount: 3, filters: 8, depth: 2);
        Tensor scores = model.Forward(Tensor.Rand(2, 3, 32, 32));  // [2, 3, 32, 32]: 3 scores for every pixel
        Tensor mask = scores.Argmax(1);  // [2, 32, 32]: the class of every pixel
        #endregion
        Assert.Equal([2, 3, 32, 32], scores.Shape);
        Assert.Equal([2, 32, 32], mask.Shape);
    }

    [Fact]
    public void Translate() {
        #region Seq2Seq
        TransformerOptions options = new() { Features = 32, Heads = 4, Layers = 1, MaxLength = 12 };
        Seq2Seq model = new(vocabularySize: 50, sourceLength: 8, options);

        // Tokens 5, 6, 7 should become 7, 6, 5. Token 1 starts an answer and 2 ends it.
        (Tensor input, Tensor target) = model.CreateSample([5, 6, 7], [7, 6, 5], targetLength: 5, startId: 1, endId: 2);
        Tensor scores = model.Forward(input.Unsqueeze(0));  // train it with CrossEntropyLoss against target
        #endregion
        Assert.Equal(50, scores.Size(-1));
        Assert.Equal(scores.Size(1), target.Size(-1));
    }

    [Fact]
    public void Looks() {
        Module model = Networks.Cnn(classCount: 3, filters: [4, 8]);
        Tensor photo = Tensor.Rand(3, 32, 32);
        #region Heatmaps
        Heatmap map = Heatmaps.GradCam(model, photo);  // needs using Grove.Diagnostics; explains the class with the highest score
        ImageFile.WritePng("looks.png", map.Over(photo));

        Heatmap other = Heatmaps.GradCam(model, photo, classId: 2);  // what speaks for class 2?
        Heatmap squares = Heatmaps.Occlusion(model, photo);  // works with every model, but runs it 64 times
        #endregion
        Assert.Equal([32, 32], map.Values.Shape);
        Assert.Equal(2, other.ClassId);
        Assert.Equal(map.ClassId, squares.ClassId);
        Assert.True(File.Exists("looks.png"));
    }

    [Fact]
    public void Empty() {
        Module model = Networks.Cnn(classCount: 3, filters: [4, 8]);
        Tensor photo = Tensor.Rand(3, 16, 16);
        #region Baselines
        Heatmap fromBlack = Heatmaps.IntegratedGradients(model, photo);  // black parts of the photo count nothing
        Heatmap fromBlurred = Heatmaps.IntegratedGradients(model, photo, baseline: Baselines.Blurred(photo));  // needs using Grove.Diagnostics; black parts can count
        #endregion
        Assert.Equal(fromBlack.ClassId, fromBlurred.ClassId);
    }

    // Both need a download, so they are compiled but not run.
    static void Learned(ImageFolder images, DataLoader training) {
        #region Pretrained
        Sequential backbone = Pretrained.ResNet18(head: false, download: true);  // 512 numbers per photo, without the last layer
        backbone.Freeze();
        Module model = new Sequential(backbone, new Dense(images.Classes.Length));  // only this layer is new
        model.Fit(training, new CrossEntropyLoss(), epochs: 5);
        #endregion
    }

    static void Find(DetectionDataset photos, DataLoader training, Tensor newPhotos) {
        #region Detector
        Detector model = new(Pretrained.ResNet18(head: false, download: true), photos.Classes.Length);
        model.Fit(training, new DetectionLoss(), epochs: 20);

        foreach (Detection found in model.Find(newPhotos)) {
            Console.WriteLine($"{photos.Classes[found.Class]} {found.Score:P0} at {string.Join(", ", found.Box)}");
        }
        #endregion
    }

    static void FindShapes(DetectionDataset photos, ITransform transform, Tensor newPhotos) {
        #region MaskDetector
        // photos comes from DetectionDataset.FromMasks or FromCoco.
        DataLoader training = new(photos.WithMasks(), 8, shuffle: true, transform: transform.OnBoxes(), collate: Collate.Boxes);
        MaskDetector model = new(new Detector(Pretrained.ResNet18(head: false, download: true), photos.Classes.Length));
        model.Fit(training, new MaskDetectionLoss(), epochs: 20, metrics: [MaskPrecision.AtHalf()]);

        foreach (Detection found in model.Find(newPhotos)) {
            Console.WriteLine($"{photos.Classes[found.Class]} {found.Score:P0} covers {found.Mask!.Sum().Item()} pixels");  // the mask is as large as the photo
        }
        #endregion
    }
}
