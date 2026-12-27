namespace Grove.Examples.Tests;

#region Module
// Two paths with different filters over the same image. AddChild makes the weights known to training and saving.
sealed class TwoPaths : Module {
    private readonly Conv2D fine, coarse;
    private readonly Dense head;

    public TwoPaths(int classes) {
        Remember(new { classes });  // lets ModelFile save the structure
        fine = AddChild(new Conv2D(8, 3, padding: 1));
        coarse = AddChild(new Conv2D(8, 7, padding: 3));
        head = AddChild(new Dense(classes));
    }

    protected override Tensor Run(Tensor input) {
        Tensor both = Activations.Relu(fine.Forward(input) + coarse.Forward(input));
        return head.Forward(both.Mean(-1).Mean(-1));
    }
}
#endregion

#region MultiModule
// A photo and a table row go in, a price and a kind come out.
sealed class HouseModel : MultiModule {
    private readonly Module photo, row, price, kind;

    public HouseModel() {
        photo = AddChild(Networks.Cnn(32), "photo");
        row = AddChild(new Dense(32), "row");
        price = AddChild(new Dense(1), "price");
        kind = AddChild(new Dense(4), "kind");
    }

    protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
        Tensor both = Tensor.Cat(1, photo.Forward(inputs["photo"]), row.Forward(inputs["row"]));
        return new Dictionary<string, Tensor> { ["price"] = price.Forward(both), ["kind"] = kind.Forward(both) };
    }
}
#endregion

public class NetworkExamples : Example {
    [Fact]
    public void OwnModules() {
        Assert.Equal([2, 5], new TwoPaths(5).Forward(Tensor.Rand(2, 3, 16, 16)).Shape);
        IReadOnlyDictionary<string, Tensor> outputs = new HouseModel().Forward(new Dictionary<string, Tensor> { ["photo"] = Tensor.Rand(2, 3, 32, 32), ["row"] = Tensor.Rand(2, 5) });
        Assert.Equal([2, 4], outputs["kind"].Shape);
    }

    [Fact]
    public void Stack() {
        #region Sequential
        Module model = new Sequential(
            new Dense(64), new Relu(), new Dropout(0.2f),
            new Dense(3));  // 3 classes, as raw scores

        Tensor scores = model.Forward(Tensor.Randn(8, 10));  // 8 samples with 10 numbers: [8, 3]
        #endregion
        Assert.Equal([8, 3], scores.Shape);
    }

    [Fact]
    public void Connected() {
        #region Dense
        Dense layer = new(4);  // 4 outputs; the inputs are counted at the first call
        Tensor output = layer.Forward(Tensor.Randn(8, 10));  // [8, 4], with 10 * 4 weights and 4 biases

        Dense withActivation = new(4, Activations.Relu);
        #endregion
        Assert.Equal([8, 4], output.Shape);
        Assert.Equal(44, layer.NamedParameters().Sum(weight => weight.Value.Shape.Aggregate(1, (a, b) => a * b)));
        Assert.True(withActivation.Forward(Tensor.Randn(8, 10)).Min().Item() >= 0);
    }

    [Fact]
    public void Filters() {
        #region Conv2D
        Tensor photos = Tensor.Rand(4, 3, 32, 32);  // 4 color photos

        Tensor same = new Conv2D(16, kernelSize: 3, padding: 1).Forward(photos);  // [4, 16, 32, 32]
        Tensor half = new Conv2D(16, kernelSize: 3, stride: 2, padding: 1).Forward(photos);  // [4, 16, 16, 16]
        #endregion
        Assert.Equal([4, 16, 32, 32], same.Shape);
        Assert.Equal([4, 16, 16, 16], half.Shape);
    }

    [Fact]
    public void Grow() {
        #region ConvTranspose2D
        Tensor small = Tensor.Rand(4, 16, 8, 8);
        Tensor large = new ConvTranspose2D(3, kernelSize: 2, stride: 2).Forward(small);  // [4, 3, 16, 16]
        #endregion
        Assert.Equal([4, 3, 16, 16], large.Shape);
    }

    [Fact]
    public void Pooling() {
        #region MaxPool2D
        Tensor image = Tensor.FromArray([1, 2, 5, 6, 3, 4, 7, 8, 0, 0, 1, 0, 0, 9, 0, 0], 1, 1, 4, 4);
        Tensor largest = new MaxPool2D(2).Forward(image);  // of each 2 by 2 square: 4, 8, 9, 1
        #endregion
        Check.Close([1, 1, 2, 2], [4, 8, 9, 1], largest);
    }

    [Fact]
    public void GlobalPooling() {
        #region GlobalAvgPool
        // Turns images of any size into one number per channel, ready for a Dense layer.
        Module head = new Sequential(new GlobalAvgPool(), new Dense(10));
        Tensor scores = head.Forward(Tensor.Rand(4, 64, 7, 9));  // [4, 10]
        #endregion
        Assert.Equal([4, 10], scores.Shape);
    }

    [Fact]
    public void Normalization() {
        #region BatchNorm
        // The usual order in a CNN. The bias would do nothing here, because the norm shifts the values itself.
        Module block = new Sequential(new Conv2D(32, 3, padding: 1, useBias: false), new BatchNorm(), new Relu());

        block.SetTraining(false);  // uses the averages from training, not those of the batch
        Tensor output = block.Forward(Tensor.Rand(1, 3, 32, 32));
        #endregion
        Assert.Equal([1, 32, 32, 32], output.Shape);
    }

    [Fact]
    public void LayerNormalization() {
        #region LayerNorm
        Tensor output = new LayerNorm().Forward(Tensor.FromArray([1, 2, 3, 100, 200, 300], 2, 3));
        // Both rows become about -1.22, 0, 1.22: every sample is handled on its own.
        #endregion
        Check.Close([-1.2247f, 0, 1.2247f, -1.2247f, 0, 1.2247f], output, 1e-3);
    }

    [Fact]
    public void Dropping() {
        #region Dropout
        Dropout dropout = new(0.5f);
        Tensor input = Tensor.Ones(1, 1000);

        dropout.SetTraining(true);
        Tensor training = dropout.Forward(input);  // about half are 0, the others 2, so the mean stays
        dropout.SetTraining(false);
        Tensor prediction = dropout.Forward(input);  // unchanged
        #endregion
        Assert.InRange(training.Eq(0).Mean().Item(), 0.4f, 0.6f);
        Check.Close(2, training.Max().Item());
        Check.Close(1, prediction.Min().Item());
    }

    [Fact]
    public void Lookup() {
        #region Embedding
        Embedding words = new(count: 1000, size: 32);  // 1000 known tokens with 32 numbers each
        Tensor tokens = Tensor.FromArray([5, 17, 5], 1, 3);  // one text of 3 tokens
        Tensor vectors = words.Forward(tokens);  // [1, 3, 32]; the first and the last are equal
        #endregion
        Assert.Equal([1, 3, 32], vectors.Shape);
        Check.Close(vectors.Slice(1, 0, 1).ToArray(), vectors.Slice(1, 2, 3));
    }

    [Fact]
    public void Sequences() {
        #region Lstm
        Tensor series = Tensor.Randn(8, 20, 5);  // 8 series, 20 points in time, 5 numbers each
        Lstm layer = new(64);
        Tensor states = layer.Forward(series);  // [8, 20, 64]: what it knows after each point
        Tensor last = states.Slice(1, 19, 20).Squeeze(1);  // [8, 64], for example for a Dense layer
        #endregion
        Assert.Equal([8, 20, 64], states.Shape);
        Assert.Equal([8, 64], last.Shape);
    }

    [Fact]
    public void Attend() {
        #region MultiHeadAttention
        Tensor text = Tensor.Randn(2, 10, 64);  // 2 texts, 10 tokens, 64 numbers each

        Tensor mixed = new MultiHeadAttention(64, heads: 4).Forward(text);  // every token looks at all others
        Tensor writing = new MultiHeadAttention(64, heads: 4, causal: true).Forward(text);  // only at earlier ones
        Tensor translated = new MultiHeadAttention(64, heads: 4).Forward(text, context: Tensor.Randn(2, 30, 64));  // at another text
        #endregion
        Assert.All(new[] { mixed, writing, translated }, output => Assert.Equal([2, 10, 64], output.Shape));
    }

    [Fact]
    public void Encoder() {
        #region TransformerEncoderLayer
        Module encoder = new Sequential(
            new Embedding(1000, 64), new SinusoidalEncoding(),
            new TransformerEncoderLayer(64, heads: 4, dropout: 0.1f),
            new TransformerEncoderLayer(64, heads: 4, dropout: 0.1f));

        Tensor output = encoder.Forward(Tensor.Zeros(2, 10));  // 2 texts of 10 token ids: [2, 10, 64]
        #endregion
        Assert.Equal([2, 10, 64], output.Shape);
    }

    [Fact]
    public void Shortcut() {
        #region Residual
        // The block only has to learn the difference, so deep networks stay trainable. Input and output need the same shape.
        Module block = new Residual(new Sequential(new LayerNorm(), new Dense(64), new Gelu(), new Dense(64)));
        Tensor output = block.Forward(Tensor.Randn(8, 64));  // [8, 64]
        #endregion
        Assert.Equal([8, 64], output.Shape);
    }

    [Fact]
    public void Copies() {
        #region Repeat
        // 6 blocks with their own weights. The function is needed because every copy is made anew.
        Module deep = new Repeat(6, () => new Residual(new Sequential(new LayerNorm(), new Dense(32), new Gelu())));
        Tensor output = deep.Forward(Tensor.Randn(8, 32));
        #endregion
        Assert.Equal([8, 32], output.Shape);
        Assert.True(deep.NamedParameters().Count() >= 24);
    }

    [Fact]
    public void AnyFunction() {
        #region Lambda
        Module model = new Sequential(new Lambda(input => input.Clamp(0, 1)), new Dense(3));
        // ModelFile cannot save a function. Write a small Module class if the model must be saved with its structure.
        #endregion
        Assert.Equal([2, 3], model.Forward(Tensor.Randn(2, 4)).Shape);
    }

    [Fact]
    public void Nodes() {
        #region GraphConv
        // Three people in a row who know their neighbours: 0 - 1 - 2
        Tensor knows = Tensor.FromArray([0, 1, 0, 1, 0, 1, 0, 1, 0], 3, 3);
        Tensor people = Tensor.Randn(3, 8);  // 8 numbers about each

        Tensor output = new GraphConv(16, knows).Forward(people);  // [3, 16], mixed with what the neighbours have
        #endregion
        Assert.Equal([3, 16], output.Shape);
    }

    [Fact]
    public void SeveralExperts() {
        #region MixtureOfExperts
        // Each token goes to 2 of 4 experts.
        MixtureOfExperts layer = new(expertCount: 4, topCount: 2, () => new Sequential(new Dense(128), new Gelu(), new Dense(64)));
        Tensor output = layer.Forward(Tensor.Randn(2, 10, 64));

        Tensor? balance = layer.AuxiliaryLoss;  // add a little of it to the loss, or few experts do all the work
        #endregion
        Assert.Equal([2, 10, 64], output.Shape);
        Assert.NotNull(balance);
    }

    [Fact]
    public void Smaller() {
        #region Compression
        Module model = Networks.Mlp([256, 256], 10);
        model.Build(Tensor.Zeros(1, 100));
        long before = model.ByteCount();

        model.Quantize(NumberType.Int8);  // after training: packed weights cannot be trained
        long after = model.ByteCount();  // a little more than a quarter
        #endregion
        Assert.InRange((double) after / before, 0.24, 0.32);
    }
}
