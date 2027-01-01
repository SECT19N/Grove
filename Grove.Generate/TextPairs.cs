using Grove.Core;
using Grove.Data;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate;

/// <summary>The whole way from tokens to one vector per text: a network, and the steps after it, such as the average, dense layers, and the length 1.</summary>
/// <remarks>You get one from <see cref="TextEncoder.Vectors"/>. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
public sealed class TextVectors : Module {
    /// <summary>Puts the steps together.</summary>
    /// <param name="network">Finds a vector for each token.</param>
    /// <param name="pooling">How these become one vector.</param>
    /// <param name="steps">What changes that vector afterwards, in this order.</param>
    public TextVectors(TokenEncoder network, TextPooling pooling, params Module[] steps) {
        Network = AddChild(network, "network");
        Pooling = pooling;
        Steps = [.. steps.Select((step, i) => AddChild(step, $"step{i}"))];
    }

    /// <summary>The network.</summary>
    public TokenEncoder Network { get; }

    /// <summary>How the vectors of all tokens become one.</summary>
    public TextPooling Pooling { get; }

    /// <summary>What changes the vector of a text afterwards.</summary>
    public IReadOnlyList<Module> Steps { get; }

    /// <summary>Whether all vectors get the length 1.</summary>
    public bool Normalizes => Steps.LastOrDefault() is UnitLength;

    /// <summary>Finds one vector per text.</summary>
    /// <param name="tokens">Token ids, [texts, time].</param>
    /// <param name="mask">1 for real tokens and 0 for padding, shaped like the tokens. Some models fill up with a token that also ends a text, so its id does not tell.</param>
    /// <returns>Vectors shaped [texts, features].</returns>
    public Tensor Encode(Tensor tokens, Tensor mask) => Steps.Aggregate(TextEncoder.Pool(Pooling, Network.Encode(tokens, mask: mask), mask), (vectors, step) => step.Forward(vectors));

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Encode(input, Network.Keep(input));
}

/// <summary>Gives each vector the length 1, so that only its direction counts.</summary>
public sealed class UnitLength : Module {
    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Of(input);

    internal static Tensor Of(Tensor vectors) => vectors / (vectors.Square().Sum(-1, keepDim: true).Sqrt() + 1e-12f);
}

/// <summary>A published dense layer that changes the finished vector, often to another size.</summary>
sealed class VectorDense : Module {
    private readonly Parameter weights;
    private readonly Parameter? offset;
    private readonly Func<Tensor, Tensor> activation;

    public VectorDense(Tensor weights, Tensor? offset, Func<Tensor, Tensor> activation, string folder) {
        this.weights = AddParameter("weights", weights, outputsLast: true);
        this.offset = offset is null ? null : AddParameter("offset", offset);
        this.activation = activation;
        Folder = folder;
    }

    /// <summary>Name of its folder inside that of the model.</summary>
    public string Folder { get; }

    /// <summary>The weights under their published names.</summary>
    public Dictionary<string, Tensor> Published() {
        if (Adapters().Any()) {
            throw new NotSupportedException($"{Folder} has adapters. Call Adapters.Merge(encoder.Vectors) before saving.");
        }
        Dictionary<string, Tensor> own = new() { ["linear.weight"] = weights.Value.Detach().T };
        if (offset is not null) {
            own["linear.bias"] = offset.Value.Detach();
        }
        return own;
    }

    protected override Tensor Run(Tensor input) {
        Tensor changed = input.MatMul(weights.Value);
        return activation(offset is null ? changed : changed + offset.Value);
    }
}

/// <summary>Pairs of texts that belong together, ready for training a <see cref="TextEncoder"/>.</summary>
/// <remarks>Give <see cref="Join"/> to the <see cref="DataLoader"/>, because texts have different lengths. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="TextPairs" /></example>
public sealed class TextPairs : IDataset<Sample> {
    internal const string First = "first", Second = "second", FirstMask = "first mask", SecondMask = "second mask", FirstText = "first text", SecondText = "second text";
    private readonly TextEncoder encoder;
    private readonly int[][] first, second;
    private readonly int[] firstIds, secondIds;

    /// <summary>Turns the texts into tokens.</summary>
    /// <param name="encoder">The model to train.</param>
    /// <param name="pairs">Pairs of texts.</param>
    /// <param name="prompt">Name of an instruction of the model for the first texts, or null for its usual one.</param>
    public TextPairs(TextEncoder encoder, IReadOnlyList<(string First, string Second)> pairs, string? prompt = null) {
        this.encoder = encoder;
        string front = encoder.PromptOf(prompt), usual = encoder.PromptOf(null);
        first = [.. pairs.Select(pair => encoder.Encode(front + pair.First))];
        second = [.. pairs.Select(pair => encoder.Encode(usual + pair.Second))];
        firstIds = Numbered(pairs.Select(pair => pair.First));
        secondIds = Numbered(pairs.Select(pair => pair.Second));
    }

    /// <inheritdoc/>
    public int Count => first.Length;

    /// <inheritdoc/>
    public Sample this[int index] => new MultiSample(new Dictionary<string, Tensor> { [First] = Row(first[index]), [Second] = Row(second[index]) },
                                                     new Dictionary<string, Tensor> { [FirstText] = Tensor.Full(firstIds[index]), [SecondText] = Tensor.Full(secondIds[index]) });

    /// <summary>Joins samples to a batch. All texts are filled up to the length of the longest one.</summary>
    /// <param name="samples">Samples of this dataset.</param>
    /// <returns>The batch.</returns>
    public Sample Join(IReadOnlyList<Sample> samples) {
        MultiSample[] own = [.. samples.Cast<MultiSample>()];
        TokenBatch questions = Tokens(First), answers = Tokens(Second);
        return new MultiSample(new Dictionary<string, Tensor> { [First] = questions.Tokens, [FirstMask] = questions.Mask, [Second] = answers.Tokens, [SecondMask] = answers.Mask },
                               new Dictionary<string, Tensor> { [FirstText] = Ids(FirstText), [SecondText] = Ids(SecondText) });

        TokenBatch Tokens(string name) => encoder.Batch([.. own.Select(sample => Array.ConvertAll(sample.Inputs[name].ToArray(), id => (int) id))]);
        Tensor Ids(string name) => Tensor.Stack(0, Array.ConvertAll(own, sample => sample.Targets[name]));
    }

    static Tensor Row(int[] tokens) => Tensor.FromArray(Array.ConvertAll(tokens, id => (float) id), tokens.Length);

    /// <summary>The same number for the same text.</summary>
    static int[] Numbered(IEnumerable<string> texts) {
        Dictionary<string, int> known = [];
        return [.. texts.Select(text => known.TryGetValue(text, out int id) ? id : known[text] = known.Count)];
    }
}

/// <summary>Runs the same network on both texts of each pair from <see cref="TextPairs"/>.</summary>
public sealed class TextPairNetwork : MultiModule {
    private readonly TextVectors vectors;

    /// <summary>Creates the network.</summary>
    /// <param name="vectors">The part to train, such as <see cref="TextEncoder.Vectors"/>. It is changed in place.</param>
    public TextPairNetwork(TextVectors vectors) => this.vectors = AddChild(vectors, "vectors");

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) => new Dictionary<string, Tensor> {
        [TextPairs.First] = vectors.Encode(inputs[TextPairs.First], inputs[TextPairs.FirstMask]), [TextPairs.Second] = vectors.Encode(inputs[TextPairs.Second], inputs[TextPairs.SecondMask])
    };
}

/// <summary>Asks for each first text which of the second texts of the batch belongs to it. The same text in several pairs never counts as a wrong answer.</summary>
public sealed class TextPairLoss : NamedLoss {
    private readonly float temperature;

    /// <summary>Creates the loss.</summary>
    /// <param name="temperature">Lower values focus on the hardest pairs.</param>
    public TextPairLoss(float temperature = 0.05f) => this.temperature = temperature;

    /// <inheritdoc/>
    public override Tensor Compute(IReadOnlyDictionary<string, Tensor> predictions, IReadOnlyDictionary<string, Tensor> targets) {
        Tensor first = targets[TextPairs.FirstText], second = targets[TextPairs.SecondText];
        Tensor alsoRight = Same(first).Maximum(Same(second)) * (1f - Tensor.Eye(first.Size(0)));
        return Losses.InfoNce(predictions[TextPairs.First], predictions[TextPairs.Second], temperature, alsoRight);

        static Tensor Same(Tensor ids) => ids.Reshape(-1, 1).Eq(ids.Reshape(1, -1));
    }
}
