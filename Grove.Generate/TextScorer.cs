using System.Text.Json;
using Grove.Core;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Text;

namespace Grove.Generate;

/// <summary>A published model with ready-made classes, with its tokenizer. Rerankers read a question together with a text and tell how well they fit. Classifiers sort texts, or pairs of texts, into the classes that they were trained for.</summary>
/// <remarks>Reading both texts together is more exact than comparing the vectors of <see cref="TextEncoder"/>, but much slower, because nothing can be prepared. So let the encoder find some texts first and sort only these. To train classes of your own, use <see cref="TextClassifier"/>. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="TextScorer" /><para>With classes:</para><code source="Grove.Examples.Tests/TextExamples.cs" region="TextScorerClasses" /></example>
public sealed class TextScorer {
    private readonly Func<Tensor, Tensor, Tensor> head;
    private readonly EncoderPlan plan;
    private readonly int[] start, end;
    private readonly bool isIndependent;

    private TextScorer(TokenEncoder network, JsonTokenizer tokenizer, EncoderPlan plan, Func<Tensor, Tensor, Tensor> head, string[] labels, bool isIndependent) {
        Network = network;
        Tokenizer = tokenizer;
        Labels = labels;
        this.plan = plan;
        this.head = head;
        this.isIndependent = isIndependent;
        (start, end) = TextEncoder.Around(tokenizer, plan);
    }

    /// <summary>The network without its last layers.</summary>
    public TokenEncoder Network { get; }

    /// <summary>Its tokenizer.</summary>
    public JsonTokenizer Tokenizer { get; }

    /// <summary>Names of the classes. A reranker has only one.</summary>
    public IReadOnlyList<string> Labels { get; }

    /// <summary>Most tokens per text, or for both texts of a pair together. Longer texts lose their end.</summary>
    public int MaxLength => plan.Options.MaxLength;

    /// <summary>Loads a model from a folder as on Hugging Face, with config.json, tokenizer.json and model.safetensors.</summary>
    /// <param name="folder">Folder with the files. Models of the types bert, roberta, xlm-roberta, electra, distilbert, deberta-v2 and modernbert are supported.</param>
    /// <param name="type">Number type for the weights, or null for 32-bit floats. The last layers always keep these.</param>
    /// <returns>The model.</returns>
    public static TextScorer Load(string folder, NumberType? type = null) {
        string configPath = Path.Combine(folder, "config.json");
        using JsonDocument config = LanguageModel.Read(configPath);
        ModelSettings settings = new(config.RootElement, configPath);
        HeadPlan last = settings.Choose(EncoderFamilies.Heads)(settings);
        EncoderPlan plan = EncoderFamilies.All[settings.Type](settings);
        settings.Expect("problem_type", "scores of the kind", "single_label_classification", "multi_label_classification", "regression");
        settings.Check();
        Dictionary<string, WeightSource> tensors = LanguageModel.Tensors(folder);
        Func<Tensor, Tensor> dense = TextEncoder.CreateDense(tensors, last.Dense, folder), output = TextEncoder.CreateDense(tensors, last.Output, folder);
        Func<Tensor, Tensor> norm = values => values;
        if (last.Norm is not null) {
            if (!tensors.TryGetValue(last.Norm + ".weight", out WeightSource? scale)) {
                throw new InvalidDataException($"{folder} has no weights for a norm that the model needs ({last.Norm}.weight).");
            }
            Tensor scales = scale.Read(), shifts = tensors.TryGetValue(last.Norm + ".bias", out WeightSource? shift) ? shift.Read() : Tensor.Zeros(scale.Shape);
            norm = values => Norms.LayerNorm(values, scales, shifts, plan.Options.NormEpsilon ?? 1e-5f);
        }
        int classes = tensors[last.Output + ".weight"].Shape[0];
        string[] labels = [.. Enumerable.Range(0, classes).Select(index => settings.Part("id2label") is { ValueKind: JsonValueKind.Object } names && names.TryGetProperty($"{index}", out JsonElement name) ? name.GetString() ?? $"{index}" : $"{index}")];
        return new TextScorer(TextEncoder.CreateNetwork(plan, tensors, folder, type), JsonTokenizer.Load(Path.Combine(folder, "tokenizer.json")), plan,
                              (hidden, mask) => output(norm(last.Activation(dense(TextEncoder.Pool(last.Pooling, hidden, mask))))), labels, settings.Text("problem_type") is "multi_label_classification");
    }

    /// <summary>Tells how well each text fits a question.</summary>
    /// <param name="question">The question, or another text to compare with.</param>
    /// <param name="texts">The texts.</param>
    /// <param name="batchSize">Texts at a time.</param>
    /// <returns>One score per text. A higher one fits better. The numbers have no fixed limits, and those of two models cannot be compared.</returns>
    /// <exception cref="InvalidOperationException">The model has classes instead of one score.</exception>
    public float[] Score(string question, IReadOnlyList<string> texts, int batchSize = 32)
        => Labels.Count is 1 ? Run([.. texts.Select(text => Pair(question, text))], batchSize)
            : throw new InvalidOperationException($"This model does not give one score, but the classes {string.Join(", ", Labels)}. Use Classify.");

    /// <summary>Sorts texts into the classes of the model.</summary>
    /// <param name="texts">The texts.</param>
    /// <param name="others">A second text for each, for models that compare two, such as whether one follows from the other. Null for models that read one.</param>
    /// <param name="batchSize">Texts at a time.</param>
    /// <returns>Chances shaped [texts, classes], in the order of <see cref="Labels"/>. In each row they add up to 1, except for models where several classes can be true at once.</returns>
    /// <exception cref="InvalidOperationException">The model has only one score.</exception>
    public Tensor Classify(IReadOnlyList<string> texts, IReadOnlyList<string>? others = null, int batchSize = 32) {
        if (Labels.Count is 1) {
            throw new InvalidOperationException("This model has no classes, but one score for two texts. Use Score.");
        }
        if (others is not null && others.Count != texts.Count) {
            throw new ArgumentException($"There are {texts.Count} texts, but {others.Count} others.", nameof(others));
        }
        float[] scores = Run([.. texts.Select((text, i) => others is null ? Single(text) : Pair(text, others[i]))], batchSize);
        using IDisposable pause = Autograd.NoGrad();
        Tensor all = Tensor.FromArray(scores, texts.Count, Labels.Count);
        return isIndependent ? Activations.Sigmoid(all) : Activations.Softmax(all, -1);
    }

    private (int[] Tokens, int[] Segments) Single(string text) {
        int[] tokens = [.. start, .. Tokenizer.Encode(text).Take(MaxLength - start.Length - end.Length), .. end];
        return (tokens, new int[tokens.Length]);
    }

    private (int[] Tokens, int[] Segments) Pair(string first, string second) => Tokenizer.EncodePair(first, second, MaxLength);

    /// <summary>Scores of all classes, one text after the other.</summary>
    private float[] Run((int[] Tokens, int[] Segments)[] texts, int batchSize) {
        ArgumentOutOfRangeException.ThrowIfZero(texts.Length);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        float[] scores = new float[texts.Length * Labels.Count];
        using IDisposable pause = Autograd.NoGrad();
        // Texts of a similar length go together, so that little is spent on padding.
        foreach (int[] batch in Enumerable.Range(0, texts.Length).OrderByDescending(i => texts[i].Tokens.Length).Chunk(batchSize)) {
            TokenBatch input = TextBatches.Pad([.. batch.Select(i => texts[i].Tokens)], plan.PaddingId);
            Tensor? segments = plan.Options.Segments < 2 ? null : TextBatches.Pad([.. batch.Select(i => texts[i].Segments)], 0).Tokens;
            float[] found = head(Network.Encode(input.Tokens, segments, input.Mask), input.Mask).ToArray();
            foreach ((int row, int text) in batch.Index()) {
                found.AsSpan(row * Labels.Count, Labels.Count).CopyTo(scores.AsSpan(text * Labels.Count));
            }
        }
        return scores;
    }
}
