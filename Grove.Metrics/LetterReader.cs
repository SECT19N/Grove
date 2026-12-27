using Grove.Core;

namespace Grove.Metrics;

/// <summary>Turns text into numbers for <c>CtcLoss</c>, and the output of a speech model back into text. Number 0 means "no letter", and the letters start at 1.</summary>
/// <remarks>Use it with a <c>SpeechReader</c> and <c>CtcLoss</c>. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/MetricExamples.cs" region="LetterReader" /></example>
public sealed class LetterReader {
    private readonly string letters;

    /// <summary>Creates the reader.</summary>
    /// <param name="letters">All letters that can occur, each once. Include the space if texts have several words.</param>
    public LetterReader(string letters = " abcdefghijklmnopqrstuvwxyz'") {
        if (letters.Length is 0 || letters.Distinct().Count() != letters.Length) {
            throw new ArgumentException("Give each letter once, and at least one.", nameof(letters));
        }
        this.letters = letters;
    }

    /// <summary>Number of letters, without the "no letter".</summary>
    public int LetterCount => letters.Length;

    /// <summary>Turns a text into a target.</summary>
    /// <param name="text">Text of known letters.</param>
    /// <returns>One number per letter. Join them with Collate.Pad(targetValue: -1).</returns>
    public Tensor Encode(string text) => Tensor.FromArray([.. text.Select(letter => letters.IndexOf(letter) is int index and >= 0 ? index + 1f
        : throw new ArgumentException($"The letter '{letter}' is not one of \"{letters}\".", nameof(text)))], text.Length);

    /// <summary>Turns numbers back into text.</summary>
    /// <param name="numbers">Numbers of letters. All others are left out.</param>
    /// <returns>The text.</returns>
    public string Decode(IEnumerable<int> numbers) => string.Concat(numbers.Where(number => number > 0 && number <= letters.Length).Select(number => letters[number - 1]));

    /// <summary>Reads the most likely letter at each step. Repeated letters without a gap count once.</summary>
    /// <param name="scores">Model output, [batch, steps, letters + 1].</param>
    /// <returns>One text per sample.</returns>
    public string[] Read(Tensor scores) {
        int steps = scores.Size(1);
        float[] best = scores.Argmax(2).ToArray();
        return [.. Enumerable.Range(0, scores.Size(0)).Select(sample => Decode(Enumerable.Range(sample * steps, steps).Where(step => step == sample * steps || best[step] != best[step - 1]).Select(step => (int) best[step])))];
    }

    /// <summary>Looks for the most likely text. It follows several texts at once and adds up all ways to say each. Slower than <see cref="Read"/>, and a little better.</summary>
    /// <param name="logProbabilities">Model output, [batch, steps, letters + 1], as logarithms of probabilities.</param>
    /// <param name="width">Number of texts to follow.</param>
    /// <returns>One text per sample.</returns>
    public string[] ReadCarefully(Tensor logProbabilities, int width = 16) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        int steps = logProbabilities.Size(1), choices = logProbabilities.Size(2);
        float[] values = logProbabilities.ToArray();
        return [.. Enumerable.Range(0, logProbabilities.Size(0)).Select(sample => Search(values.AsSpan(sample * steps * choices, steps * choices), choices, width))];
    }

    private string Search(ReadOnlySpan<float> values, int choices, int width) {
        // For each text: the chance that its last step was "no letter", and that it was its last letter. Only after a gap can the same letter come twice.
        Dictionary<string, (double Gap, double Letter)> texts = new() { [""] = (0, double.NegativeInfinity) };
        for (int step = 0; step < values.Length / choices; step++) {
            ReadOnlySpan<float> row = values.Slice(step * choices, choices);
            Dictionary<string, (double Gap, double Letter)> next = [];
            foreach ((string text, (double gap, double letter)) in texts) {
                double both = Add(gap, letter);
                Grow(text, both + row[0], double.NegativeInfinity);
                for (int choice = 1; choice < choices; choice++) {
                    char added = letters[choice - 1];
                    bool repeats = text.Length > 0 && text[^1] == added;
                    if (repeats) {
                        Grow(text, double.NegativeInfinity, letter + row[choice]);
                    }
                    Grow(text + added, double.NegativeInfinity, (repeats ? gap : both) + row[choice]);
                }
            }
            texts = next.OrderByDescending(entry => Add(entry.Value.Gap, entry.Value.Letter)).Take(width).ToDictionary(entry => entry.Key, entry => entry.Value);

            void Grow(string text, double gap, double letter) {
                (double oldGap, double oldLetter) = next.TryGetValue(text, out (double, double) old) ? old : (double.NegativeInfinity, double.NegativeInfinity);
                next[text] = (Add(oldGap, gap), Add(oldLetter, letter));
            }
        }
        return texts.MaxBy(entry => Add(entry.Value.Gap, entry.Value.Letter)).Key;
    }

    /// <summary>The logarithm of the sum of two probabilities that are given as logarithms.</summary>
    static double Add(double a, double b) => double.IsNegativeInfinity(a) ? b : double.IsNegativeInfinity(b) ? a : Math.Max(a, b) + Math.Log(1 + Math.Exp(-Math.Abs(a - b)));
}

/// <summary>Share of wrong words or letters of a speech model, over all texts together. Lower is better, and more than 1 is possible.</summary>
public sealed class ReadingErrors : Metric {
    private readonly LetterReader reader;
    private readonly bool ofWords;
    private long wrong;
    private long total;

    private ReadingErrors(LetterReader reader, bool ofWords) {
        this.reader = reader;
        this.ofWords = ofWords;
    }

    /// <summary>Word error rate.</summary>
    /// <param name="reader">Knows the letters.</param>
    /// <returns>The metric.</returns>
    public static ReadingErrors Words(LetterReader reader) => new(reader, ofWords: true);

    /// <summary>Letter error rate.</summary>
    /// <param name="reader">Knows the letters.</param>
    /// <returns>The metric.</returns>
    public static ReadingErrors Letters(LetterReader reader) => new(reader, ofWords: false);

    /// <inheritdoc/>
    public override string Name => ofWords ? "word errors" : "letter errors";

    /// <inheritdoc/>
    public override void Reset() => (wrong, total) = (0, 0);

    /// <inheritdoc/>
    public override void Update(Tensor prediction, Tensor target) {
        string[] read = reader.Read(prediction);
        float[][] wanted = [.. target.ToArray().Chunk(target.Size(1))];
        for (int sample = 0; sample < read.Length; sample++) {
            string truth = reader.Decode(wanted[sample].Select(number => (int) number));
            string[] truthParts = Parts(truth);
            wrong += SpeechMetrics.Levenshtein(Parts(read[sample]), truthParts);
            total += truthParts.Length;
        }
    }

    /// <inheritdoc/>
    public override double Compute() => total is 0 ? double.NaN : (double) wrong / total;

    private string[] Parts(string text) => ofWords ? text.Split(' ', StringSplitOptions.RemoveEmptyEntries) : [.. text.Select(letter => letter.ToString())];
}
