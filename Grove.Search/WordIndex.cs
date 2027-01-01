using System.Text.RegularExpressions;
using Grove.IO;

namespace Grove.Search;

/// <summary>Finds texts by their words, without any model (BM25). Rare words count more, and so do short texts.</summary>
/// <remarks>Use it for names, part numbers and other exact words, which a search by meaning often misses. Join both with <see cref="SearchHits.Combine"/>. More in the <see href="https://sect19n.github.io/Grove/guides/search.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/SearchExamples.cs" region="WordIndex" /></example>
public sealed partial class WordIndex : SearchIndex {
    /// <summary>How soon a word that appears often in a text stops counting more.</summary>
    const double Repeats = 1.2;

    /// <summary>How much long texts are held back, between 0 and 1.</summary>
    const double ByLength = 0.75;

    private readonly Func<string, IEnumerable<string>> wordsOf;
    private readonly Dictionary<string, int> numbers = [];
    private readonly WordLists lists = new();
    private double[]? lengths;

    /// <summary>Creates an empty index.</summary>
    /// <param name="wordsOf">Cuts a text into words, or null for <see cref="Words"/>. Give your own for languages without spaces between words, or to bring words to their basic form.</param>
    public WordIndex(Func<string, IEnumerable<string>>? wordsOf = null) => this.wordsOf = wordsOf ?? Words;

    /// <summary>Adds texts.</summary>
    /// <param name="texts">The texts.</param>
    /// <param name="ids">Ids of your own, or null to count on from the largest one.</param>
    /// <returns>The ids of the new entries.</returns>
    public IReadOnlyList<int> Add(IReadOnlyList<string> texts, IReadOnlyList<int>? ids = null) {
        CheckNew(texts, ids);
        string[][] words = [.. texts.Select(text => wordsOf(text).ToArray())];        // all of them first, so that an error changes nothing
        foreach ((int i, string[] own) in words.Index()) {
            (int Word, int Count)[] counted = [.. own.CountBy(word => word).Select(entry => (NumberOf(entry.Key), entry.Value))];
            lists.Add(Rows + i, new SparseVector([.. counted.Select(entry => entry.Word)], [.. counted.Select(entry => (float) entry.Count)]));
        }
        lengths = null;
        return AddEntries(texts, ids);
    }

    /// <summary>Finds the texts that fit the words of a question best.</summary>
    /// <param name="question">The question.</param>
    /// <param name="count">Most results to return.</param>
    /// <returns>The results, best first. Texts without a word in common are left out.</returns>
    public IReadOnlyList<SearchHit> Search(string question, int count = 10) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        double[] sizes = lengths ??= lists.Totals(Rows);
        double usual = Enumerable.Range(0, Rows).Where(row => !IsGap(row)).Sum(row => sizes[row]) / Math.Max(1, Count);
        RowScores scores = new(Rows);
        foreach ((string word, int times) in wordsOf(question).CountBy(word => word)) {
            if (!numbers.TryGetValue(word, out int number)) {
                continue;
            }
            (int Row, float Value)[] holders = [.. lists.Of(number).Where(entry => !IsGap(entry.Row))];
            double rarity = Math.Log(1 + (Count - holders.Length + 0.5) / (holders.Length + 0.5));
            foreach ((int row, float inText) in holders) {
                scores.Add(row, (float) (times * rarity * inText * (Repeats + 1) / (inText + Repeats * (1 - ByLength + ByLength * sizes[row] / usual))));
            }
        }
        return Results(scores.Best(count, IsGap, IdOf));
    }

    /// <summary>Cuts a text into words in small letters. Words with a dash, dot, slash or apostrophe inside, such as AB-1234, also count as a whole, written without it. So AB1234 finds them too.</summary>
    /// <param name="text">The text.</param>
    /// <returns>The words, in their order.</returns>
    public static IEnumerable<string> Words(string text) {
        foreach (Match match in WordPattern().Matches(text.ToLowerInvariant())) {
            CaptureCollection parts = match.Groups["part"].Captures;
            foreach (Capture part in parts) {
                yield return part.Value;
            }
            if (parts.Count > 1) {
                yield return string.Concat(parts.Select(part => part.Value));
            }
        }
    }

    /// <summary>Reads an index that <see cref="SearchIndex.Save"/> wrote.</summary>
    /// <param name="path">The file.</param>
    /// <param name="wordsOf">The same function that the index was made with, or null for <see cref="Words"/>.</param>
    /// <returns>The index.</returns>
    public static WordIndex Load(string path, Func<string, IEnumerable<string>>? wordsOf = null) => Read(path, _ => new WordIndex(wordsOf), (index, file) => {
        string[] vocabulary = file.Texts("vocabulary");
        foreach ((int number, string word) in vocabulary.Index()) {
            file.Check(index.numbers.TryAdd(word, number), $"the word '{word}' is there twice");
        }
        index.lists.Load(file, index.Rows);
    });

    private int NumberOf(string word) {
        if (!numbers.TryGetValue(word, out int number)) {
            numbers[word] = number = numbers.Count;
        }
        return number;
    }

    private protected override void Keep(int[] kept) {
        lists.Keep(kept);
        lengths = null;
    }

    private protected override void Write(Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes) {
        StoreTexts(arrays, "vocabulary", [.. numbers.OrderBy(entry => entry.Value).Select(entry => entry.Key)]);
        lists.Write(arrays);
    }

    [GeneratedRegex(@"(?<part>[\p{L}\p{M}\p{N}]+)(?:[-_./'’](?<part>[\p{L}\p{M}\p{N}]+))*")]
    private static partial Regex WordPattern();
}
