using System.Runtime.InteropServices;
using Grove.Core;
using Grove.IO;

namespace Grove.Search;

/// <summary>A vector that is 0 nearly everywhere, stored as the places that are not. For texts, each place stands for a word.</summary>
/// <param name="Places">The places, each at most once.</param>
/// <param name="Values">The number at each of these places.</param>
public sealed record SparseVector(IReadOnlyList<int> Places, IReadOnlyList<float> Values);

/// <summary>Finds entries that share words with a question, where each word has a weight. It looks only at entries that hold one of them.</summary>
/// <remarks>Use it for models that give each word of a text a weight, such as SPLADE. To search for words without a model, use <see cref="WordIndex"/>. More in the <see href="https://sect19n.github.io/Grove/guides/search.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/SearchExamples.cs" region="SparseIndex" /></example>
public sealed class SparseIndex : SearchIndex {
    private readonly WordLists lists = new();

    /// <summary>Adds entries. Nothing changes if one of them does not fit.</summary>
    /// <param name="texts">What to return with a find.</param>
    /// <param name="vectors">One vector per entry.</param>
    /// <param name="ids">Ids of your own, or null to count on from the largest one.</param>
    /// <returns>The ids of the new entries.</returns>
    public IReadOnlyList<int> Add(IReadOnlyList<string> texts, IReadOnlyList<SparseVector> vectors, IReadOnlyList<int>? ids = null) {
        if (vectors.Count != texts.Count) {
            throw new ArgumentException($"There are {texts.Count} texts, but {vectors.Count} vectors.", nameof(vectors));
        }
        foreach (SparseVector vector in vectors) {
            Check(vector, nameof(vectors));
        }
        CheckNew(texts, ids);
        foreach ((int i, SparseVector vector) in vectors.Index()) {
            lists.Add(Rows + i, vector);
        }
        return AddEntries(texts, ids);
    }

    /// <summary>Finds the entries with the largest sum of products of their weights and those of the question.</summary>
    /// <param name="question">The words of the question with their weights.</param>
    /// <param name="count">Most results to return.</param>
    /// <returns>The results, best first. Entries without a word in common are left out.</returns>
    public IReadOnlyList<SearchHit> Search(SparseVector question, int count = 10) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        Check(question, nameof(question));
        RowScores scores = new(Rows);
        foreach ((int place, float weight) in question.Places.Zip(question.Values)) {
            foreach ((int row, float value) in lists.Of(place)) {
                scores.Add(row, weight * value);
            }
        }
        return Results(scores.Best(count, IsGap, IdOf));
    }

    /// <summary>Reads an index that <see cref="SearchIndex.Save"/> wrote.</summary>
    /// <param name="path">The file.</param>
    /// <returns>The index.</returns>
    public static SparseIndex Load(string path) => Read(path, _ => new SparseIndex(), (index, file) => index.lists.Load(file, index.Rows));

    static void Check(SparseVector vector, string name) {
        if (vector.Places.Count != vector.Values.Count || vector.Places.Any(place => place < 0) || vector.Places.Distinct().Count() != vector.Places.Count || !vector.Values.All(float.IsFinite)) {
            throw new ArgumentException("A sparse vector needs one finite value for each place, and no place twice or below 0.", name);
        }
    }

    private protected override void Keep(int[] kept) => lists.Keep(kept);

    private protected override void Write(Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes) => lists.Write(arrays);
}

/// <summary>For each word, the rows that hold it, with a number for each. Both kinds of search by words are built on it.</summary>
sealed class WordLists {
    private readonly Dictionary<int, (List<int> Rows, List<float> Values)> lists = [];

    /// <summary>Adds the words of a row. Rows must come in rising order.</summary>
    public void Add(int row, SparseVector vector) {
        foreach ((int word, float value) in vector.Places.Zip(vector.Values)) {
            if (value is 0) {
                continue;
            }
            if (!lists.TryGetValue(word, out (List<int> Rows, List<float> Values) list)) {
                lists[word] = list = ([], []);
            }
            list.Rows.Add(row);
            list.Values.Add(value);
        }
    }

    public IEnumerable<(int Row, float Value)> Of(int word) => lists.TryGetValue(word, out (List<int> Rows, List<float> Values) list) ? list.Rows.Zip(list.Values) : [];

    /// <summary>Sum of the values of each row.</summary>
    public double[] Totals(int rows) {
        double[] totals = new double[rows];
        foreach ((List<int> own, List<float> values) in lists.Values) {
            for (int i = 0; i < own.Count; i++) {
                totals[own[i]] += values[i];
            }
        }
        return totals;
    }

    public void Keep(int[] kept) {
        Dictionary<int, int> place = kept.Index().ToDictionary(entry => entry.Item, entry => entry.Index);
        foreach ((int word, (List<int> Rows, List<float> Values) list) in lists.ToArray()) {
            (int Row, float Value)[] left = [.. list.Rows.Zip(list.Values).Where(entry => place.ContainsKey(entry.First)).Select(entry => (place[entry.First], entry.Second))];
            if (left.Length is 0) {
                lists.Remove(word);
            } else {
                lists[word] = ([.. left.Select(entry => entry.Row)], [.. left.Select(entry => entry.Value)]);
            }
        }
    }

    public void Write(Dictionary<string, StoredArray> arrays) {
        int[] words = [.. lists.Keys.Order()];
        Store("words", "I32", words);
        Store("counts", "I32", [.. words.Select(word => lists[word].Rows.Count)]);
        // Long lists are written in pieces of whole words, because one array cannot hold more than 2 GB.
        int piece = 0;
        List<int> rows = [];
        List<float> values = [];
        foreach (int word in words) {
            rows.AddRange(lists[word].Rows);
            values.AddRange(lists[word].Values);
            if (rows.Count > 1 << 24) {
                Flush();
            }
        }
        Flush();

        void Flush() {
            Store($"rows.{piece}", "I32", [.. rows]);
            Store($"values.{piece++}", "F32", [.. values]);
            rows.Clear();
            values.Clear();
        }

        void Store<T>(string name, string type, T[] numbers) where T : unmanaged => arrays[name] = new StoredArray(type, [numbers.Length], MemoryMarshal.AsBytes<T>(numbers).ToArray());
    }

    public void Load(StoredFile file, int rows) {
        int[] words = file.Numbers<int>("words", "I32"), counts = file.Numbers<int>("counts", "I32", words.Length);
        int[] ownRows = [];
        float[] values = [];
        int piece = 0, place = 0;
        foreach ((int i, int word) in words.Index()) {
            if (place == ownRows.Length) {
                ownRows = file.Numbers<int>($"rows.{piece}", "I32");
                values = file.Numbers<float>($"values.{piece++}", "F32", ownRows.Length);
                place = 0;
            }
            file.Check(word >= 0 && counts[i] > 0 && counts[i] <= ownRows.Length - place, "the lists of its words do not fit");
            int[] own = ownRows[place..(place + counts[i])];
            float[] weights = values[place..(place += counts[i])];
            file.Check(own.Index().All(entry => entry.Item < rows && entry.Item > (entry.Index is 0 ? -1 : own[entry.Index - 1])) && Array.TrueForAll(weights, float.IsFinite) && lists.TryAdd(word, ([.. own], [.. weights])),
                "the list of a word is wrong");
        }
    }
}

/// <summary>Adds up scores of rows and remembers which ones were touched.</summary>
sealed class RowScores(int rows) {
    private readonly float[] scores = new float[rows];
    private readonly bool[] isTouched = new bool[rows];
    private readonly List<int> touched = [];

    public void Add(int row, float score) {
        if (!isTouched[row]) {
            isTouched[row] = true;
            touched.Add(row);
        }
        scores[row] += score;
    }

    public BestFinds Best(int count, Func<int, bool> isGap, Func<int, int> idOf) {
        BestFinds best = new(Math.Min(count, Math.Max(1, rows)));
        foreach (int row in touched) {
            if (!isGap(row)) {
                best.Add(idOf(row), scores[row]);
            }
        }
        return best;
    }
}
