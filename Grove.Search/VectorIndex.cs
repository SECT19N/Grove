using System.Globalization;
using Grove.Core;
using Grove.IO;

namespace Grove.Search;

/// <summary>Keeps vectors together with their texts and finds the nearest ones to a question. The vectors can come from any model, for texts, pictures or sounds.</summary>
/// <remarks>Use it to search by meaning without calculating all vectors again at every start. It compares with every vector, so it misses nothing, and is fast enough for most uses. More in the <see href="https://sect19n.github.io/Grove/guides/search.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/SearchExamples.cs" region="VectorIndex" /><para>Smaller, and faster for very many vectors:</para><code source="Grove.Examples.Tests/SearchExamples.cs" region="VectorIndexGraph" /></example>
public sealed class VectorIndex : SearchIndex {
    internal const int MostLinks = 1024;
    private readonly GraphOptions? options;
    private VectorStore store;
    private VectorGraph? graph;

    /// <summary>Creates an empty index.</summary>
    /// <param name="size">Numbers per vector.</param>
    /// <param name="type"><see cref="NumberType.Float32"/>, or <see cref="NumberType.Int8"/> for a quarter of the memory. The scores then differ a little.</param>
    /// <param name="graph">Settings for an approximate search, which is faster for very many vectors, but misses some finds. Adding then takes much longer. Null compares with every vector.</param>
    /// <param name="byDirection">Compare only the direction of the vectors, so that the scores lie between -1 and 1. This is right for nearly all models. False also counts their length (dot product), and cannot be used with a graph.</param>
    public VectorIndex(int size, NumberType type = NumberType.Float32, GraphOptions? graph = null, bool byDirection = true) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(size);
        if (graph is not null) {
            if (graph.Links is < 2 or > MostLinks || graph.BuildWidth < 1 || graph.SearchWidth < 1) {
                throw new ArgumentOutOfRangeException(nameof(graph), $"A graph needs 2 to {MostLinks} links, and widths of at least 1.");
            }
            if (!byDirection) {
                throw new ArgumentException("A graph can only search by direction.", nameof(byDirection));
            }
        }
        store = VectorStore.Create(type, size);
        options = graph;
        Type = type;
        ByDirection = byDirection;
        this.graph = graph is null ? null : new VectorGraph(store, graph);
    }

    /// <summary>Numbers per vector.</summary>
    public int Size => store.Size;

    /// <summary>How the numbers are kept.</summary>
    public NumberType Type { get; }

    /// <summary>Whether only the direction counts and not the length.</summary>
    public bool ByDirection { get; }

    /// <summary>Whether <see cref="Search"/> uses a graph and may miss finds.</summary>
    public bool IsApproximate => graph is not null;

    /// <summary>Adds entries. Nothing changes if one of them does not fit.</summary>
    /// <param name="texts">What to return with a find, such as the texts themselves or the names of files.</param>
    /// <param name="vectors">One vector per entry, shaped [entries, size].</param>
    /// <param name="ids">Ids of your own, such as the keys of a database. Null counts on from the largest one.</param>
    /// <returns>The ids of the new entries.</returns>
    public IReadOnlyList<int> Add(IReadOnlyList<string> texts, Tensor vectors, IReadOnlyList<int>? ids = null) {
        float[] numbers = Checked(vectors, nameof(vectors));
        if (numbers.Length / Size != texts.Count) {
            throw new ArgumentException($"There are {texts.Count} texts, but {numbers.Length / Size} vectors.", nameof(vectors));
        }
        CheckNew(texts, ids);
        for (int row = 0; row < texts.Count; row++) {
            store.Add(Directed(numbers.AsSpan(row * Size, Size)));
        }
        graph?.Grow();
        return AddEntries(texts, ids);
    }

    /// <summary>The stored vector of an entry.</summary>
    /// <param name="id">Its id.</param>
    /// <returns>A vector shaped [size]. It has the length 1 if only the direction counts.</returns>
    public Tensor VectorOf(int id) {
        float[] vector = new float[Size];
        store.Read(RowOf(id), vector);
        return Tensor.FromArray(vector, Size);
    }

    /// <summary>Finds the entries that are nearest to one question.</summary>
    /// <param name="question">Its vector, shaped [size] or [1, size].</param>
    /// <param name="count">Most results to return.</param>
    /// <param name="isExact">Compare with every vector, even if there is a graph.</param>
    /// <returns>The results, best first.</returns>
    public IReadOnlyList<SearchHit> Search(Tensor question, int count = 10, bool isExact = false)
        => SearchAll(question, count, isExact) is [IReadOnlyList<SearchHit> only] ? only : throw new ArgumentException($"Search takes one question, not {question.Size(0)}. Use SearchAll.", nameof(question));

    /// <summary>Finds the nearest entries for several questions at once, which is faster than one after the other.</summary>
    /// <param name="questions">Their vectors, shaped [questions, size].</param>
    /// <param name="count">Most results per question.</param>
    /// <param name="isExact">Compare with every vector, even if there is a graph.</param>
    /// <returns>The results of each question, best first.</returns>
    public IReadOnlyList<IReadOnlyList<SearchHit>> SearchAll(Tensor questions, int count = 10, bool isExact = false) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        float[] numbers = Checked(questions, nameof(questions));
        VectorStore.Probe[] probes = [.. Enumerable.Range(0, numbers.Length / Size).Select(row => store.Prepare(Directed(numbers.AsSpan(row * Size, Size))))];
        count = Math.Min(count, Math.Max(1, Count));
        BestFinds[] found = [.. probes.Select(_ => new BestFinds(count))];
        if (graph is null || isExact) {
            Compare(probes, found, count);
        } else {
            int width = Math.Max(options!.SearchWidth, count);
            Parallel.For(0, probes.Length, question => {
                foreach ((int row, float score) in graph.Search(probes[question], width, IsGap)) {
                    found[question].Add(IdOf(row), score);
                }
            });
        }
        return [.. found.Select(Results)];
    }

    /// <summary>Reads an index that <see cref="SearchIndex.Save"/> wrote.</summary>
    /// <param name="path">The file.</param>
    /// <param name="size">Numbers per vector that you expect, or null for any. A file with another size then gives an error, for example after changing the model.</param>
    /// <returns>The index.</returns>
    public static VectorIndex Load(string path, int? size = null) => Read(path, file => {
        int own = file.Whole("size");
        bool isKnown = Enum.TryParse(file.Note("type"), out NumberType type) && type is NumberType.Float32 or NumberType.Int8;
        file.Check(own > 0 && isKnown, "its size or number type is wrong");
        if (size is int wanted && wanted != own) {
            throw new InvalidDataException($"{path} holds vectors with {own} numbers, not {wanted}. It was probably made with another model.");
        }
        bool byDirection = file.Note("by direction") is "True", hasGraph = file.Has("graph.levels") || file.HasNote("graph");
        file.Check(byDirection || !hasGraph, "a graph cannot search by length");
        return new VectorIndex(own, type, VectorGraph.ReadOptions(file, hasGraph), byDirection);
    }, (index, file) => {
        index.store.Load(file, index.Rows);
        index.graph?.Load(file);
    });

    /// <summary>Compares every question with every vector.</summary>
    private void Compare(VectorStore.Probe[] probes, BestFinds[] found, int count) {
        const int Near = 64;                                                     // rows that stay in the cache while all questions are compared with them
        Kernels.Split(store.Rows, (long) store.Rows * Size * probes.Length, (start, end) => {
            BestFinds[] own = [.. probes.Select(_ => new BestFinds(count))];
            for (int first = start; first < end; first += Near) {
                int last = Math.Min(end, first + Near);
                for (int question = 0; question < probes.Length; question++) {
                    for (int row = first; row < last; row++) {
                        if (!IsGap(row)) {
                            own[question].Add(IdOf(row), store.Score(probes[question], row));
                        }
                    }
                }
            }
            lock (found) {
                for (int question = 0; question < probes.Length; question++) {
                    found[question].Add(own[question]);
                }
            }
        });
    }

    private float[] Checked(Tensor vectors, string name) {
        if (vectors.Rank is not (1 or 2) || vectors.Size(-1) != Size) {
            throw new ArgumentException($"The index holds vectors with {Size} numbers, so it cannot take the shape [{string.Join(", ", vectors.Shape)}].", name);
        }
        float[] numbers = vectors.ToArray();
        return Array.TrueForAll(numbers, float.IsFinite) ? numbers : throw new ArgumentException("A vector has a number that is not finite.", name);
    }

    /// <summary>Gives a vector the length 1, if only its direction counts.</summary>
    private Span<float> Directed(Span<float> vector) {
        if (ByDirection) {
            double sum = 0;
            foreach (float number in vector) {
                sum += (double) number * number;
            }
            double length = Math.Sqrt(sum);
            for (int i = 0; i < vector.Length && length > 0; i++) {
                vector[i] = (float) (vector[i] / length);
            }
        }
        return vector;
    }

    private protected override void Keep(int[] kept) {
        store = store.Keep(kept, Type);
        if (options is not null) {
            graph = new VectorGraph(store, options);
            graph.Grow();
        }
    }

    private protected override void Write(Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes) {
        notes["size"] = Size.ToString(CultureInfo.InvariantCulture);
        notes["type"] = Type.ToString();
        notes["by direction"] = ByDirection.ToString();
        store.Write(arrays);
        graph?.Write(arrays, notes);
    }
}
