using Grove.IO;

namespace Grove.Search.Tests;

/// <summary>Tests for the search in vectors. Results are compared with a plain loop.</summary>
public sealed class VectorIndexTests : IDisposable {
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private string File => Path.Combine(folder, "test.index");

    static string[] Names(int count, int start = 0) => [.. Enumerable.Range(start, count).Select(i => $"text {i} ä")];

    static Tensor Random(int seed, int rows, int size) {
        Tensor.Seed(seed);
        return Tensor.Randn(rows, size);
    }

    /// <summary>The slow and obvious way.</summary>
    static (int Id, double Score)[] Plain(float[][] vectors, IEnumerable<int> ids, float[] question, int count, bool byDirection = true) {
        double Length(float[] vector) => byDirection ? Math.Sqrt(vector.Sum(number => (double) number * number)) : 1;
        return [.. ids.Select(id => (id, vectors[id].Zip(question).Sum(pair => (double) pair.First * pair.Second) / Length(vectors[id]) / Length(question))).OrderByDescending(entry => entry.Item2).Take(count)];
    }

    static void Same((int Id, double Score)[] expected, IReadOnlyList<SearchHit> actual, double tolerance = 1e-5) {
        Assert.Equal(expected.Select(entry => entry.Id), actual.Select(result => result.Id));
        Assert.All(expected.Zip(actual), pair => Assert.Equal(pair.First.Score, pair.Second.Score, tolerance));
        Assert.All(actual, result => Assert.Equal($"text {result.Id} ä", result.Text));
    }

    /// <summary>Few and many rows, so that one and several threads work, and sizes that do not fill the registers.</summary>
    [Theory]
    [InlineData(3, 5, true)]
    [InlineData(300, 7, false)]
    [InlineData(5000, 65, true)]
    public void FindsTheSameAsAPlainLoop(int rows, int size, bool byDirection) {
        Tensor vectors = Random(1, rows, size), questions = Random(2, 4, size);
        VectorIndex index = new(size, byDirection: byDirection);
        index.Add(Names(rows), vectors);
        float[][] plain = [.. vectors.ToArray().Chunk(size)];
        IReadOnlyList<IReadOnlyList<SearchHit>> all = index.SearchAll(questions, 6);
        foreach ((int i, float[] question) in questions.ToArray().Chunk(size).Index()) {
            Same(Plain(plain, Enumerable.Range(0, rows), question, 6, byDirection), all[i]);
            Assert.Equal(all[i], index.Search(Tensor.FromArray(question, size), 6));
        }
    }

    /// <summary>Removing so many that the gaps are closed changes neither ids nor results, with and without a graph, also in a saved file.</summary>
    [Theory]
    [InlineData(NumberType.Float32, false)]
    [InlineData(NumberType.Int8, false)]
    [InlineData(NumberType.Float32, true)]
    [InlineData(NumberType.Int8, true)]
    public void RemovesAndSaves(NumberType type, bool hasGraph) {
        const int Size = 24;
        Tensor vectors = Random(3, 700, Size);
        float[] question = Random(4, 1, Size).ToArray();
        float[][] plain = [.. vectors.ToArray().Chunk(Size)];
        VectorIndex index = new(Size, type, hasGraph ? new GraphOptions { Links = 8 } : null);
        index.Add(Names(400), vectors.Slice(0, 0, 400));
        index.Add(Names(300, 400), vectors.Slice(0, 400, 700));
        HashSet<int> left = [.. Enumerable.Range(0, 700)];
        foreach (int removed in new[] { 40, 500 }) {
            foreach (int id in Enumerable.Range(0, 700).Where(id => id * 37 % 700 < removed && left.Remove(id)).ToArray()) {
                Assert.True(index.Remove(id));
                Assert.False(index.Remove(id));
            }
            index.Save(File);
            foreach (VectorIndex own in new[] { index, VectorIndex.Load(File, Size) }) {
                Assert.Equal((left.Count, type, hasGraph), (own.Count, own.Type, own.IsApproximate));
                Assert.Equal(left.Order(), own.Ids);
                Same(Plain(plain, left, question, 1), own.Search(Tensor.FromArray(question, 1, Size), 1), 0.01);
                Same(Plain(plain, left, question, 1), own.Search(Tensor.FromArray(question, 1, Size), 1, isExact: true), 0.01);
                Assert.Equal(left.Count, own.Search(Tensor.FromArray(question, Size), 1000, isExact: true).Count);
            }
        }
        VectorIndex loaded = VectorIndex.Load(File);
        Assert.Equal([700], loaded.Add(["new"], Tensor.FromArray(question, 1, Size)));
        Assert.Equal((700, "new"), (loaded.Search(Tensor.FromArray(question, Size), 1)[0].Id, loaded.TextOf(700)));
        Assert.Equal(loaded.Search(Tensor.FromArray(question, Size), 50), Reloaded(loaded).Search(Tensor.FromArray(question, Size), 50));
    }

    private VectorIndex Reloaded(VectorIndex index) {
        index.Save(File);
        return VectorIndex.Load(File);
    }

    [Fact]
    public void BytesChangeTheScoresOnlyALittle() {
        Tensor vectors = Random(5, 500, 384), questions = Random(6, 20, 384);
        VectorIndex exact = new(384), small = new(384, NumberType.Int8);
        exact.Add(Names(500), vectors);
        small.Add(Names(500), vectors);
        foreach ((IReadOnlyList<SearchHit> first, IReadOnlyList<SearchHit> second) in exact.SearchAll(questions, 500).Zip(small.SearchAll(questions, 500))) {
            Dictionary<int, float> scores = second.ToDictionary(result => result.Id, result => result.Score);
            Assert.All(first, result => Assert.Equal(result.Score, scores[result.Id], 0.003));
        }
        Assert.True((small.VectorOf(7) - exact.VectorOf(7)).Abs().Max().Item() < 0.002);
    }

    [Fact]
    public void VeryLongVectorsDoNotOverflow() {
        VectorIndex index = new(70_000, NumberType.Int8);
        index.Add(["same", "opposite"], Tensor.Cat(0, Tensor.Ones(1, 70_000), -Tensor.Ones(1, 70_000)));
        IReadOnlyList<SearchHit> found = index.Search(Tensor.Ones(70_000));
        Assert.Equal(1, found[0].Score, 1e-3);
        Assert.Equal(-1, found[1].Score, 1e-3);
    }

    /// <summary>Groups of near vectors, as real ones form them. The graph must be the same in every run.</summary>
    [Fact]
    public void TheGraphMissesLittle() {
        const int Rows = 6000, Size = 32;
        Tensor centers = Random(7, 60, Size), vectors = Tensor.Cat(0, [.. Enumerable.Repeat(centers, Rows / 60)]) + 0.5f * Random(8, Rows, Size);
        Tensor questions = vectors.Slice(0, 0, 100) + 0.2f * Random(9, 100, Size);
        VectorIndex index = new(Size, graph: new GraphOptions()), again = new(Size, graph: new GraphOptions());
        index.Add(Names(Rows), vectors);
        again.Add(Names(Rows), vectors);
        IReadOnlyList<IReadOnlyList<SearchHit>> found = index.SearchAll(questions), exact = index.SearchAll(questions, isExact: true);
        double share = found.Zip(exact).Average(pair => pair.First.Select(result => result.Id).Intersect(pair.Second.Select(result => result.Id)).Count() / 10.0);
        Assert.True(share > 0.97, $"{share}");
        Assert.Equal(found.SelectMany(own => own), again.SearchAll(questions).SelectMany(own => own));
    }

    [Fact]
    public void EqualScoresAreOrderedById() {
        foreach (GraphOptions? graph in new[] { null, new GraphOptions() }) {
            VectorIndex index = new(2, graph: graph);
            index.Add(["a", "b", "c", "d"], Tensor.Ones(4, 2), [9, 3, 7, 5]);
            Assert.Equal([3, 5, 7], index.Search(Tensor.Ones(2), 3).Select(result => result.Id));
        }
    }

    [Fact]
    public void EmptyIndexesAndVectorsOfZeroWork() {
        foreach (GraphOptions? graph in new[] { null, new GraphOptions() }) {
            VectorIndex index = new(3, graph: graph);
            Assert.Empty(index.Search(Tensor.Ones(3)));
            Assert.Empty(Reloaded(index).Search(Tensor.Ones(3)));
            index.Add(["zero"], Tensor.Zeros(1, 3));
            Assert.Equal(0, index.Search(Tensor.Ones(3))[0].Score);
            index.Remove(0);
            Assert.Empty(index.Search(Tensor.Ones(3)));
            Assert.Empty(Reloaded(index).Search(Tensor.Ones(3)));
        }
    }

    [Fact]
    public void WrongUseChangesNothing() {
        VectorIndex index = new(3);
        index.Add(["a"], Tensor.Ones(1, 3), [5]);
        Assert.Contains("3 numbers", Assert.Throws<ArgumentException>(() => index.Add(["b"], Tensor.Ones(1, 4))).Message);
        Assert.Throws<ArgumentException>(() => index.Add(["b"], Tensor.Ones(2, 3)));
        Assert.Throws<ArgumentException>(() => index.Add(["b", "c"], Tensor.Ones(2, 3), [6, 6]));
        Assert.Throws<ArgumentException>(() => index.Add(["b"], Tensor.Ones(1, 3), [5]));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Add(["b"], Tensor.Ones(1, 3), [-1]));
        Assert.Throws<ArgumentException>(() => index.Add(["b"], Tensor.Full(float.NaN, 1, 3)));
        Assert.Throws<ArgumentException>(() => index.Search(Tensor.Ones(2, 3)));
        Assert.Throws<KeyNotFoundException>(() => index.TextOf(1));
        Assert.Throws<ArgumentException>(() => new VectorIndex(3, graph: new GraphOptions(), byDirection: false));
        Assert.Throws<NotSupportedException>(() => new VectorIndex(3, NumberType.Nf4));
        Assert.Equal([5], index.Ids);
        Assert.Equal([6], index.Add(["b"], Tensor.Ones(1, 3)));
    }

    /// <summary>Changes one part of a good file after the other. Each must give an error that names the file, and never a wrong result or a crash.</summary>
    [Fact]
    public void DamagedFilesAreRefused() {
        VectorIndex index = new(3, NumberType.Int8, new GraphOptions { Links = 2 });
        index.Add(Names(40), Random(10, 40, 3));
        index.Save(File);
        Assert.Contains("another model", Assert.Throws<InvalidDataException>(() => VectorIndex.Load(File, 4)).Message);
        Assert.Contains("VectorIndex", Assert.Throws<InvalidDataException>(() => WordIndex.Load(File)).Message);
        (Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes) = Safetensors.LoadStored(File);
        void Refused(Action<Dictionary<string, StoredArray>, Dictionary<string, string>> damage) {
            Dictionary<string, StoredArray> ownArrays = arrays.ToDictionary(entry => entry.Key, entry => entry.Value with { Bytes = [.. entry.Value.Bytes] });
            Dictionary<string, string> ownNotes = new(notes);
            damage(ownArrays, ownNotes);
            Safetensors.SaveStored(File, ownArrays, ownNotes);
            Assert.Contains(File, Assert.Throws<InvalidDataException>(() => VectorIndex.Load(File)).Message);
        }
        foreach (string name in notes.Keys) {
            Refused((_, own) => own.Remove(name));
            Refused((_, own) => own[name] = "-3");
        }
        foreach (string name in arrays.Keys) {
            Refused((own, _) => own.Remove(name));
        }
        foreach (string name in new[] { "ids", "scales.0", "graph.links.0", "texts.0.lengths" }) {
            Refused((own, _) => own[name].Bytes.AsSpan(4, 4).Fill(255));
        }
        byte[] bytes = System.IO.File.ReadAllBytes(File);
        System.IO.File.WriteAllBytes(File, bytes[..(bytes.Length / 2)]);
        Assert.Throws<InvalidDataException>(() => VectorIndex.Load(File));
        Safetensors.Save(File, new Dictionary<string, Tensor> { ["a"] = Tensor.Ones(2) });
        Assert.Contains("does not hold a search index", Assert.Throws<InvalidDataException>(() => VectorIndex.Load(File)).Message);
    }
}
