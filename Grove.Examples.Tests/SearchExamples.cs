using Grove.Generate;
using Grove.Search;

namespace Grove.Examples.Tests;

/// <summary>Examples for searching in many entries.</summary>
public class SearchExamples {
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    static void Meaning() {
        #region VectorIndex
        TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
        string[] texts = ["He broke his leg while skiing.", "Tomatoes need a lot of sun."];
        VectorIndex index = new(size: 384);
        index.Add(texts, encoder.Embed(texts));
        index.Save("notes.index");

        VectorIndex loaded = VectorIndex.Load("notes.index");                     // next time, nothing has to be calculated again
        foreach (SearchHit result in loaded.Search(encoder.Embed(["I hurt myself during a holiday"]), count: 10)) {
            Console.WriteLine($"{result.Score:F2} {result.Text}");
        }
        #endregion
    }

    [Fact]
    public void Graph() {
        Tensor.Seed(1);
        string[] names = ["a.png", "b.png", "c.png"];
        Tensor vectors = Tensor.Randn(3, 64), question = vectors.Slice(0, 1, 2);
        #region VectorIndexGraph
        VectorIndex small = new(size: 64, NumberType.Int8);                       // a quarter of the memory
        VectorIndex fast = new(size: 64, graph: new GraphOptions());              // looks only at some of the vectors
        small.Add(names, vectors);
        fast.Add(names, vectors);

        SearchHit nearest = fast.Search(question, count: 1)[0];
        SearchHit certain = fast.Search(question, count: 1, isExact: true)[0]; // compares with all of them
        #endregion
        Assert.Equal(("b.png", "b.png"), (nearest.Text, certain.Text));
        Assert.Equal(1, small.Search(question)[0].Id);
    }

    [Fact]
    public void Words() {
        string path = Path.Combine(folder, "parts.index");
        #region WordIndex
        WordIndex index = new();
        index.Add(["Pump AB-1234 for cold water", "Pump CD-77 for hot water", "Seal for AB-1234"]);
        IReadOnlyList<SearchHit> found = index.Search("hot water pump");       // "Pump CD-77 for hot water" comes first
        IReadOnlyList<SearchHit> parts = index.Search("ab1234");               // both texts with this number

        index.Remove(parts[0].Id);
        index.Save(path);
        #endregion
        Assert.Equal(1, found[0].Id);
        Assert.Equal([2, 0], parts.Select(result => result.Id));
        Assert.Equal(2, WordIndex.Load(path).Count);
        Directory.Delete(folder, recursive: true);
    }

    [Fact]
    public void Both() {
        string[] texts = ["Pump AB-1234", "A machine that moves water", "Blue paint"];
        Tensor vectors = Tensor.FromArray([1, 0.2f, 0.9f, 0.3f, 0, 1], 3, 2), question = Tensor.FromArray([1, 0.3f], 2);
        #region Combine
        VectorIndex meaning = new(size: 2);
        WordIndex words = new();
        meaning.Add(texts, vectors);
        words.Add(texts);                                                         // the same texts in the same order, so that the ids are the same

        IReadOnlyList<SearchHit> best = SearchHits.Combine(10, meaning.Search(question, 50), words.Search("ab-1234", 50));
        #endregion
        Assert.Equal("Pump AB-1234", best[0].Text);
    }

    [Fact]
    public void Weights() {
        #region SparseIndex
        SparseIndex index = new();
        index.Add(["winter", "summer"], [new SparseVector([17, 250], [1.5f, 0.3f]), new SparseVector([250, 999], [0.2f, 2f])]);

        SearchHit best = index.Search(new SparseVector([17, 999], [1f, 0.1f]))[0];  // 1 * 1.5 is more than 0.1 * 2
        #endregion
        Assert.Equal("winter", best.Text);
    }

    [Fact]
    public void Quality() {
        #region SearchMetrics
        int[][] found = [[4, 7, 1], [2, 9, 5]];                                   // ids for two questions, best first
        int[][] right = [[7], [2, 3]];                                            // what should have been found

        double share = SearchMetrics.Recall(found, right, count: 3);              // 0.75: all of the first, and half of the second
        double place = SearchMetrics.ReciprocalRank(found, right);                // 0.75: second place (1/2) and first place (1)
        #endregion
        Assert.Equal((0.75, 0.75), (share, place));
    }
}
