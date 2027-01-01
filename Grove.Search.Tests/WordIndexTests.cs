namespace Grove.Search.Tests;

/// <summary>Tests for the search by words, for sparse vectors, and for joining searches.</summary>
public sealed class WordIndexTests : IDisposable {
    private readonly string folder = Directory.CreateTempSubdirectory("grove").FullName;

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private string File => Path.Combine(folder, "test.index");

    [Fact]
    public void CutsTextsIntoWords() {
        Assert.Equal(["the", "pump", "ab", "1234", "ab1234", "costs", "3", "5", "35", "é", "don", "t", "dont"], WordIndex.Words("The pump AB-1234 costs 3.5 É - don't"));
        Assert.Empty(WordIndex.Words(" -- ! "));
    }

    /// <summary>The published formula, written out.</summary>
    [Fact]
    public void ScoresFollowTheFormula() {
        string[] texts = ["red pump", "red red car with a red door", "blue car", "green"];
        WordIndex index = new();
        index.Add(texts);
        double Part(int holders, int inText, int length) {
            double usual = (2 + 7 + 2 + 1) / 4.0;
            return Math.Log(1 + (4 - holders + 0.5) / (holders + 0.5)) * inText * 2.2 / (inText + 1.2 * (0.25 + 0.75 * length / usual));
        }
        IReadOnlyList<SearchHit> found = index.Search("red car car unknown");
        Dictionary<int, double> expected = new() { [0] = Part(2, 1, 2), [1] = Part(2, 3, 7) + 2 * Part(2, 1, 7), [2] = 2 * Part(2, 1, 2) };
        Assert.Equal(expected.OrderByDescending(entry => entry.Value).Select(entry => entry.Key), found.Select(result => result.Id));
        Assert.All(found, result => Assert.Equal(expected[result.Id], result.Score, 1e-5));
        Assert.Empty(index.Search("unknown"));
    }

    /// <summary>After removing entries, the scores are those of an index that never had them.</summary>
    [Fact]
    public void RemovedTextsLeaveNoTrace() {
        Random random = new(1);
        string[] texts = [.. Enumerable.Range(0, 300).Select(_ => string.Join(' ', Enumerable.Range(0, random.Next(1, 12)).Select(_ => $"w{random.Next(30)}")))];
        WordIndex index = new();
        index.Add(texts);
        foreach (int limit in new[] { 30, 250 }) {
            int[] left = [.. Enumerable.Range(0, 300).Where(id => id * 7 % 300 >= limit)];
            foreach (int id in index.Ids.Except(left).ToArray()) {
                index.Remove(id);
            }
            WordIndex fresh = new();
            fresh.Add([.. left.Select(id => texts[id])], left);
            index.Save(File);
            foreach (string question in new[] { "w1 w2 w3", "w29", "w4 w4 w9 w17" }) {
                IReadOnlyList<SearchHit> expected = fresh.Search(question, 400);
                Assert.NotEmpty(expected);
                Assert.Equal(expected, index.Search(question, 400));
                Assert.Equal(expected, WordIndex.Load(File).Search(question, 400));
            }
        }
    }

    [Fact]
    public void OwnWordsCanBeUsed() {
        WordIndex index = new(text => text.Select(letter => $"{letter}"));
        index.Add(["abc", "cde"]);
        Assert.Equal("cde", Assert.Single(index.Search("e")).Text);
    }

    [Fact]
    public void SparseVectorsAreMultiplied() {
        SparseIndex index = new();
        index.Add(["a", "b", "c"], [new([1, 5], [2, 0.5f]), new([5], [3]), new([9], [1])], [4, 2, 8]);
        index.Save(File);
        foreach (SparseIndex own in new[] { index, SparseIndex.Load(File) }) {
            Assert.Equal([new(2, "b", 6), new(4, "a", 3)], own.Search(new([1, 5, 7], [1, 2, 3])));
            Assert.Single(own.Search(new([1, 5], [1, 2]), 1));
        }
        index.Remove(2);
        Assert.Equal([new(4, "a", 1)], index.Search(new([5], [2])));
        Assert.Throws<ArgumentException>(() => index.Add(["d"], [new([1, 1], [1, 1])]));
        Assert.Throws<ArgumentException>(() => index.Add(["d"], [new([1], [1, 1])]));
        Assert.Throws<ArgumentException>(() => index.Add(["d"], []));
        Assert.Equal(2, index.Count);
    }

    [Fact]
    public void JoinedSearchesPreferWhatSeveralFind() {
        SearchHit a = new(1, "a", 0.9f), b = new(2, "b", 0.8f), c = new(3, "c", 12);
        IReadOnlyList<SearchHit> joined = SearchHits.Combine(2, [[a, b], [c, b]]);
        Assert.Equal(["b", "a"], joined.Select(result => result.Text));          // a and c are equal, so the lower id wins
        Assert.Equal(2f / 62, joined[0].Score, 1e-6);
        Assert.Empty(SearchHits.Combine(3, [[], []]));
    }
}
