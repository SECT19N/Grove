namespace Grove.Search;

/// <summary>One find of a search.</summary>
/// <param name="Id">Number of the entry in its index.</param>
/// <param name="Text">What was stored with it, such as the text itself or the name of a file.</param>
/// <param name="Score">A higher one fits better. Scores of different kinds of search cannot be compared.</param>
public sealed record SearchHit(int Id, string Text, float Score);

/// <summary>Work with finished searches.</summary>
public static class SearchHits {
    /// <summary>Joins several searches for the same question, for example one by meaning and one by words. What is near the top of several lists comes first. Only the places count, because the scores of different searches cannot be compared.</summary>
    /// <remarks>Entries belong together if they have the same id. Add the same texts in the same order to both indexes, or give the ids yourself.</remarks>
    /// <example><code source="Grove.Examples.Tests/SearchExamples.cs" region="Combine" /></example>
    /// <param name="count">Most results to return.</param>
    /// <param name="searches">The results of each search, best first. Ask for more than you need in the end, such as 50.</param>
    /// <returns>The best results. Their scores only give the order.</returns>
    public static IReadOnlyList<SearchHit> Combine(int count, params IReadOnlyList<IReadOnlyList<SearchHit>> searches) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        const float Calm = 60;                                       // the usual number. It keeps the first place of one list from deciding alone
        Dictionary<int, SearchHit> joined = [];
        foreach (IReadOnlyList<SearchHit> search in searches) {
            foreach ((int place, SearchHit result) in search.Index()) {
                float score = 1 / (Calm + place + 1);
                joined[result.Id] = joined.TryGetValue(result.Id, out SearchHit? known) ? known with { Score = known.Score + score } : result with { Score = score };
            }
        }
        return [.. joined.Values.OrderByDescending(result => result.Score).ThenBy(result => result.Id).Take(count)];
    }
}

/// <summary>Keeps the best finds and forgets the others. With equal scores, the lower id wins, so the result does not depend on the order of the work.</summary>
sealed class BestFinds(int count) {
    private readonly PriorityQueue<int, (float Score, int Id)> found = new(WorstFirst);
    private (float Score, int Id) worst = (float.NegativeInfinity, int.MaxValue);

    static readonly Comparer<(float Score, int Id)> WorstFirst = Comparer<(float Score, int Id)>.Create((a, b) => a.Score != b.Score ? a.Score.CompareTo(b.Score) : b.Id.CompareTo(a.Id));

    public void Add(int id, float score) {
        if (found.Count < count) {
            found.Enqueue(id, (score, id));
        } else if (score > worst.Score || score == worst.Score && id < worst.Id) {
            found.DequeueEnqueue(id, (score, id));
        } else {
            return;
        }
        if (found.Count == count) {
            found.TryPeek(out _, out worst);
        }
    }

    public void Add(BestFinds others) {
        foreach ((int id, (float score, _)) in others.found.UnorderedItems) {
            Add(id, score);
        }
    }

    /// <summary>Ids with their scores, best first.</summary>
    public IEnumerable<(int Id, float Score)> Sorted() => found.UnorderedItems.Select(entry => entry.Priority).OrderByDescending(entry => entry.Score).ThenBy(entry => entry.Id).Select(entry => (entry.Id, entry.Score));
}
