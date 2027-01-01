namespace Grove.Metrics;

/// <summary>Scores for searches. All of them take the ids that were found for each question, best first, and the ids that are right.</summary>
/// <remarks>Use them to compare models or kinds of search with questions whose answers you know. More in the <see href="https://sect19n.github.io/Grove/guides/search.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/SearchExamples.cs" region="SearchMetrics" /></example>
public static class SearchMetrics {
    /// <summary>How many of the right entries are among the first results (recall), on average over all questions.</summary>
    /// <param name="found">Found ids for each question, best first.</param>
    /// <param name="right">Right ids for each question, at least one.</param>
    /// <param name="count">How many of the first results count.</param>
    /// <returns>A share between 0 and 1.</returns>
    public static double Recall(IReadOnlyList<IReadOnlyList<int>> found, IReadOnlyList<IReadOnlyList<int>> right, int count) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        return Mean(found, right, (own, wanted) => (double) own.Take(count).Distinct().Count(wanted.Contains) / wanted.Count);
    }

    /// <summary>How near to the top the first right entry is (mean reciprocal rank): 1 for the first place, 1/2 for the second, and 0 if it was not found, on average over all questions.</summary>
    /// <param name="found">Found ids for each question, best first.</param>
    /// <param name="right">Right ids for each question, at least one.</param>
    /// <returns>A number between 0 and 1.</returns>
    public static double ReciprocalRank(IReadOnlyList<IReadOnlyList<int>> found, IReadOnlyList<IReadOnlyList<int>> right) => Mean(found, right, (own, wanted) => {
        foreach ((int place, int id) in own.Index()) {
            if (wanted.Contains(id)) {
                return 1.0 / (place + 1);
            }
        }
        return 0;
    });

    static double Mean(IReadOnlyList<IReadOnlyList<int>> found, IReadOnlyList<IReadOnlyList<int>> right, Func<IReadOnlyList<int>, HashSet<int>, double> score) {
        if (found.Count != right.Count || found.Count is 0 || right.Any(ids => ids.Count is 0)) {
            throw new ArgumentException($"Every question needs its results and at least one right id. There are {found.Count} lists of results and {right.Count} lists of right ids.", nameof(right));
        }
        return found.Zip(right).Average(question => score(question.First, [.. question.Second]));
    }
}
