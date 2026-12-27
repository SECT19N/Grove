using Grove.Core;

namespace Grove.Data;

/// <summary>Decides in which order items are used.</summary>
public interface ISampler {
    /// <summary>Number of indices per epoch.</summary>
    int Count { get; }

    /// <summary>The order for one epoch.</summary>
    /// <param name="random">Random number source of this epoch.</param>
    /// <returns>Positions in the dataset.</returns>
    int[] Order(Random random);
}

/// <summary>First to last.</summary>
public sealed class SequentialSampler : ISampler {
    /// <summary>Creates the sampler.</summary>
    /// <param name="count">Number of items in the dataset.</param>
    public SequentialSampler(int count) => Count = count;

    /// <inheritdoc/>
    public int Count { get; }

    /// <inheritdoc/>
    public int[] Order(Random random) => [.. Enumerable.Range(0, Count)];
}

/// <summary>A new random order each epoch.</summary>
public sealed class RandomSampler : ISampler {
    /// <summary>Creates the sampler.</summary>
    /// <param name="count">Number of items in the dataset.</param>
    public RandomSampler(int count) => Count = count;

    /// <inheritdoc/>
    public int Count { get; }

    /// <inheritdoc/>
    public int[] Order(Random random) {
        int[] order = [.. Enumerable.Range(0, Count)];
        random.Shuffle(order);
        return order;
    }
}

/// <summary>Draws items in proportion to a weight, with repeats. Large weights for rare classes balance a dataset.</summary>
/// <remarks>Use it if a class is so rare that the model hardly sees it. Giving the class more weight in the loss is the other way. Do not use it for validation data. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="WeightedSampler" /></example>
public sealed class WeightedSampler : ISampler {
    private readonly double[] runningSum;

    /// <summary>Creates the sampler.</summary>
    /// <param name="weights">One weight per item.</param>
    /// <param name="count">Draws per epoch, or null for one per item.</param>
    public WeightedSampler(IReadOnlyList<double> weights, int? count = null) {
        runningSum = new double[weights.Count];
        double total = 0;
        for (int i = 0; i < weights.Count; i++) {
            total += weights[i] >= 0 ? weights[i] : throw new ArgumentException("Weights cannot be negative.", nameof(weights));
            runningSum[i] = total;
        }
        if (total <= 0) {
            throw new ArgumentException("At least one weight must be above 0.", nameof(weights));
        }
        Count = count ?? weights.Count;
    }

    /// <inheritdoc/>
    public int Count { get; }

    /// <summary>Weights that make every class equally likely.</summary>
    /// <param name="labels">Class of each item.</param>
    /// <returns>One weight per item.</returns>
    public static double[] BalanceClasses(IReadOnlyList<int> labels) {
        Dictionary<int, int> counts = labels.CountBy(label => label).ToDictionary();
        return [.. labels.Select(label => 1.0 / counts[label])];
    }

    /// <inheritdoc/>
    public int[] Order(Random random) {
        int[] order = new int[Count];
        for (int i = 0; i < Count; i++) {
            double draw = random.NextDouble() * runningSum[^1];
            int low = 0, high = runningSum.Length - 1;
            while (low < high) {                                // first item whose running sum passes the draw
                int middle = (low + high) / 2;
                (low, high) = runningSum[middle] > draw ? (low, middle) : (middle + 1, high);
            }
            order[i] = low;
        }
        return order;
    }
}

/// <summary>A random order in which every stretch has about the same mix of classes as the whole dataset.</summary>
/// <remarks>Use it for small batches of data with rare classes, so that no batch misses a class.</remarks>
public sealed class StratifiedSampler : ISampler {
    private readonly int[] labels;

    /// <summary>Creates the sampler.</summary>
    /// <param name="labels">Class of each item.</param>
    public StratifiedSampler(IEnumerable<int> labels) => this.labels = [.. labels];

    /// <inheritdoc/>
    public int Count => labels.Length;

    /// <inheritdoc/>
    public int[] Order(Random random) {
        List<(double Place, int Index)> places = [];
        foreach (IGrouping<int, int> group in Enumerable.Range(0, labels.Length).GroupBy(index => labels[index])) {
            int[] members = [.. group];
            random.Shuffle(members);
            // Spreading the members evenly over 0..1 interleaves the classes.
            double offset = random.NextDouble();
            places.AddRange(members.Select((index, i) => ((i + offset) / members.Length, index)));
        }
        return [.. places.OrderBy(entry => entry.Place).Select(entry => entry.Index)];
    }
}

/// <summary>Puts items of similar length into the same batch, so little padding is needed.</summary>
/// <remarks>Use it with <c>Collate.Pad</c> for texts of very different lengths. Less filling means faster training.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="LengthBucketSampler" /></example>
public sealed class LengthBucketSampler : ISampler {
    private readonly int[] lengths;
    private readonly int batchSize;

    /// <summary>Creates the sampler.</summary>
    /// <param name="lengths">Length of each item.</param>
    /// <param name="batchSize">Batch size of the loader.</param>
    public LengthBucketSampler(IEnumerable<int> lengths, int batchSize) {
        this.lengths = [.. lengths];
        this.batchSize = batchSize;
    }

    /// <inheritdoc/>
    public int Count => lengths.Length;

    /// <inheritdoc/>
    public int[] Order(Random random) {
        int[] shuffled = [.. Enumerable.Range(0, Count)];
        random.Shuffle(shuffled);                                // items of equal length still change batches
        int[][] batches = [.. shuffled.OrderBy(index => lengths[index]).Chunk(batchSize)];
        int full = batches.Count(batch => batch.Length == batchSize);
        random.Shuffle(batches.AsSpan(0, full));                 // the short batch must stay last
        return [.. batches.SelectMany(batch => batch)];
    }
}
