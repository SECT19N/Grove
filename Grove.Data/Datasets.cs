using Grove.Core;

namespace Grove.Data;

/// <summary>A numbered collection of items. Items may be loaded from several threads at once.</summary>
/// <typeparam name="T">Type of one item.</typeparam>
public interface IDataset<out T> {
    /// <summary>Number of items.</summary>
    int Count { get; }

    /// <summary>Loads one item.</summary>
    /// <param name="index">Position from 0.</param>
    T this[int index] { get; }
}

/// <summary>What a model gets and what it should answer. Also used for whole batches, with a batch dimension in front.</summary>
/// <remarks>Every dataset gives these, and every loss compares a prediction with <c>Target</c>. Class targets are plain numbers: 0, 1, 2 and so on.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="TensorDataset" /></example>
/// <param name="Input">Model input.</param>
/// <param name="Target">Wanted output.</param>
public record Sample(Tensor Input, Tensor Target);

/// <summary>Samples stored in two large tensors.</summary>
/// <remarks>Use it if all data fits into memory. For files, see <see cref="ImageFolder"/>, <see cref="AudioFolder"/> and <see cref="CsvFile"/>. For any other source, see <see cref="MapDataset{TSource, T}"/>. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="TensorDataset" /></example>
public sealed class TensorDataset : IDataset<Sample> {
    /// <summary>Creates the dataset.</summary>
    /// <param name="inputs">Inputs, [samples, ...].</param>
    /// <param name="targets">Targets, [samples, ...].</param>
    public TensorDataset(Tensor inputs, Tensor targets) {
        if (inputs.Size(0) != targets.Size(0)) {
            throw new ArgumentException($"There are {inputs.Size(0)} inputs but {targets.Size(0)} targets.", nameof(targets));
        }
        Inputs = inputs;
        Targets = targets;
    }

    /// <summary>All inputs, [samples, ...].</summary>
    public Tensor Inputs { get; }

    /// <summary>All targets, [samples, ...].</summary>
    public Tensor Targets { get; }

    /// <inheritdoc/>
    public int Count => Inputs.Size(0);

    /// <inheritdoc/>
    public Sample this[int index] => new(Inputs.Slice(0, index, index + 1).Squeeze(0), Targets.Slice(0, index, index + 1).Squeeze(0));
}

/// <summary>Samples with names, stored in one large tensor for each input and target.</summary>
public sealed class MultiTensorDataset : IDataset<Sample> {
    private readonly IReadOnlyDictionary<string, Tensor> inputs;
    private readonly IReadOnlyDictionary<string, Tensor> targets;

    /// <summary>Creates the dataset.</summary>
    /// <param name="inputs">Inputs by name, each [samples, ...].</param>
    /// <param name="targets">Targets by name, each [samples, ...].</param>
    public MultiTensorDataset(IReadOnlyDictionary<string, Tensor> inputs, IReadOnlyDictionary<string, Tensor> targets) {
        if (inputs.Count is 0 || targets.Count is 0) {
            throw new ArgumentException("Give at least one input and one target.", nameof(inputs));
        }
        Count = inputs.First().Value.Size(0);
        foreach ((string name, Tensor values) in inputs.Concat(targets)) {
            if (values.Size(0) != Count) {
                throw new ArgumentException($"'{name}' has {values.Size(0)} samples and '{inputs.First().Key}' has {Count}.", nameof(inputs));
            }
        }
        this.inputs = inputs;
        this.targets = targets;
    }

    /// <inheritdoc/>
    public int Count { get; }

    /// <inheritdoc/>
    public Sample this[int index] => new MultiSample(Pick(inputs, index), Pick(targets, index));

    static Dictionary<string, Tensor> Pick(IReadOnlyDictionary<string, Tensor> all, int index) => all.ToDictionary(entry => entry.Key, entry => entry.Value.Slice(0, index, index + 1).Squeeze(0));
}

/// <summary>Items from a list.</summary>
/// <remarks>Use it to turn a list of anything, such as file names, into a dataset.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="MapDataset" /></example>
/// <typeparam name="T">Type of one item.</typeparam>
public sealed class ListDataset<T> : IDataset<T> {
    private readonly IReadOnlyList<T> items;

    /// <summary>Creates the dataset.</summary>
    /// <param name="items">The items.</param>
    public ListDataset(IReadOnlyList<T> items) => this.items = items;

    /// <inheritdoc/>
    public int Count => items.Count;

    /// <inheritdoc/>
    public T this[int index] => items[index];
}

/// <summary>Another dataset with a function applied to each item when it is loaded.</summary>
/// <remarks>The easiest way to train on a format that Grove does not know: list the files, and give a function that turns one into a <see cref="Sample"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="MapDataset" /></example>
/// <typeparam name="TSource">Type of the original items.</typeparam>
/// <typeparam name="T">Type of the new items.</typeparam>
public sealed class MapDataset<TSource, T> : IDataset<T> {
    private readonly IDataset<TSource> source;
    private readonly Func<TSource, T> convert;

    /// <summary>Creates the dataset.</summary>
    /// <param name="source">Original items.</param>
    /// <param name="convert">Function applied to each item. For random changes use the transform of the loader instead.</param>
    public MapDataset(IDataset<TSource> source, Func<TSource, T> convert) {
        this.source = source;
        this.convert = convert;
    }

    /// <inheritdoc/>
    public int Count => source.Count;

    /// <inheritdoc/>
    public T this[int index] => convert(source[index]);
}

/// <summary>Chosen items of another dataset.</summary>
/// <typeparam name="T">Type of one item.</typeparam>
public sealed class Subset<T> : IDataset<T> {
    private readonly IDataset<T> source;
    private readonly int[] indices;

    /// <summary>Creates the subset.</summary>
    /// <param name="source">All items.</param>
    /// <param name="indices">Positions of the chosen items.</param>
    public Subset(IDataset<T> source, int[] indices) {
        this.source = source;
        this.indices = indices;
    }

    /// <inheritdoc/>
    public int Count => indices.Length;

    /// <inheritdoc/>
    public T this[int index] => source[indices[index]];
}

/// <summary>Several datasets one after another.</summary>
/// <typeparam name="T">Type of one item.</typeparam>
public sealed class ConcatDataset<T> : IDataset<T> {
    private readonly IDataset<T>[] parts;

    /// <summary>Creates the dataset.</summary>
    /// <param name="parts">Datasets in order.</param>
    public ConcatDataset(params IDataset<T>[] parts) => this.parts = parts;

    /// <inheritdoc/>
    public int Count => parts.Sum(part => part.Count);

    /// <inheritdoc/>
    public T this[int index] {
        get {
            int rest = index;
            foreach (IDataset<T> part in parts) {
                if (rest < part.Count) {
                    return part[rest];
                }
                rest -= part.Count;
            }
            throw new ArgumentOutOfRangeException(nameof(index));
        }
    }
}

/// <summary>Ways to divide a dataset.</summary>
/// <remarks>Always keep some data that the model never sees while learning. Use <c>Stratified</c> if some classes are rare, and <c>KFold</c> if there is little data. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="DatasetSplit" /></example>
public static class DatasetSplit {
    /// <summary>Divides at random, for example into training, validation and test data.</summary>
    /// <param name="source">Dataset to divide.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="shares">Share of each part, adding up to at most 1.</param>
    /// <returns>One subset per share, without overlap.</returns>
    public static Subset<T>[] Random<T>(IDataset<T> source, Random random, params double[] shares) {
        if (shares.Any(share => share < 0) || shares.Sum() > 1 + 1e-9) {
            throw new ArgumentException("Shares must be positive and add up to at most 1.", nameof(shares));
        }
        int[] order = [.. Enumerable.Range(0, source.Count)];
        random.Shuffle(order);
        double total = 0;
        int start = 0;
        return Array.ConvertAll(shares, share => {
            total += share;
            int end = (int) Math.Round(Math.Min(total, 1) * order.Length), from = start;
            start = end;
            return new Subset<T>(source, order[from..end]);
        });
    }

    /// <summary>Divides at random, but keeps the mix of classes the same in every part. Use it for few samples or rare classes.</summary>
    /// <param name="source">Dataset to divide.</param>
    /// <param name="labels">Class of each item, such as the Labels of an ImageFolder.</param>
    /// <param name="random">Random number source.</param>
    /// <param name="shares">Share of each part, adding up to at most 1.</param>
    /// <returns>One subset per share, without overlap.</returns>
    public static Subset<T>[] Stratified<T>(IDataset<T> source, IReadOnlyList<int> labels, Random random, params double[] shares) {
        if (labels.Count != source.Count) {
            throw new ArgumentException($"There are {labels.Count} labels for {source.Count} items.", nameof(labels));
        }
        if (shares.Any(share => share < 0) || shares.Sum() > 1 + 1e-9) {
            throw new ArgumentException("Shares must be positive and add up to at most 1.", nameof(shares));
        }
        List<int>[] parts = [.. shares.Select(_ => new List<int>())];
        foreach (IGrouping<int, int> group in Enumerable.Range(0, labels.Count).GroupBy(index => labels[index]).OrderBy(group => group.Key)) {
            int[] order = [.. group];
            random.Shuffle(order);
            double total = 0;
            int start = 0;
            for (int part = 0; part < shares.Length; part++) {
                total += shares[part];
                int end = (int) Math.Round(Math.Min(total, 1) * order.Length);
                parts[part].AddRange(order[start..end]);
                start = end;
            }
        }
        return Array.ConvertAll(parts, part => {
            int[] order = [.. part];
            random.Shuffle(order);
            return new Subset<T>(source, order);
        });
    }

    /// <summary>Cross-validation: every item is used for validation exactly once.</summary>
    /// <param name="source">Dataset to divide.</param>
    /// <param name="folds">Number of rounds.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>Training and validation data of each round.</returns>
    public static IEnumerable<(Subset<T> Training, Subset<T> Validation)> KFold<T>(IDataset<T> source, int folds, Random random) {
        int count = source.Count;
        if (folds < 2 || folds > count) {
            throw new ArgumentOutOfRangeException(nameof(folds), folds, "Use at least 2 folds and at most one per item.");
        }
        int[] order = [.. Enumerable.Range(0, count)];
        random.Shuffle(order);
        return Enumerable.Range(0, folds).Select(fold => {
            int start = (int) ((long) fold * count / folds), end = (int) ((long) (fold + 1) * count / folds);
            return (new Subset<T>(source, [.. order[..start], .. order[end..]]), new Subset<T>(source, order[start..end]));
        });
    }
}
