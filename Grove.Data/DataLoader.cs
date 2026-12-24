using System.Collections;
using Grove.Core;

namespace Grove.Data;

/// <summary>Ways to turn a list of samples into one batch.</summary>
public static class Collate {
    /// <summary>Puts samples of equal shape on top of each other.</summary>
    /// <param name="samples">Samples of the batch.</param>
    /// <returns>Tensors with the batch as first dimension.</returns>
    public static Sample Stack(IReadOnlyList<Sample> samples)
        => new(Tensor.Stack(0, [.. samples.Select(sample => sample.Input)]), Tensor.Stack(0, [.. samples.Select(sample => sample.Target)]));

    /// <summary>Makes samples of different length equally long. Targets are padded too if their lengths differ.</summary>
    /// <param name="inputValue">Fills up inputs.</param>
    /// <param name="targetValue">Fills up targets. Cross-entropy skips -100.</param>
    /// <returns>A function for the loader.</returns>
    public static Func<IReadOnlyList<Sample>, Sample> Pad(float inputValue = 0, float targetValue = -100) => samples
        => new(PadAll([.. samples.Select(sample => sample.Input)], inputValue), PadAll([.. samples.Select(sample => sample.Target)], targetValue));

    /// <summary>Extends the first dimension of every tensor to the longest one and stacks them.</summary>
    /// <param name="tensors">Tensors that differ only in their first dimension.</param>
    /// <param name="value">Fill value.</param>
    /// <returns>The stacked tensors.</returns>
    public static Tensor PadAll(Tensor[] tensors, float value) {
        if (tensors[0].Rank is 0) {
            return Tensor.Stack(0, tensors);
        }
        int longest = tensors.Max(tensor => tensor.Size(0));
        return Tensor.Stack(0, Array.ConvertAll(tensors, tensor => tensor.Pad(0, 0, longest - tensor.Size(0), value: value)));
    }
}

/// <summary>Cuts a dataset into batches. Loop over it once per epoch.</summary>
public sealed class DataLoader : IEnumerable<Sample> {
    private readonly IDataset<Sample> dataset;
    private readonly int batchSize;
    private readonly ISampler sampler;
    private readonly bool dropLast;
    private readonly Func<IReadOnlyList<Sample>, Sample> collate;
    private readonly Func<Sample, Random, Sample>? transform;
    private readonly Func<Sample, Random, Sample>? batchTransform;
    private readonly int workers;
    private readonly int seed;

    /// <summary>Creates the loader.</summary>
    /// <param name="dataset">Samples to use.</param>
    /// <param name="batchSize">Samples per batch.</param>
    /// <param name="shuffle">Use a new random order each epoch. Ignored if a sampler is given.</param>
    /// <param name="sampler">Decides the order, or null.</param>
    /// <param name="dropLast">Skip the last batch if it is not full.</param>
    /// <param name="transform">Changes each sample, for example an augmentation. Leave it out for validation data.</param>
    /// <param name="batchTransform">Changes each finished batch, for example MixUp.</param>
    /// <param name="collate">Joins samples into a batch, or null to stack them.</param>
    /// <param name="workers">Batches prepared ahead in the background. 0 loads them when asked.</param>
    /// <param name="seed">Start of all random choices. Results do not depend on the number of workers.</param>
    public DataLoader(IDataset<Sample> dataset, int batchSize, bool shuffle = false, ISampler? sampler = null, bool dropLast = false,
                      Func<Sample, Random, Sample>? transform = null, Func<Sample, Random, Sample>? batchTransform = null,
                      Func<IReadOnlyList<Sample>, Sample>? collate = null, int workers = 0, int seed = 0) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        ArgumentOutOfRangeException.ThrowIfNegative(workers);
        this.dataset = dataset;
        this.batchSize = batchSize;
        this.sampler = sampler ?? (shuffle ? new RandomSampler(dataset.Count) : new SequentialSampler(dataset.Count));
        this.dropLast = dropLast;
        this.transform = transform;
        this.batchTransform = batchTransform;
        this.collate = collate ?? Collate.Stack;
        this.workers = workers;
        this.seed = seed;
    }

    /// <summary>Number of the next epoch. It rises with each loop. Set it when continuing an earlier run.</summary>
    public int Epoch { get; set; }

    /// <summary>Batches per epoch.</summary>
    public int BatchCount => dropLast ? sampler.Count / batchSize : (sampler.Count + batchSize - 1) / batchSize;

    /// <inheritdoc/>
    public IEnumerator<Sample> GetEnumerator() {
        int epoch = Epoch++;
        int[] order = sampler.Order(RandomFor(epoch, -1));
        if (workers is 0) {
            for (int batch = 0; batch < BatchCount; batch++) {
                yield return Load(order, epoch, batch);
            }
            yield break;
        }
        Queue<Task<Sample>> ahead = [];
        try {
            for (int next = 0; next < BatchCount || ahead.Count > 0;) {
                while (next < BatchCount && ahead.Count < workers) {
                    int batch = next++;
                    ahead.Enqueue(Task.Run(() => Load(order, epoch, batch)));
                }
                yield return ahead.Dequeue().GetAwaiter().GetResult();
            }
        } finally {
            foreach (Task<Sample> unused in ahead) {             // the loop was left early: do not lose their errors loudly
                unused.ContinueWith(task => task.Exception, TaskContinuationOptions.OnlyOnFaulted);
            }
        }
    }

    /// <inheritdoc/>
    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    private Sample Load(int[] order, int epoch, int batch) {
        int start = batch * batchSize, end = Math.Min(start + batchSize, order.Length);
        Sample[] samples = new Sample[end - start];
        for (int i = 0; i < samples.Length; i++) {
            Sample sample = dataset[order[start + i]];
            samples[i] = transform is null ? sample : transform(sample, RandomFor(epoch, start + i));
        }
        Sample result = collate(samples);
        return batchTransform is null ? result : batchTransform(result, RandomFor(epoch, -2 - batch));
    }

    /// <summary>A random source that depends only on the seed, the epoch and the position, not on thread timing.</summary>
    private Random RandomFor(int epoch, int position) {
        ulong mixed = (uint) seed;
        foreach (int part in (ReadOnlySpan<int>) [epoch, position]) {
            mixed = (mixed + (uint) part + 0x9E3779B97F4A7C15) * 0xBF58476D1CE4E5B9;
            mixed ^= mixed >> 29;
        }
        return new Random((int) (mixed >> 32));
    }
}
