using System.Collections;
using Grove.Core;

namespace Grove.Data;

/// <summary>Ways to turn a list of samples into one batch.</summary>
/// <remarks>The loader stacks samples of the same shape by itself. Use <c>Pad</c> for texts and sounds of different lengths, and <c>Boxes</c> for detection.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="Collate" /></example>
public static class Collate {
    /// <summary>Puts samples of equal shape on top of each other.</summary>
    /// <param name="samples">Samples of the batch.</param>
    /// <returns>Tensors with the batch as first dimension.</returns>
    public static Sample Stack(IReadOnlyList<Sample> samples)
        => Join(samples, tensors => Tensor.Stack(0, tensors), tensors => Tensor.Stack(0, tensors));

    /// <summary>Makes samples of different length equally long. Targets are padded too if their lengths differ.</summary>
    /// <param name="inputValue">Fills up inputs.</param>
    /// <param name="targetValue">Fills up targets. Cross-entropy skips -100.</param>
    /// <returns>A function for the loader.</returns>
    public static Func<IReadOnlyList<Sample>, Sample> Pad(float inputValue = 0, float targetValue = -100) => samples
        => Join(samples, tensors => PadAll(tensors, inputValue), tensors => PadAll(tensors, targetValue));

    /// <summary>Joins images of one size with their objects from a <see cref="DetectionDataset"/>. Rows of class -1 fill up images with fewer objects.</summary>
    /// <param name="samples">Images and rows of class, left, top, right and bottom. Samples from <see cref="DetectionDataset.WithMasks"/> work too.</param>
    /// <returns>Images shaped [batch, channels, height, width] and objects shaped [batch, most objects, 5]. With masks also those, [batch, height, width].</returns>
    public static Sample Boxes(IReadOnlyList<Sample> samples) {
        if (samples[0] is MultiSample) {
            MultiSample[] named = [.. samples.Cast<MultiSample>()];
            Sample plain = Boxes([.. named.Select(sample => new Sample(sample.Inputs[DetectionDataset.ImageName], sample.Targets[DetectionDataset.ObjectsName]))]);
            return new MultiSample(new Dictionary<string, Tensor> { [DetectionDataset.ImageName] = plain.Input }, new Dictionary<string, Tensor> {
                [DetectionDataset.ObjectsName] = plain.Target, [DetectionDataset.MasksName] = Tensor.Stack(0, Array.ConvertAll(named, sample => sample.Targets[DetectionDataset.MasksName]))
            });
        }
        int most = Math.Max(1, samples.Max(sample => sample.Target.Size(0)));
        float[] rows = new float[samples.Count * most * DetectionDataset.ObjectSize];
        Array.Fill(rows, DetectionDataset.NoObject);
        foreach ((int index, Sample sample) in samples.Index()) {
            sample.Target.ToArray().CopyTo(rows, index * most * DetectionDataset.ObjectSize);
        }
        return new Sample(Tensor.Stack(0, [.. samples.Select(sample => sample.Input)]), Tensor.FromArray(rows, samples.Count, most, DetectionDataset.ObjectSize));
    }

    static Sample Join(IReadOnlyList<Sample> samples, Func<Tensor[], Tensor> joinInputs, Func<Tensor[], Tensor> joinTargets)
        => samples[0] is MultiSample ? MultiSample.Join(samples, joinInputs, joinTargets)
            : new Sample(joinInputs([.. samples.Select(sample => sample.Input)]), joinTargets([.. samples.Select(sample => sample.Target)]));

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
/// <remarks>Use it whenever you train on more than one batch. Shuffle the training data, but not the validation data. For photos, set <c>workers</c> so that several files are read at once. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="DataLoader" /></example>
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

    /// <summary>Batches to leave out at the start of the next loop, for continuing in the middle of an epoch. The loop sets it back to 0.</summary>
    public int Skip { get; set; }

    /// <summary>Batches per epoch.</summary>
    public int BatchCount => dropLast ? sampler.Count / batchSize : (sampler.Count + batchSize - 1) / batchSize;

    /// <inheritdoc/>
    public IEnumerator<Sample> GetEnumerator() {
        int epoch = Epoch++, first = Skip;
        Skip = 0;
        int[] order = sampler.Order(RandomFor(epoch, -1));
        if (workers is 0) {
            for (int batch = first; batch < BatchCount; batch++) {
                yield return Load(order, epoch, batch);
            }
            yield break;
        }
        Queue<Task<Sample>> ahead = [];
        try {
            for (int next = first; next < BatchCount || ahead.Count > 0;) {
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
