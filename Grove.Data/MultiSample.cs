using Grove.Core;

namespace Grove.Data;

/// <summary>A sample with several named inputs or targets, for a <c>MultiModule</c>. Also used for whole batches. As a plain <see cref="Sample"/> it shows its first input and its first target.</summary>
/// <remarks>Use it for models that see several things at once, or give several answers. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed record MultiSample : Sample {
    private readonly (string Name, Tensor Value)[] inputs;
    private readonly (string Name, Tensor Value)[] targets;

    /// <summary>Creates the sample. All samples of a dataset need the same names.</summary>
    /// <param name="inputs">What the model gets, by name. The first one is the main input.</param>
    /// <param name="targets">Wanted outputs by name. The names are those of the model outputs.</param>
    public MultiSample(IReadOnlyDictionary<string, Tensor> inputs, IReadOnlyDictionary<string, Tensor> targets) : base(First(inputs, nameof(inputs)), First(targets, nameof(targets))) {
        this.inputs = [.. inputs.Select(entry => (entry.Key, entry.Value))];
        this.targets = [.. targets.Select(entry => (entry.Key, entry.Value))];
    }

    /// <summary>What the model gets, by name.</summary>
    public IReadOnlyDictionary<string, Tensor> Inputs => Named(inputs, Input);

    /// <summary>Wanted outputs by name.</summary>
    public IReadOnlyDictionary<string, Tensor> Targets => Named(targets, Target);

    /// <summary>Replaces one input.</summary>
    /// <param name="name">Name of the input.</param>
    /// <param name="value">Its new value.</param>
    /// <returns>The changed sample.</returns>
    public MultiSample WithInput(string name, Tensor value) {
        Dictionary<string, Tensor> changed = new(Inputs);
        if (!changed.ContainsKey(name)) {
            throw new ArgumentException($"The sample has no input '{name}'. Inputs: {string.Join(", ", changed.Keys)}.", nameof(name));
        }
        changed[name] = value;
        return new MultiSample(changed, Targets);
    }

    /// <summary>Joins samples into a batch, one tensor for each name.</summary>
    /// <param name="samples">Samples with the same names.</param>
    /// <param name="joinInputs">Joins the values of one input.</param>
    /// <param name="joinTargets">Joins the values of one target.</param>
    /// <returns>The batch.</returns>
    internal static MultiSample Join(IReadOnlyList<Sample> samples, Func<Tensor[], Tensor> joinInputs, Func<Tensor[], Tensor> joinTargets) {
        MultiSample[] all = [.. samples.Select(sample => sample as MultiSample ?? throw new ArgumentException("Some samples of the batch have named inputs and others do not.", nameof(samples)))];
        return new MultiSample(Joined(sample => sample.Inputs, joinInputs), Joined(sample => sample.Targets, joinTargets));

        Dictionary<string, Tensor> Joined(Func<MultiSample, IReadOnlyDictionary<string, Tensor>> part, Func<Tensor[], Tensor> join) {
            IReadOnlyDictionary<string, Tensor>[] parts = Array.ConvertAll(all, sample => part(sample));
            if (Array.Exists(parts, own => own.Count != parts[0].Count || !own.Keys.All(parts[0].ContainsKey))) {
                throw new ArgumentException("The samples of a batch must all have the same names.", nameof(samples));
            }
            return parts[0].Keys.ToDictionary(name => name, name => join(Array.ConvertAll(parts, own => own[name])));
        }
    }

    private static Tensor First(IReadOnlyDictionary<string, Tensor> values, string name) => values.Count > 0 ? values.First().Value : throw new ArgumentException("At least one tensor is needed.", name);

    /// <summary>The first value comes from the plain sample, because code that knows nothing about names may have replaced it.</summary>
    private static Dictionary<string, Tensor> Named((string Name, Tensor Value)[] values, Tensor first) => values.Index().ToDictionary(entry => entry.Item.Name, entry => entry.Index is 0 ? first : entry.Item.Value);
}
