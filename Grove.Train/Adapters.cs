using System.Text.Json;
using Grove.Core;
using Grove.IO;
using Grove.Nn;

namespace Grove.Train;

/// <summary>Fine-tunes a large model by training only small additions to its weights (LoRA and DoRA). The additions are a few percent of the size and are saved on their own.</summary>
/// <remarks>Use it to teach a large model something new with little memory and a small file. For small models, normal training is better. More in the <see href="https://sect19n.github.io/Grove/guides/smaller-models.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Adapters" /></example>
public static class Adapters {
    const string MetadataKey = "adapters";

    /// <summary>What a file says about one adapter.</summary>
    private sealed record Entry(string Weight, int Rank, float Alpha, bool LearnLength);

    /// <summary>Freezes the model and adds a small trainable part to the chosen weights. The results do not change until it is trained.</summary>
    /// <param name="model">Model to adapt. A new model must be built or loaded first.</param>
    /// <param name="choose">Picks weights by their full name, for example name => name.Contains("attention"). Only weights with at least two dimensions are asked about.</param>
    /// <param name="rank">Size of the additions. Small numbers such as 8 are usual.</param>
    /// <param name="alpha">Strength of the additions.</param>
    /// <param name="learnLength">Use DoRA, which also learns the length of each output's weights.</param>
    /// <returns>Names of the adapted weights.</returns>
    public static IReadOnlyList<string> Add(Module model, Func<string, bool> choose, int rank = 8, float alpha = 16, bool learnLength = false) {
        (string Name, Parameter Value)[] chosen = [.. model.NamedParameters().Where(entry => entry.Value.Shape.Length >= 2 && !IsPartOfAdapter(model, entry.Name) && choose(entry.Name))];
        if (chosen.Length is 0) {
            throw new ArgumentException(model.Parameters().Any() ? $"No weight was chosen. The model has: {string.Join(", ", model.NamedParameters().Where(entry => entry.Value.Shape.Length >= 2).Take(12).Select(entry => entry.Name))}"
                : "The model has no weights yet. Call model.Build(sampleInput) first.", nameof(choose));
        }
        model.Freeze();
        foreach ((string name, Parameter parameter) in chosen) {
            model.SetAdapter(name, new LowRankAdapter(parameter, rank, alpha, learnLength));
        }
        return [.. chosen.Select(entry => entry.Name)];
    }

    /// <summary>Writes the additions, and every other weight that is trainable, such as a new head. The frozen weights are left out.</summary>
    /// <param name="path">File to create or replace, ending in .safetensors.</param>
    /// <param name="model">Adapted model.</param>
    public static void Save(string path, Module model) {
        Entry[] entries = [.. LowRank(model).Select(entry => new Entry(entry.Name, entry.Adapter.Rank, entry.Adapter.Alpha, entry.Adapter.Length is not null))];
        if (entries.Length is 0) {
            throw new InvalidOperationException("The model has no adapters.");
        }
        Dictionary<string, Tensor> tensors = model.NamedParameters().Where(entry => entry.Value.IsTrainable || IsPartOfAdapter(model, entry.Name)).ToDictionary(entry => entry.Name, entry => entry.Value.Value);
        Safetensors.Save(path, tensors, new Dictionary<string, string> { [MetadataKey] = JsonSerializer.Serialize(entries, JsonSettings.Plain) });
    }

    /// <summary>Puts saved additions on a model with the same original weights. Nothing changes if the file does not fit. Adapters that the model already has are replaced.</summary>
    /// <param name="path">File written by <see cref="Save"/>.</param>
    /// <param name="model">Model with the original weights.</param>
    public static void Load(string path, Module model) {
        (Dictionary<string, Tensor> tensors, Dictionary<string, string> metadata) = Safetensors.Load(path);
        if (!metadata.TryGetValue(MetadataKey, out string? text)) {
            throw new InvalidDataException($"{path} does not hold adapters.");
        }
        Entry[] entries = JsonSerializer.Deserialize<Entry[]>(text, JsonSettings.Plain) ?? [];
        Dictionary<string, Parameter> parameters = model.NamedParameters().ToDictionary(entry => entry.Name, entry => entry.Value);
        List<string> problems = [];
        List<(string Name, LowRankAdapter Adapter)> adapters = [];
        List<(Parameter Parameter, Tensor Value)> changes = [];
        void Plan(string name, Parameter? target) {
            if (!tensors.Remove(name, out Tensor? value)) {
                problems.Add($"missing in the file: {name}");
            } else if (target is null) {
                problems.Add($"not in the model: {name}");
            } else if (!value.Shape.AsSpan().SequenceEqual(target.Shape)) {
                problems.Add($"wrong shape: {name} is [{string.Join(", ", value.Shape)}] in the file and [{string.Join(", ", target.Shape)}] in the model");
            } else {
                changes.Add((target, value));
            }
        }
        foreach (Entry entry in entries) {
            if (!parameters.TryGetValue(entry.Weight, out Parameter? target)) {
                problems.Add($"not in the model: {entry.Weight}");
                continue;
            }
            LowRankAdapter adapter = new(target, entry.Rank, entry.Alpha, entry.LearnLength);
            adapters.Add((entry.Weight, adapter));
            foreach ((string name, Parameter part) in adapter.Parameters) {
                Plan($"{entry.Weight}.{name}", part);
            }
        }
        foreach (string name in tensors.Keys.ToArray()) {
            if (!entries.Any(entry => name.StartsWith(entry.Weight + ".", StringComparison.Ordinal))) {
                Plan(name, parameters.GetValueOrDefault(name));
            }
        }
        if (problems.Count > 0) {
            throw new InvalidDataException($"{path} does not fit the model.\n{string.Join("\n", problems)}");
        }
        Remove(model);
        model.Freeze();
        adapters.ForEach(entry => model.SetAdapter(entry.Name, entry.Adapter));
        changes.ForEach(change => change.Parameter.Value = change.Value);
    }

    /// <summary>Adds the trained changes to the weights for good and removes the adapters. The results stay the same, and the model runs as fast as before.</summary>
    /// <param name="model">Adapted model. Its weights stay frozen until you call Freeze(false).</param>
    public static void Merge(Module model) {
        using IDisposable pause = Autograd.NoGrad();
        Dictionary<string, Parameter> parameters = model.NamedParameters().ToDictionary(entry => entry.Name, entry => entry.Value);
        foreach ((string name, WeightAdapter adapter) in model.Adapters().ToArray()) {
            parameters[name].Value = adapter.Apply(parameters[name].Value);
            model.SetAdapter(name, null);
        }
    }

    /// <summary>Takes the adapters off, which brings back the original model.</summary>
    /// <param name="model">Adapted model. Its weights stay frozen until you call Freeze(false).</param>
    public static void Remove(Module model) {
        foreach ((string name, _) in model.Adapters().ToArray()) {
            model.SetAdapter(name, null);
        }
    }

    static IEnumerable<(string Name, LowRankAdapter Adapter)> LowRank(Module model)
        => model.Adapters().Where(entry => entry.Adapter is LowRankAdapter).Select(entry => (entry.Name, (LowRankAdapter) entry.Adapter));

    static bool IsPartOfAdapter(Module model, string name) => model.Adapters().Any(entry => name.StartsWith(entry.Name + ".", StringComparison.Ordinal));
}
