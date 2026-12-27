using System.Text.Json;
using Grove.Core;
using Grove.Nn;
using Grove.Optim;
using Buffer = Grove.Core.Buffer;

namespace Grove.IO;

/// <summary>Saves and loads models. The files are plain safetensors files, so other programs can read the weights.</summary>
/// <remarks>Use it to continue training later. To hand on a finished model, <see cref="ModelFile"/> is easier, because it also knows the structure. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="Checkpoint" /></example>
public static class Checkpoint {
    const string OptimizerPrefix = "__optimizer__.";
    const string OptimizerKey = "optimizer";
    const string ExtraPrefix = "__extra__.";
    const string PackedKey = "packed";
    const string ScalesSuffix = ".scales";

    /// <summary>How a packed weight was stored.</summary>
    private sealed record PackedEntry(string Name, string Type, int[] Shape, bool OutputsLast);

    /// <summary>Saves the weights and buffers of a model, and optionally what the optimizer remembers.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="model">Model to save.</param>
    /// <param name="optimizer">Needed to continue training later, or null.</param>
    /// <param name="metadata">Extra text to store, or null.</param>
    /// <param name="extra">Extra tensors to store, or null. Read them with <see cref="LoadExtra"/>.</param>
    public static void Save(string path, Module model, Optimizer? optimizer = null, IReadOnlyDictionary<string, string>? metadata = null,
                            IReadOnlyDictionary<string, Tensor>? extra = null) {
        Dictionary<string, StoredArray> tensors = extra is null ? [] : extra.ToDictionary(entry => ExtraPrefix + entry.Key, entry => StoredArray.Of(entry.Value));
        List<PackedEntry> packed = [];
        foreach ((string name, Parameter parameter) in model.NamedParameters()) {
            if (parameter.Packed is not PackedWeights weights) {
                tensors.Add(name, StoredArray.Of(parameter.Value));
                continue;
            }
            byte[] bytes = weights.ToBytes();
            string type = weights.Type switch { NumberType.Float16 => "F16", NumberType.BFloat16 => "BF16", NumberType.Int8 => "I8", _ => "U8" };
            tensors.Add(name, new StoredArray(type, type is "U8" ? [bytes.Length] : weights.Shape, bytes));
            if (weights.Scales.Length > 0) {
                tensors.Add(name + ScalesSuffix, StoredArray.Of(Tensor.FromArray(weights.Scales, weights.Scales.Length)));
            }
            packed.Add(new PackedEntry(name, weights.Type.ToString(), weights.Shape, weights.OutputsLast));
        }
        foreach ((string name, Buffer buffer) in model.NamedBuffers()) {
            tensors.Add(name, StoredArray.Of(buffer.Value));
        }
        Dictionary<string, string> texts = metadata is null ? [] : new(metadata);
        if (packed.Count > 0) {
            texts[PackedKey] = JsonSerializer.Serialize(packed, JsonSettings.Plain);
        }
        if (optimizer is not null) {
            texts[OptimizerKey] = optimizer.GetType().Name;
            foreach ((string name, Tensor state) in optimizer.StateDict(model.NamedParameters())) {
                tensors.Add(OptimizerPrefix + name, StoredArray.Of(state));
            }
        }
        Safetensors.SaveStored(path, tensors, texts);
    }

    /// <summary>Reads only the extra tensors of a file.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>Tensors by name.</returns>
    public static Dictionary<string, Tensor> LoadExtra(string path)
        => Safetensors.LoadStored(path).Tensors.Where(entry => entry.Key.StartsWith(ExtraPrefix, StringComparison.Ordinal)).ToDictionary(entry => entry.Key[ExtraPrefix.Length..], entry => entry.Value.ToTensor());

    /// <summary>Loads weights into a model of the same structure. Nothing changes if the file does not fit. Weights that were packed when saved are packed again.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="model">Model to fill. A new model must be built first with <see cref="Module.Build"/>.</param>
    /// <param name="optimizer">Optimizer to fill, or null to load only the model.</param>
    /// <returns>The extra text stored with the model.</returns>
    public static Dictionary<string, string> Load(string path, Module model, Optimizer? optimizer = null) {
        (Dictionary<string, StoredArray> stored, Dictionary<string, string> metadata) = Safetensors.LoadStored(path);
        Dictionary<string, PackedWeights> packed = TakePacked(path, stored, metadata);
        Dictionary<string, Tensor> tensors = stored.ToDictionary(entry => entry.Key, entry => entry.Value.ToTensor());
        (string Name, Parameter Value)[] parameters = [.. model.NamedParameters()];
        (string Name, Buffer Value)[] buffers = [.. model.NamedBuffers()];
        Dictionary<string, Tensor> saved = tensors.Where(entry => !entry.Key.StartsWith(OptimizerPrefix, StringComparison.Ordinal) && !entry.Key.StartsWith(ExtraPrefix, StringComparison.Ordinal)).ToDictionary();
        if (parameters.Length is 0 && saved.Count + packed.Count > 0) {
            throw new InvalidOperationException("The model has no weights yet. Call model.Build(sampleInput) before loading.");
        }

        List<string> problems = [];
        string[] foreign = [.. packed.Keys.Except(parameters.Select(entry => entry.Name))];
        foreach ((string name, Parameter parameter) in parameters) {
            if (packed.TryGetValue(name, out PackedWeights? weights) && (!weights.Shape.AsSpan().SequenceEqual(parameter.Shape) || weights.OutputsLast != parameter.OutputsLast)) {
                problems.Add($"wrong shape: {name} is [{string.Join(", ", weights.Shape)}] in the file and [{string.Join(", ", parameter.Shape)}] in the model");
            }
        }
        foreach ((string name, int[] shape) in parameters.Where(entry => !packed.ContainsKey(entry.Name)).Select(entry => (entry.Name, entry.Value.Shape)).Concat(buffers.Select(entry => (entry.Name, entry.Value.Value.Shape)))) {
            if (!saved.Remove(name, out Tensor? tensor)) {
                problems.Add($"missing: {name}");
            } else if (!tensor.Shape.AsSpan().SequenceEqual(shape)) {
                problems.Add($"wrong shape: {name} is [{string.Join(", ", tensor.Shape)}] in the file and [{string.Join(", ", shape)}] in the model");
            }
        }
        problems.AddRange(saved.Keys.Concat(foreign).Select(name => $"not in the model: {name}"));
        if (problems.Count > 0) {
            throw new InvalidDataException($"{path} does not fit the model.\n{string.Join("\n", problems)}");
        }
        if (optimizer is not null) {
            string kind = metadata.GetValueOrDefault(OptimizerKey, "no optimizer");
            if (kind != optimizer.GetType().Name) {
                throw new InvalidDataException($"{path} holds the state of {kind}, not of {optimizer.GetType().Name}.");
            }
            // This checks the names before it changes anything.
            optimizer.LoadStateDict(parameters, tensors.Where(entry => entry.Key.StartsWith(OptimizerPrefix, StringComparison.Ordinal))
                                                       .ToDictionary(entry => entry.Key[OptimizerPrefix.Length..], entry => entry.Value));
        }
        foreach ((string name, Parameter parameter) in parameters) {
            if (packed.TryGetValue(name, out PackedWeights? weights)) {
                parameter.Packed = weights;
                continue;
            }
            parameter.Packed = null;                             // the file decides about the number type
            parameter.Value = tensors[name];
        }
        foreach ((string name, Buffer buffer) in buffers) {
            buffer.Value = tensors[name];
        }
        return metadata;
    }

    /// <summary>Moves the packed weights out of the list of stored numbers.</summary>
    static Dictionary<string, PackedWeights> TakePacked(string path, Dictionary<string, StoredArray> stored, Dictionary<string, string> metadata) {
        Dictionary<string, PackedWeights> packed = [];
        if (!metadata.Remove(PackedKey, out string? text)) {
            return packed;
        }
        try {
            foreach (PackedEntry entry in JsonSerializer.Deserialize<PackedEntry[]>(text, JsonSettings.Plain) ?? []) {
                stored.Remove(entry.Name + ScalesSuffix, out StoredArray? scales);
                stored.Remove(entry.Name, out StoredArray? numbers);
                packed[entry.Name] = PackedWeights.FromBytes(Enum.Parse<NumberType>(entry.Type), entry.Shape, entry.OutputsLast, numbers?.Bytes ?? [], scales?.ToTensor().ToArray() ?? []);
            }
        } catch (Exception error) when (error is JsonException or ArgumentException) {
            throw new InvalidDataException($"The packed weights in {path} are damaged: {error.Message}", error);
        }
        return packed;
    }
}
