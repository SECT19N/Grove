using Grove.Core;
using Grove.Nn;
using Grove.Optim;
using Buffer = Grove.Core.Buffer;

namespace Grove.IO;

/// <summary>Saves and loads models. The files are plain safetensors files, so other programs can read the weights.</summary>
public static class Checkpoint {
    const string OptimizerPrefix = "__optimizer__.";
    const string OptimizerKey = "optimizer";
    const string ExtraPrefix = "__extra__.";

    /// <summary>Saves the weights and buffers of a model, and optionally what the optimizer remembers.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="model">Model to save.</param>
    /// <param name="optimizer">Needed to continue training later, or null.</param>
    /// <param name="metadata">Extra text to store, or null.</param>
    /// <param name="extra">Extra tensors to store, or null. Read them with <see cref="LoadExtra"/>.</param>
    public static void Save(string path, Module model, Optimizer? optimizer = null, IReadOnlyDictionary<string, string>? metadata = null,
                            IReadOnlyDictionary<string, Tensor>? extra = null) {
        Dictionary<string, Tensor> tensors = extra is null ? [] : extra.ToDictionary(entry => ExtraPrefix + entry.Key, entry => entry.Value);
        foreach ((string name, Parameter parameter) in model.NamedParameters()) {
            tensors.Add(name, parameter.Value);
        }
        foreach ((string name, Buffer buffer) in model.NamedBuffers()) {
            tensors.Add(name, buffer.Value);
        }
        Dictionary<string, string> texts = metadata is null ? [] : new(metadata);
        if (optimizer is not null) {
            texts[OptimizerKey] = optimizer.GetType().Name;
            foreach ((string name, Tensor state) in optimizer.StateDict(model.NamedParameters())) {
                tensors.Add(OptimizerPrefix + name, state);
            }
        }
        Safetensors.Save(path, tensors, texts);
    }

    /// <summary>Reads only the extra tensors of a file.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>Tensors by name.</returns>
    public static Dictionary<string, Tensor> LoadExtra(string path)
        => Safetensors.Load(path).Tensors.Where(entry => entry.Key.StartsWith(ExtraPrefix, StringComparison.Ordinal)).ToDictionary(entry => entry.Key[ExtraPrefix.Length..], entry => entry.Value);

    /// <summary>Loads weights into a model of the same structure. Nothing changes if the file does not fit.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="model">Model to fill. A new model must be built first with <see cref="Module.Build"/>.</param>
    /// <param name="optimizer">Optimizer to fill, or null to load only the model.</param>
    /// <returns>The extra text stored with the model.</returns>
    public static Dictionary<string, string> Load(string path, Module model, Optimizer? optimizer = null) {
        (Dictionary<string, Tensor> tensors, Dictionary<string, string> metadata) = Safetensors.Load(path);
        (string Name, Parameter Value)[] parameters = [.. model.NamedParameters()];
        (string Name, Buffer Value)[] buffers = [.. model.NamedBuffers()];
        Dictionary<string, Tensor> saved = tensors.Where(entry => !entry.Key.StartsWith(OptimizerPrefix, StringComparison.Ordinal) && !entry.Key.StartsWith(ExtraPrefix, StringComparison.Ordinal)).ToDictionary();
        if (parameters.Length is 0 && saved.Count > 0) {
            throw new InvalidOperationException("The model has no weights yet. Call model.Build(sampleInput) before loading.");
        }

        List<string> problems = [];
        foreach ((string name, int[] shape) in parameters.Select(entry => (entry.Name, entry.Value.Value.Shape)).Concat(buffers.Select(entry => (entry.Name, entry.Value.Value.Shape)))) {
            if (!saved.Remove(name, out Tensor? tensor)) {
                problems.Add($"missing: {name}");
            } else if (!tensor.Shape.AsSpan().SequenceEqual(shape)) {
                problems.Add($"wrong shape: {name} is [{string.Join(", ", tensor.Shape)}] in the file and [{string.Join(", ", shape)}] in the model");
            }
        }
        problems.AddRange(saved.Keys.Select(name => $"not in the model: {name}"));
        if (problems.Count > 0) {
            throw new InvalidDataException($"{path} does not fit the model.\n{string.Join("\n", problems)}");
        }
        if (optimizer is not null) {
            string stored = metadata.GetValueOrDefault(OptimizerKey, "no optimizer");
            if (stored != optimizer.GetType().Name) {
                throw new InvalidDataException($"{path} holds the state of {stored}, not of {optimizer.GetType().Name}.");
            }
            // This checks the names before it changes anything.
            optimizer.LoadStateDict(parameters, tensors.Where(entry => entry.Key.StartsWith(OptimizerPrefix, StringComparison.Ordinal))
                                                       .ToDictionary(entry => entry.Key[OptimizerPrefix.Length..], entry => entry.Value));
        }
        foreach ((string name, Parameter parameter) in parameters) {
            parameter.Value = tensors[name];
        }
        foreach ((string name, Buffer buffer) in buffers) {
            buffer.Value = tensors[name];
        }
        return metadata;
    }
}
