using System.Text.RegularExpressions;
using Grove.Core;
using Grove.Nn;
using Buffer = Grove.Core.Buffer;

namespace Grove.IO;

/// <summary>A weight that is read only when it is needed, so that a large file never has to be in memory as a whole.</summary>
/// <param name="Shape">Size of each dimension.</param>
/// <param name="Read">Reads the numbers.</param>
public sealed record WeightSource(int[] Shape, Func<Tensor> Read) {
    /// <summary>What this weight was made from, the first row of it there, and how to undo what was done to its numbers. Null for a weight as it is in the file.</summary>
    internal (WeightSource Source, int Start, Func<Tensor, Tensor> Back)? From { get; private init; }

    /// <summary>Takes some rows of this weight as one of their own. <see cref="WeightMap.Export"/> can put them back.</summary>
    /// <param name="start">First row.</param>
    /// <param name="count">Number of rows.</param>
    /// <returns>The part.</returns>
    public WeightSource Rows(int start, int count) => new([count, .. Shape[1..]], () => Read().Slice(0, start, start + count)) { From = (this, start, values => values) };

    /// <summary>Changes the numbers of this weight one by one, in a way that <see cref="WeightMap.Export"/> can undo.</summary>
    /// <param name="change">What to do with the numbers.</param>
    /// <param name="back">How to undo it.</param>
    /// <returns>The changed weight.</returns>
    public WeightSource Change(Func<Tensor, Tensor> change, Func<Tensor, Tensor> back) => new(Shape, () => change(Read())) { From = (this, 0, back) };
}

/// <summary>Loads weights that another program saved under its own names.</summary>
/// <remarks>Use it for published weights of an architecture that you rebuilt. For files from PyTorch, set <c>outputsFirst: true</c>. More in the <see href="https://sect19n.github.io/Grove/guides/other-programs.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="WeightMap" /></example>
public static class WeightMap {
    /// <summary>Loads a safetensors file into a model of the same structure. Nothing changes if the file does not fit.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="model">Model to fill. A new model must be built first with <see cref="Module.Build"/>.</param>
    /// <param name="rename">Turns a name of the file into a name of the model, or null to leave that tensor out.</param>
    /// <param name="outputsFirst">The file keeps the outputs of every weight matrix in the first dimension, as PyTorch does. Matrices that Grove keeps the other way round, such as those of attention, are then turned.</param>
    public static void Load(string path, Module model, Func<string, string?> rename, bool outputsFirst = false) => Load(Safetensors.Load(path).Tensors, model, rename, path, outputsFirst);

    /// <summary>Loads tensors into a model of the same structure. Nothing changes if they do not fit.</summary>
    /// <param name="tensors">Tensors by their foreign names.</param>
    /// <param name="model">Model to fill. A new model must be built first with <see cref="Module.Build"/>.</param>
    /// <param name="rename">Turns a foreign name into a name of the model, or null to leave that tensor out.</param>
    /// <param name="source">Where the tensors come from, for error messages.</param>
    /// <param name="outputsFirst">The outputs of every weight matrix are in the first dimension, as in PyTorch. Matrices that Grove keeps the other way round are then turned.</param>
    public static void Load(IReadOnlyDictionary<string, Tensor> tensors, Module model, Func<string, string?> rename, string source = "The file", bool outputsFirst = false)
        => Load(tensors.ToDictionary(entry => entry.Key, entry => new WeightSource(entry.Value.Shape, () => entry.Value)), model, rename, source, outputsFirst);

    /// <summary>Loads weights one after the other into a model of the same structure. Nothing changes if they do not fit. Parts of the model that are already packed stay packed, so with <see cref="Compression.Quantize(Module, NumberType)"/> before, the weights never exist all at once as 32-bit floats.</summary>
    /// <param name="tensors">Weights by their foreign names.</param>
    /// <param name="model">Model to fill. A new model must be built first with <see cref="Module.Build"/>.</param>
    /// <param name="rename">Turns a foreign name into a name of the model, or null to leave that tensor out.</param>
    /// <param name="source">Where the tensors come from, for error messages.</param>
    /// <param name="outputsFirst">The outputs of every weight matrix are in the first dimension, as in PyTorch. Matrices that Grove keeps the other way round are then turned.</param>
    public static void Load(IReadOnlyDictionary<string, WeightSource> tensors, Module model, Func<string, string?> rename, string source = "The file", bool outputsFirst = false) {
        Dictionary<string, (string Foreign, WeightSource Value)> renamed = [];
        List<string> problems = [];
        foreach ((string foreign, WeightSource value) in tensors) {
            if (rename(foreign) is string name && !renamed.TryAdd(name, (foreign, value))) {
                problems.Add($"two tensors for {name}: {renamed[name].Foreign} and {foreign}");
            }
        }
        List<Action> changes = [];
        foreach ((string name, Parameter parameter) in model.NamedParameters()) {
            Take(name, parameter.Shape, value => parameter.Value = value, outputsFirst && parameter.OutputsLast);
        }
        foreach ((string name, Buffer buffer) in model.NamedBuffers()) {
            Take(name, buffer.Value.Shape, value => buffer.Value = value);
        }
        if (changes.Count is 0 && problems.Count is 0) {
            throw new InvalidOperationException("The model has no weights yet. Call model.Build(sampleInput) before loading.");
        }
        problems.AddRange(renamed.Select(entry => $"not in the model: {entry.Key} (from {entry.Value.Foreign})"));
        if (problems.Count > 0) {
            throw new InvalidDataException($"{source} does not fit the model.\n{string.Join("\n", problems)}");
        }
        changes.ForEach(change => change());

        void Take(string name, int[] shape, Action<Tensor> assign, bool turn = false) {
            if (!renamed.Remove(name, out (string Foreign, WeightSource Value) entry)) {
                problems.Add($"missing: {name}");
            } else if (turn && entry.Value.Shape.Length is not 2) {
                problems.Add($"not a matrix: {entry.Foreign}, needed for {name}");
            } else if (!WithoutOnes(turn ? [.. entry.Value.Shape.Reverse()] : entry.Value.Shape).SequenceEqual(WithoutOnes(shape))) {
                problems.Add($"wrong shape: {entry.Foreign} is [{string.Join(", ", entry.Value.Shape)}], and {name} is [{string.Join(", ", shape)}]");
            } else {
                changes.Add(() => assign((turn ? entry.Value.Read().T : entry.Value.Read()).Reshape(shape)));
            }
        }
    }

    /// <summary>The way back: the tensors of a published file, with the numbers that the model has now. So a model that was trained further can be saved for the program that it came from. <see cref="Module.Adapters"/> are worked into the weights.</summary>
    /// <param name="published">All tensors of the file that the model was loaded from.</param>
    /// <param name="model">The model.</param>
    /// <param name="rename">The function that was used for loading.</param>
    /// <param name="outputsFirst">As for loading.</param>
    /// <param name="prepare">What was done with the tensors before loading, such as <see cref="Split(IReadOnlyDictionary{string, WeightSource}, string, string[])"/>, or null. Cuts and changes must come from <see cref="WeightSource.Rows"/> and <see cref="WeightSource.Change"/>, so that there is a way back.</param>
    /// <returns>Tensors by their published names. Those that the model does not use are left out, so copy these from the old file if you need them.</returns>
    public static Dictionary<string, Tensor> Export(Dictionary<string, WeightSource> published, Module model, Func<string, string?> rename, bool outputsFirst = false,
                                                    Func<Dictionary<string, WeightSource>, Dictionary<string, WeightSource>>? prepare = null) {
        using IDisposable pause = Autograd.NoGrad();
        Dictionary<string, WeightAdapter> adapters = model.Adapters().ToDictionary(entry => entry.Name, entry => entry.Adapter);
        Dictionary<string, (Func<Tensor> Value, bool IsTurned)> own = model.NamedParameters().Where(entry => !adapters.Keys.Any(name => entry.Name.StartsWith(name + ".", StringComparison.Ordinal)))
            .ToDictionary(entry => entry.Name, entry => ((Func<Tensor>) (() => Current(entry.Name, entry.Value)), outputsFirst && entry.Value.OutputsLast));
        foreach ((string name, Buffer buffer) in model.NamedBuffers()) {
            own[name] = (() => buffer.Value, false);
        }
        Dictionary<WeightSource, string> names = new(published.Select(entry => KeyValuePair.Create(entry.Value, entry.Key)), ReferenceEqualityComparer.Instance);
        Dictionary<string, float[]> before = [], after = [];
        foreach ((string foreign, WeightSource source) in prepare?.Invoke(published) ?? published) {
            if (rename(foreign) is not string name) {
                continue;
            }
            if (!own.Remove(name, out (Func<Tensor> Value, bool IsTurned) entry)) {
                throw new InvalidDataException($"The model has no weight {name} (from {foreign}).");
            }
            Tensor value = entry.Value();
            value = entry.IsTurned ? value.T : value;
            if (!WithoutOnes(value.Shape).SequenceEqual(WithoutOnes(source.Shape))) {
                throw new InvalidDataException($"{foreign} is [{string.Join(", ", source.Shape)}], but {name} is now [{string.Join(", ", value.Shape)}].");
            }
            WeightSource root = source;
            int start = 0;
            while (root.From is (WeightSource larger, int first, Func<Tensor, Tensor> back)) {
                value = back(value);
                start += first;
                root = larger;
            }
            if (!names.TryGetValue(root, out string? whole)) {
                throw new NotSupportedException($"{foreign} was changed while loading, and the way back is not known. So this kind of model cannot be saved in its published form.");
            }
            if (!after.TryGetValue(whole, out float[]? numbers)) {
                before[whole] = published[whole].Read().ToArray();
                after[whole] = numbers = [.. before[whole]];
            }
            value.ToArray().CopyTo(numbers, start * (source.Shape.Length is 0 ? 1 : source.Shape[1..].Aggregate(1, (product, size) => product * size)));
        }
        if (own.Count > 0) {
            throw new InvalidDataException($"The published file has no place for {string.Join(", ", own.Keys)}.");
        }
        Dictionary<string, Tensor> result = [];
        foreach ((string name, WeightSource source) in published) {
            if (!after.TryGetValue(name, out float[]? numbers) && after.Keys.Where(other => published[other].Shape.AsSpan().SequenceEqual(source.Shape)).ToArray() is { Length: > 0 } alike) {
                // Some files hold the same weight under two names, and both have to change.
                float[] unused = source.Read().ToArray();
                numbers = alike.FirstOrDefault(other => unused.AsSpan().SequenceEqual(before[other])) is string twin ? after[twin] : null;
            }
            if (numbers is not null) {
                result[name] = Tensor.FromArray(numbers, source.Shape);
            }
        }
        return result;

        Tensor Current(string name, Parameter parameter) {
            if (parameter.Packed is not null) {
                throw new NotSupportedException($"{name} is packed as {parameter.Packed.Type}, which loses digits. Load the model with 32-bit floats to save it. To keep only what was trained, use Adapters.Save.");
            }
            return adapters.TryGetValue(name, out WeightAdapter? adapter) ? adapter.Apply(parameter.Value) : parameter.Value;
        }
    }

    /// <summary>Makes a function for <see cref="Load(string, Module, Func{string, string}, bool)"/> from patterns that are applied one after the other.</summary>
    /// <param name="rules">Regular expressions and what to put in their place. Null as replacement leaves out every tensor that matches.</param>
    /// <returns>The function.</returns>
    public static Func<string, string?> Rules(params (string Pattern, string? Replacement)[] rules) => name => {
        foreach ((string pattern, string? replacement) in rules) {
            if (replacement is not null) {
                name = Regex.Replace(name, pattern, replacement);
            } else if (Regex.IsMatch(name, pattern)) {
                return null;
            }
        }
        return name;
    };

    /// <summary>Cuts tensors that hold several weights in one, such as the joined queries, keys and values of PyTorch's attention.</summary>
    /// <param name="tensors">Tensors by their foreign names.</param>
    /// <param name="pattern">Regular expression for the names of the joined tensors.</param>
    /// <param name="replacements">What to put in place of the match, once for each part. The first dimension is cut into that many equal parts.</param>
    /// <returns>All tensors, with the joined ones replaced by their parts.</returns>
    public static Dictionary<string, Tensor> Split(IReadOnlyDictionary<string, Tensor> tensors, string pattern, params string[] replacements)
        => Split(tensors.ToDictionary(entry => entry.Key, entry => new WeightSource(entry.Value.Shape, () => entry.Value)), pattern, replacements).ToDictionary(entry => entry.Key, entry => entry.Value.Read());

    /// <summary>Cuts tensors that hold several weights in one, and reads them only when they are needed.</summary>
    /// <param name="tensors">Weights by their foreign names.</param>
    /// <param name="pattern">Regular expression for the names of the joined tensors.</param>
    /// <param name="replacements">What to put in place of the match, once for each part. The first dimension is cut into that many equal parts.</param>
    /// <returns>All weights, with the joined ones replaced by their parts.</returns>
    public static Dictionary<string, WeightSource> Split(IReadOnlyDictionary<string, WeightSource> tensors, string pattern, params string[] replacements) {
        Dictionary<string, WeightSource> result = [];
        foreach ((string name, WeightSource value) in tensors) {
            if (!Regex.IsMatch(name, pattern)) {
                result.Add(name, value);
                continue;
            }
            if (value.Shape.Length is 0 || value.Shape[0] % replacements.Length is not 0) {
                throw new InvalidDataException($"{name} is [{string.Join(", ", value.Shape)}] and cannot be cut into {replacements.Length} equal parts.");
            }
            int size = value.Shape[0] / replacements.Length;
            foreach ((int position, string replacement) in replacements.Index()) {
                result.Add(Regex.Replace(name, pattern, replacement), value.Rows(position * size, size));
            }
        }
        return result;
    }

    /// <summary>Sizes of 1 are only a matter of taste: [64] and [1, 64, 1, 1] hold the same numbers in the same order.</summary>
    static IEnumerable<int> WithoutOnes(int[] shape) => shape.Where(size => size is not 1);
}
