using System.Text.RegularExpressions;
using Grove.Core;
using Grove.Nn;
using Buffer = Grove.Core.Buffer;

namespace Grove.IO;

/// <summary>A weight that is read only when it is needed, so that a large file never has to be in memory as a whole.</summary>
/// <param name="Shape">Size of each dimension.</param>
/// <param name="Read">Reads the numbers.</param>
public sealed record WeightSource(int[] Shape, Func<Tensor> Read);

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
                result.Add(Regex.Replace(name, pattern, replacement), new WeightSource([size, .. value.Shape[1..]], () => value.Read().Slice(0, position * size, (position + 1) * size)));
            }
        }
        return result;
    }

    /// <summary>Sizes of 1 are only a matter of taste: [64] and [1, 64, 1, 1] hold the same numbers in the same order.</summary>
    static IEnumerable<int> WithoutOnes(int[] shape) => shape.Where(size => size is not 1);
}
