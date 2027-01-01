using Grove.Core;

namespace Grove.Nn;

/// <summary>A model with several named inputs or outputs, such as a photo and a table row that lead to a price and a class.</summary>
/// <remarks>Use it if a model sees several things, such as a photo and a table row, or gives several answers. Combine it with <see cref="MultiLoss"/>. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="MultiModule" /></example>
public abstract class MultiModule : Module {
    private Dictionary<string, int[]>? inputShapes;

    /// <inheritdoc/>
    public sealed override IReadOnlyDictionary<string, int[]> InputShapes => inputShapes ?? [];

    /// <summary>Runs the model.</summary>
    /// <param name="inputs">Inputs by name.</param>
    /// <returns>Outputs by name.</returns>
    public IReadOnlyDictionary<string, Tensor> Forward(IReadOnlyDictionary<string, Tensor> inputs) {
        inputShapes ??= inputs.ToDictionary(entry => entry.Key, entry => entry.Value.Shape);
        IReadOnlyDictionary<string, Tensor> outputs = null!;
        Observe(inputs.Values.First(), () => {
            outputs = Run(inputs);
            return outputs.Values.First();
        });
        return outputs;
    }

    /// <summary>The work of the model. Call Forward on the modules inside.</summary>
    /// <param name="inputs">Inputs by name.</param>
    /// <returns>Outputs by name.</returns>
    protected abstract IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs);

    /// <inheritdoc/>
    protected sealed override Tensor Run(Tensor input) => throw new NotSupportedException($"{GetType().Name} has named inputs. Pass a dictionary to Forward, Build and Predict, and MultiSample to the trainer.");

    /// <summary>Creates all weights by running the model once. Needed before loading saved weights into a new model.</summary>
    /// <param name="sampleInputs">Any inputs of the right shapes, by name.</param>
    public void Build(IReadOnlyDictionary<string, Tensor> sampleInputs) => BuildWith(() => Forward(sampleInputs));
}

/// <summary>A loss that sees all outputs of a <see cref="MultiModule"/> and all targets at once.</summary>
/// <remarks>Derive from it if outputs have to be compared together. If each output has its own target, <see cref="MultiLoss"/> is enough. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public abstract class NamedLoss : Loss {
    /// <summary>Computes the loss.</summary>
    /// <param name="predictions">Model outputs by name.</param>
    /// <param name="targets">Wanted outputs by name.</param>
    /// <returns>A one-element tensor with the loss.</returns>
    public abstract Tensor Compute(IReadOnlyDictionary<string, Tensor> predictions, IReadOnlyDictionary<string, Tensor> targets);

    /// <inheritdoc/>
    public sealed override Tensor Compute(Tensor prediction, Tensor target) => throw new NotSupportedException("This loss needs a model with named outputs.");

    /// <summary>Gets a tensor by its name, with an error that lists the names if it is missing.</summary>
    /// <param name="values">Tensors by name.</param>
    /// <param name="name">Name to look for.</param>
    /// <param name="kind">What it is, for the error, such as "target".</param>
    /// <returns>The tensor.</returns>
    protected static Tensor Find(IReadOnlyDictionary<string, Tensor> values, string name, string kind)
        => values.TryGetValue(name, out Tensor? value) ? value : throw new ArgumentException($"There is no {kind} called '{name}'. There is: {string.Join(", ", values.Keys)}.");
}

/// <summary>Adds up one loss for each output of a <see cref="MultiModule"/>.</summary>
/// <remarks>Use it with a <see cref="MultiModule"/>. Choose the weights so that no part is much larger than the others. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/LossExamples.cs" region="MultiLoss" /></example>
public sealed class MultiLoss : NamedLoss {
    private readonly (string Output, Loss Loss, float Weight)[] parts;

    /// <summary>Creates the loss.</summary>
    /// <param name="parts">Name of an output, its loss, and how much it counts. Outputs that are not listed do not train the model.</param>
    public MultiLoss(params (string Output, Loss Loss, float Weight)[] parts) {
        if (parts.Length is 0 || parts.DistinctBy(part => part.Output).Count() != parts.Length) {
            throw new ArgumentException("Give each output one loss, and at least one in total.", nameof(parts));
        }
        this.parts = parts;
    }

    /// <summary>The outputs with their losses and weights.</summary>
    public IReadOnlyList<(string Output, Loss Loss, float Weight)> Parts => parts;

    /// <inheritdoc/>
    public override Tensor Compute(IReadOnlyDictionary<string, Tensor> predictions, IReadOnlyDictionary<string, Tensor> targets) {
        Tensor? total = null;
        foreach ((string output, Loss loss, float weight) in parts) {
            Tensor value = weight * loss.Compute(Find(predictions, output, "model output"), Find(targets, output, "target"));
            total = total is null ? value : total + value;
        }
        return total!;
    }
}
