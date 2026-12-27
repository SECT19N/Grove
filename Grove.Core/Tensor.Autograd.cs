namespace Grove.Core;

public sealed partial class Tensor {
    private Edge[] edges = [];
    private Parameter? owner;

    /// <summary>True if gradients flow into or through this tensor.</summary>
    public bool RequiresGrad { get; private set; }

    /// <summary>Gradient collected by <see cref="Backward()"/>, for tensors made with <see cref="TrackGradient"/>.</summary>
    public Tensor? Grad { get; private set; }

    /// <summary>Same values as a new starting point whose gradient is collected in <see cref="Grad"/>.</summary>
    /// <returns>The tracked tensor.</returns>
    public Tensor TrackGradient() => new(storage, shape) { RequiresGrad = true };

    /// <summary>Same values with no gradient.</summary>
    /// <returns>The same values, cut off from gradient tracking.</returns>
    public Tensor Detach() => OperationTrace.Add("Identity", new Tensor(storage, shape), this);

    /// <summary>Computes the gradient of this one-element tensor for every weight that was used. Gradients add up until they are cleared.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Backward" /></example>
    public void Backward() {
        if (storage.Length is not 1) {
            throw new InvalidOperationException($"Backward needs a one-element tensor, got shape [{string.Join(", ", shape)}].");
        }
        Backward(Ones(shape));
    }

    /// <summary>Backward pass from a tensor of any shape.</summary>
    /// <param name="gradient">Gradient of the final value with respect to this tensor.</param>
    public void Backward(Tensor gradient) {
        if (!RequiresGrad) {
            throw new InvalidOperationException("Nothing in this result tracks gradients.");
        }
        if (!gradient.shape.AsSpan().SequenceEqual(shape)) {
            throw new ArgumentException("The gradient must have the shape of the tensor.", nameof(gradient));
        }
        using IDisposable pause = Autograd.NoGrad();
        PartialGradient start = new(shape);
        start.Add(gradient);
        Dictionary<Tensor, PartialGradient> partial = new() { [this] = start };
        foreach (Tensor tensor in ResultsBeforeInputs()) {
            Tensor total = partial[tensor].Total;
            partial.Remove(tensor);
            if (tensor.edges.Length is 0) {
                tensor.Collect(total);
                continue;
            }
            foreach (Edge edge in tensor.edges) {
                if (!partial.TryGetValue(edge.Parent, out PartialGradient? sum)) {
                    partial[edge.Parent] = sum = new PartialGradient(edge.Parent.shape);
                }
                if (edge.Compute is not null) {
                    sum.Add(edge.Compute(total));
                } else {
                    edge.Accumulate!(total, sum.Writable());
                }
            }
        }
    }

    /// <summary>Same values as a leaf that belongs to a weight.</summary>
    /// <param name="parameter">The weight that collects the gradient.</param>
    /// <returns>The leaf.</returns>
    internal Tensor AsLeafOf(Parameter parameter) => new(storage, shape) { owner = parameter, RequiresGrad = parameter.IsTrainable };

    /// <summary>Remembers how to get from the gradient of a result to the gradients of its inputs.</summary>
    private static Tensor Record(Tensor result, params Edge[] inputs) {
        if (Autograd.IsRecording) {
            Edge[] tracked = Array.FindAll(inputs, edge => edge.Parent.RequiresGrad);
            if (tracked.Length > 0) {
                result.edges = tracked;
                result.RequiresGrad = true;
            }
        }
        return result;
    }

    /// <summary>Records a result with a single input.</summary>
    private Tensor Record(Tensor result, Func<Tensor, Tensor> backward) => Record(result, new Edge(this, backward));

    /// <summary>Stores the finished gradient of a starting point.</summary>
    private void Collect(Tensor gradient) {
        if (owner is not null) {
            owner.Grad = owner.Grad is null ? gradient : owner.Grad + gradient;
        } else {
            Grad = Grad is null ? gradient : Grad + gradient;
        }
    }

    /// <summary>All tensors behind this one, ordered so that each comes after everything computed from it.</summary>
    private List<Tensor> ResultsBeforeInputs() {
        List<Tensor> order = [];
        HashSet<Tensor> seen = [this];
        Stack<(Tensor Tensor, int NextEdge)> open = new([(this, 0)]);
        while (open.TryPop(out (Tensor Tensor, int NextEdge) entry)) {
            if (entry.NextEdge == entry.Tensor.edges.Length) {
                order.Add(entry.Tensor);
                continue;
            }
            open.Push((entry.Tensor, entry.NextEdge + 1));
            Tensor parent = entry.Tensor.edges[entry.NextEdge].Parent;
            if (seen.Add(parent)) {
                open.Push((parent, 0));
            }
        }
        order.Reverse();
        return order;
    }
}
