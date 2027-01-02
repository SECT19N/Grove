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
        CheckTracked();
        if (!gradient.shape.AsSpan().SequenceEqual(shape)) {
            throw new ArgumentException("The gradient must have the shape of the tensor.", nameof(gradient));
        }
        PassBack(gradient, ResultsBeforeInputs(), null, (tensor, total) => {
            if (tensor.edges.Length > 0) {
                return false;
            }
            tensor.Collect(total);
            return true;
        });
    }

    /// <summary>Computes how this one-element tensor changes with other tensors, which may lie in the middle of a network. The gradients of weights and of tracked tensors stay as they are.</summary>
    /// <param name="tensors">Tensors that this one was computed from while gradients were recorded.</param>
    /// <returns>One gradient for each tensor, in the same order and shape. It is zero for tensors without influence.</returns>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.GradientsOf" /></example>
    public Tensor[] GradientsOf(params Tensor[] tensors) {
        if (storage.Length is not 1) {
            throw new InvalidOperationException($"GradientsOf needs a one-element tensor, got shape [{string.Join(", ", shape)}].");
        }
        CheckTracked();
        List<Tensor> order = ResultsBeforeInputs();
        HashSet<Tensor> wanted = [.. tensors], useful = [];
        for (int i = order.Count - 1; i >= 0; i--) {                    // from the inputs to the result
            if (wanted.Contains(order[i]) || Array.Exists(order[i].edges, edge => useful.Contains(edge.Parent))) {
                useful.Add(order[i]);
            }
        }
        Dictionary<Tensor, Tensor> found = [];
        PassBack(Ones(shape), order, useful, (tensor, total) => {
            if (!wanted.Contains(tensor)) {
                return false;
            }
            found[tensor] = total;
            return true;
        });
        return Array.ConvertAll(tensors, tensor => found.TryGetValue(tensor, out Tensor? gradient) ? gradient : Zeros(tensor.shape));
    }

    private void CheckTracked() {
        if (!RequiresGrad) {
            throw new InvalidOperationException("Nothing in this result tracks gradients.");
        }
    }

    /// <summary>Walks from this result to its inputs and reports the finished gradient of each tensor on the way.</summary>
    /// <param name="gradient">Gradient of this tensor.</param>
    /// <param name="order">Result of <see cref="ResultsBeforeInputs"/>.</param>
    /// <param name="useful">Only these tensors are visited, or null for all.</param>
    /// <param name="report">Called once for each visited tensor. It returns true if the gradient is kept.</param>
    private void PassBack(Tensor gradient, List<Tensor> order, HashSet<Tensor>? useful, Func<Tensor, Tensor, bool> report) {
        using IDisposable pause = Autograd.NoGrad();
        using IDisposable? backward = OperationMeter.Current?.Backward();
        using IDisposable? arrays = Arrays.Follow();
        PartialGradient start = new(shape);
        start.Add(gradient);
        Dictionary<Tensor, PartialGradient> partial = new() { [this] = start };
        foreach (Tensor tensor in order) {
            if (!partial.Remove(tensor, out PartialGradient? finished)) {
                continue;
            }
            Tensor total = finished.Total;
            if (report(tensor, total)) {
                Arrays.Leave(total.storage.Present);
            }
            foreach (Edge edge in tensor.edges) {
                if (useful?.Contains(edge.Parent) is false) {
                    continue;
                }
                if (!partial.TryGetValue(edge.Parent, out PartialGradient? sum)) {
                    partial[edge.Parent] = sum = new PartialGradient(edge.Parent.shape);
                }
                if (edge.Compute is not null) {
                    int mark = Arrays.Mark();
                    Tensor contribution = edge.Compute(total);
                    Arrays.Sweep(mark, contribution.storage.Present);
                    Arrays.Hold(contribution.storage.Present);
                    sum.Add(contribution);
                    Arrays.Release(contribution.storage.Present);
                } else {
                    using OperationStep? step = OperationMeter.Step(edge.Name, total.storage.Length);
                    if (edge.AccumulateOnDevice is not null && DeviceForGradient(total, edge.Parent, sum.IsOnDevice) is Device device && sum.WritableOn(device) is DeviceArray target) {
                        edge.AccumulateOnDevice(total, device, target);
                        OperationMeter.RanOnDevice();
                    } else {
                        float[] own = sum.Writable();
                        int mark = Arrays.Mark();
                        edge.Accumulate!(total, own);
                        Arrays.Sweep(mark, null);
                    }
                }
            }
            Arrays.Release(finished.Held);
        }
    }

    /// <summary>Same values as a leaf that belongs to a weight.</summary>
    /// <param name="parameter">The weight that collects the gradient.</param>
    /// <returns>The leaf.</returns>
    internal Tensor AsLeafOf(Parameter parameter) => new(storage, shape) { owner = parameter, RequiresGrad = parameter.IsTrainable };

    /// <summary>Marks a result that was calculated outside of Grove's own operations. Asking for gradients through it, or writing it down, gives an error instead of wrong numbers.</summary>
    /// <param name="result">The result.</param>
    /// <param name="name">What was calculated.</param>
    /// <param name="inputs">What it was calculated from.</param>
    /// <returns>The result.</returns>
    internal static Tensor WithoutGradient(Tensor result, string name, params Tensor[] inputs) => OperationTrace.Add(name, Record(result, Array.ConvertAll(inputs, input => new Edge(input,
        _ => throw new NotSupportedException($"Gradients cannot pass through '{name}', because it calculates with rounded numbers.")))), inputs);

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
