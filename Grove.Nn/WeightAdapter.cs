using Grove.Core;

namespace Grove.Nn;

/// <summary>Changes a weight whenever its module runs, while the stored weight stays as it is. Attach it with <see cref="Module.SetAdapter"/>.</summary>
public abstract class WeightAdapter {
    /// <summary>Weights of the adapter itself, by name. They are trained and saved with the model.</summary>
    public abstract IEnumerable<(string Name, Parameter Value)> Parameters { get; }

    /// <summary>Computes the weight that the module will use.</summary>
    /// <param name="weights">The stored weight.</param>
    /// <returns>A tensor of the same shape.</returns>
    public abstract Tensor Apply(Tensor weights);

    /// <summary>Runs a module while it sees the changed weight. Override it if there is a faster way than building the whole weight.</summary>
    /// <param name="target">The weight.</param>
    /// <param name="run">Runs the module.</param>
    /// <returns>What the function returned.</returns>
    public virtual Tensor Run(Parameter target, Func<Tensor> run) => target.With(Apply(target.Value), run);
}

/// <summary>Adds the product of two thin matrices to a weight (LoRA). With a learned length per output, it is DoRA.</summary>
public sealed class LowRankAdapter : WeightAdapter {
    private readonly int[] shape;
    private readonly bool outputsLast;

    /// <summary>Creates an adapter that has no effect until it is trained.</summary>
    /// <param name="target">Weight to adapt.</param>
    /// <param name="rank">Width of the thin matrices. Small numbers such as 8 are usual.</param>
    /// <param name="alpha">Strength of the correction. It is divided by the rank.</param>
    /// <param name="learnLength">Also learn the length of each output's weights (DoRA). Often a little better, and slower.</param>
    public LowRankAdapter(Parameter target, int rank = 8, float alpha = 16, bool learnLength = false) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rank);
        shape = target.Shape;
        if (shape.Length < 2) {
            throw new ArgumentException("Only weights with at least two dimensions can be adapted.", nameof(target));
        }
        outputsLast = target.OutputsLast;
        Rank = rank;
        Alpha = alpha;
        Down = new Parameter { Value = Initializers.HeUniform([rank, shape[1..].Aggregate(1, (product, size) => product * size)]) };
        Up = new Parameter { Value = Tensor.Zeros(shape[0], rank) };           // zeros: the module starts out unchanged
        Length = learnLength ? new Parameter { Value = Lengths(ByOutput(target.Value.Detach())) } : null;
    }

    /// <summary>Width of the thin matrices.</summary>
    public int Rank { get; }

    /// <summary>Strength of the correction before it is divided by the rank.</summary>
    public float Alpha { get; }

    /// <summary>First thin matrix, [rank, all but the first dimension of the weight].</summary>
    public Parameter Down { get; }

    /// <summary>Second thin matrix, [first dimension of the weight, rank].</summary>
    public Parameter Up { get; }

    /// <summary>Length of each output's weights, or null without DoRA.</summary>
    public Parameter? Length { get; }

    /// <inheritdoc/>
    public override IEnumerable<(string Name, Parameter Value)> Parameters => Length is null ? [("down", Down), ("up", Up)] : [("down", Down), ("up", Up), ("length", Length)];

    /// <inheritdoc/>
    public override Tensor Apply(Tensor weights) {
        Tensor changed = weights + (Alpha / Rank * Up.Value.MatMul(Down.Value)).Reshape(shape);
        if (Length is null) {
            return changed;
        }
        Tensor scaled = Norms.WeightNorm(ByOutput(changed), Length.Value);
        return outputsLast ? scaled.T.Reshape(shape) : scaled.Reshape(shape);
    }

    /// <inheritdoc/>
    public override Tensor Run(Parameter target, Func<Tensor> run)
        => Length is null ? target.WithAddition(Alpha / Rank * Up.Value, Down.Value, run) : base.Run(target, run);

    /// <summary>The weight as a matrix with one row per output.</summary>
    private Tensor ByOutput(Tensor weights) => outputsLast ? weights.Reshape(-1, shape[^1]).T : weights.Reshape(shape[0], -1);

    static Tensor Lengths(Tensor rows) => rows.Square().Sum(1, keepDim: true).Sqrt();
}
