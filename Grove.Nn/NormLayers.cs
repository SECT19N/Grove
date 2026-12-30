using Grove.Core;
using Buffer = Grove.Core.Buffer;

namespace Grove.Nn;

/// <summary>Batch normalization of [batch, channels, ...].</summary>
/// <remarks>The usual norm for CNNs, right after a convolution. Use <see cref="GroupNorm"/> for batches of fewer than about 8 samples, and <see cref="LayerNorm"/> for texts and series. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="BatchNorm" /></example>
public sealed class BatchNorm : Module {
    private readonly float momentum;
    private readonly float epsilon;
    private Parameter? scale;
    private Parameter? shift;
    private Buffer? runningMean;
    private Buffer? runningVariance;

    /// <summary>Creates the layer.</summary>
    /// <param name="momentum">Share of each batch in the running statistics.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public BatchNorm(float momentum = 0.1f, float epsilon = 1e-5f) {
        this.momentum = momentum;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (scale is null) {
            int[] shape = ChannelShape(input);
            scale = AddParameter("scale", Tensor.Ones(shape));
            shift = AddParameter("shift", Tensor.Zeros(shape));
            runningMean = AddBuffer("runningMean", Tensor.Zeros(shape));
            runningVariance = AddBuffer("runningVariance", Tensor.Ones(shape));
        }
        return Norms.BatchNorm(input, scale.Value, shift!.Value, ref runningMean!.Value, ref runningVariance!.Value, IsTraining && !IsFrozen,
                               momentum, epsilon);
    }

    /// <summary>Shape with one value per channel that broadcasts against the input.</summary>
    /// <param name="input">Tensor shaped [batch, channels, ...].</param>
    /// <returns>The shape [1, channels, 1, ...].</returns>
    internal static int[] ChannelShape(Tensor input) {
        int[] shape = new int[input.Rank];
        Array.Fill(shape, 1);
        shape[1] = input.Size(1);
        return shape;
    }
}

/// <summary>Normalizes groups of channels within each sample.</summary>
/// <remarks>Use it instead of <see cref="BatchNorm"/> for small batches, and for diffusion models. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class GroupNorm : Module {
    private readonly int groups;
    private readonly float epsilon;
    private Parameter? scale;
    private Parameter? shift;

    /// <summary>Creates the layer.</summary>
    /// <param name="groups">Number of channel groups.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public GroupNorm(int groups, float epsilon = 1e-5f) {
        this.groups = groups;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (scale is null) {
            int[] shape = BatchNorm.ChannelShape(input);
            scale = AddParameter("scale", Tensor.Ones(shape));
            shift = AddParameter("shift", Tensor.Zeros(shape));
        }
        return Norms.GroupNorm(input, groups, scale.Value, shift!.Value, epsilon);
    }
}

/// <summary>Normalizes each channel of each sample on its own.</summary>
/// <remarks>Use it to change the style of images, where the contrast of a single image should not matter. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class InstanceNorm : Module {
    private readonly float epsilon;
    private Parameter? scale;
    private Parameter? shift;

    /// <summary>Creates the layer.</summary>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public InstanceNorm(float epsilon = 1e-5f) => this.epsilon = epsilon;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (scale is null) {
            int[] shape = BatchNorm.ChannelShape(input);
            scale = AddParameter("scale", Tensor.Ones(shape));
            shift = AddParameter("shift", Tensor.Zeros(shape));
        }
        return Norms.InstanceNorm(input, scale.Value, shift!.Value, epsilon);
    }
}

/// <summary>Normalizes over the last dimension.</summary>
/// <remarks>The usual norm for transformers, series and tables. It does not depend on the other samples in the batch. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="LayerNorm" /></example>
public sealed class LayerNorm : Module {
    private readonly float epsilon;
    private readonly bool skipShift;
    private Parameter? scale;
    private Parameter? shift;

    /// <summary>Creates the layer.</summary>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="skipShift">Leave out the learned shift, as ModernBERT does.</param>
    public LayerNorm(float epsilon = 1e-5f, bool skipShift = false) {
        this.epsilon = epsilon;
        this.skipShift = skipShift;
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (scale is null) {
            scale = AddParameter("scale", Tensor.Ones(input.Size(-1)));
            shift = skipShift ? null : AddParameter("shift", Tensor.Zeros(input.Size(-1)));
        }
        return Norms.LayerNorm(input, scale.Value, shift?.Value ?? Tensor.Zeros(1), epsilon);
    }
}

/// <summary>Divides by the root mean square of the last dimension.</summary>
/// <remarks>Use it like <see cref="LayerNorm"/>. It is a little cheaper, and newer language models have it. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class RmsNorm : Module {
    private readonly float epsilon;
    private Parameter? scale;

    /// <summary>Creates the layer.</summary>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public RmsNorm(float epsilon = 1e-6f) => this.epsilon = epsilon;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        scale ??= AddParameter("scale", Tensor.Ones(input.Size(-1)));
        return Norms.RmsNorm(input, scale.Value, epsilon);
    }
}
