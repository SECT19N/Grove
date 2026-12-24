using Grove.Core;

namespace Grove.Nn;

/// <summary>Zero for negative values.</summary>
public sealed class Relu : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Relu(input);
}

/// <summary>Smooth version of ReLU.</summary>
public sealed class Gelu : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Gelu(input);
}

/// <summary>input * sigmoid(input).</summary>
public sealed class Silu : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Silu(input);
}

/// <summary>Squashes values to between 0 and 1.</summary>
public sealed class Sigmoid : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Sigmoid(input);
}

/// <summary>Squashes values to between -1 and 1.</summary>
public sealed class Tanh : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Tanh(input);
}

/// <summary>Scaled ELU that keeps activations normalized.</summary>
public sealed class Selu : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Selu(input);
}

/// <summary>ReLU capped at 6.</summary>
public sealed class Relu6 : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Relu6(input);
}

/// <summary>Smooth, always positive version of ReLU.</summary>
public sealed class Softplus : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Softplus(input);
}

/// <summary>input * tanh(softplus(input)).</summary>
public sealed class Mish : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Mish(input);
}

/// <summary>Cheap piecewise version of SiLU.</summary>
public sealed class HardSwish : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.HardSwish(input);
}

/// <summary>ReLU with a small fixed slope below zero.</summary>
public sealed class LeakyRelu : Module {
    private readonly float slope;

    /// <summary>Creates the layer.</summary>
    /// <param name="slope">Slope below zero.</param>
    public LeakyRelu(float slope = 0.01f) => this.slope = slope;

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.LeakyRelu(input, slope);
}

/// <summary>Smooth curve below zero that levels off.</summary>
public sealed class Elu : Module {
    private readonly float alpha;

    /// <summary>Creates the layer.</summary>
    /// <param name="alpha">How far below zero the output can go.</param>
    public Elu(float alpha = 1f) => this.alpha = alpha;

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Elu(input, alpha);
}

/// <summary>Turns scores into probabilities along one dimension.</summary>
public sealed class Softmax : Module {
    private readonly int dim;

    /// <summary>Creates the layer.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    public Softmax(int dim = -1) => this.dim = dim;

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Softmax(input, dim);
}

/// <summary>Logarithm of softmax.</summary>
public sealed class LogSoftmax : Module {
    private readonly int dim;

    /// <summary>Creates the layer.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    public LogSoftmax(int dim = -1) => this.dim = dim;

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.LogSoftmax(input, dim);
}

/// <summary>Splits a dimension in half and gates one half with the other.</summary>
public sealed class Glu : Module {
    private readonly int dim;

    /// <summary>Creates the layer.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    public Glu(int dim = -1) => this.dim = dim;

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Glu(input, dim);
}

/// <summary>ReLU with learned slopes below zero.</summary>
public sealed class PRelu : Module {
    private readonly int count;
    private readonly float startingSlope;
    private Parameter? slopes;

    /// <summary>Creates the layer.</summary>
    /// <param name="count">1 to share one slope, or the size of the last dimension.</param>
    /// <param name="startingSlope">Slope before training.</param>
    public PRelu(int count = 1, float startingSlope = 0.25f) {
        this.count = count;
        this.startingSlope = startingSlope;
    }

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) {
        slopes ??= AddParameter("slopes", Tensor.Full(startingSlope, count));
        return Activations.PRelu(input, slopes.Value);
    }
}

/// <summary>A cheap piecewise version of the sigmoid.</summary>
public sealed class HardSigmoid : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.HardSigmoid(input);
}

/// <summary>Limits values to -1..1.</summary>
public sealed class HardTanh : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.HardTanh(input);
}

/// <summary>input / (1 + |input|).</summary>
public sealed class Softsign : Module {
    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Softsign(input);
}

/// <summary>ELU whose slope is 1 at zero for every alpha.</summary>
public sealed class Celu : Module {
    private readonly float alpha;

    /// <summary>Creates the layer.</summary>
    /// <param name="alpha">How far negative values can go.</param>
    public Celu(float alpha = 1f) => this.alpha = alpha;

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) => Activations.Celu(input, alpha);
}

/// <summary>input * sigmoid(slope * input), with a learned slope.</summary>
public sealed class Swish : Module {
    private Parameter? slope;

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input) {
        slope ??= AddParameter("slope", Tensor.Ones(1));
        return input * (slope.Value * input).Sigmoid();
    }
}

/// <summary>Random choice along the last dimension that still passes gradients on. In evaluation it is a plain softmax.</summary>
public sealed class GumbelSoftmax : Module {
    private readonly float temperature;
    private readonly bool hard;

    /// <summary>Creates the layer.</summary>
    /// <param name="temperature">Low values give results close to a single choice.</param>
    /// <param name="hard">Return exactly one 1 per choice.</param>
    public GumbelSoftmax(float temperature = 1f, bool hard = false) {
        this.temperature = temperature;
        this.hard = hard;
    }

    /// <inheritdoc/>
    public override Tensor Forward(Tensor input)
        => IsTraining ? Activations.GumbelSoftmax(input, temperature, hard) : Activations.Softmax(input / temperature);
}
