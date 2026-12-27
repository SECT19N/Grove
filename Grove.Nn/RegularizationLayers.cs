using Grove.Core;

namespace Grove.Nn;

/// <summary>Zeros random values during training.</summary>
/// <remarks>Use it if a model is much better on the training data than on new data. 0.1 to 0.5 is usual. In CNNs, put it only before the last layer. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Dropout" /></example>
public sealed class Dropout : Module {
    private readonly float probability;

    /// <summary>Creates the layer.</summary>
    /// <param name="probability">Chance of dropping each value.</param>
    public Dropout(float probability) => this.probability = probability;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Regularization.Dropout(input, probability, IsTraining);
}

/// <summary>Zeros whole channels during training.</summary>
public sealed class SpatialDropout : Module {
    private readonly float probability;

    /// <summary>Creates the layer.</summary>
    /// <param name="probability">Chance of dropping each channel.</param>
    public SpatialDropout(float probability) => this.probability = probability;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Regularization.SpatialDropout(input, probability, IsTraining);
}

/// <summary>Dropout that keeps mean and variance, for use with SELU.</summary>
public sealed class AlphaDropout : Module {
    private readonly float probability;

    /// <summary>Creates the layer.</summary>
    /// <param name="probability">Chance of dropping each value.</param>
    public AlphaDropout(float probability) => this.probability = probability;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Regularization.AlphaDropout(input, probability, IsTraining);
}

/// <summary>Multiplies by noise centered on 1 during training.</summary>
public sealed class GaussianDropout : Module {
    private readonly float probability;

    /// <summary>Creates the layer.</summary>
    /// <param name="probability">Sets the noise size to match dropout with this probability.</param>
    public GaussianDropout(float probability) => this.probability = probability;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Regularization.GaussianDropout(input, probability, IsTraining);
}

/// <summary>Adds noise during training.</summary>
public sealed class GaussianNoise : Module {
    private readonly float standardDeviation;

    /// <summary>Creates the layer.</summary>
    /// <param name="standardDeviation">Size of the noise.</param>
    public GaussianNoise(float standardDeviation) => this.standardDeviation = standardDeviation;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Regularization.GaussianNoise(input, standardDeviation, IsTraining);
}

/// <summary>Skips a whole branch for random samples during training. Put it inside a residual.</summary>
public sealed class DropPath : Module {
    private readonly float probability;

    /// <summary>Creates the layer.</summary>
    /// <param name="probability">Chance of dropping each sample.</param>
    public DropPath(float probability) => this.probability = probability;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) => Regularization.DropPath(input, probability, IsTraining);
}
