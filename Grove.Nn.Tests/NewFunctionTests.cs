namespace Grove.Nn.Tests;

/// <summary>Tests for the further activation functions.</summary>
public class ExtraActivationTests {
    /// <summary>Sample input shared by the tests.</summary>
    /// <returns>The tensor.</returns>
    static Tensor MakeInput() => Check.Of([-1, 0, 2], 3);

    /// <summary>ELU values.</summary>
    [Fact] public void Elu() => Check.Close([-0.632121f, 0, 2], Activations.Elu(MakeInput()));

    /// <summary>SELU values.</summary>
    [Fact] public void Selu() => Check.Close([-1.111331f, 0, 2.101402f], Activations.Selu(MakeInput()));

    /// <summary>Learned slope below zero.</summary>
    [Fact] public void PRelu() => Check.Close([-0.5f, 0, 2], Activations.PRelu(MakeInput(), Check.Of([0.5f], 1)));

    /// <summary>Values are capped at 6.</summary>
    [Fact] public void Relu6() => Check.Close([0, 3, 6], Activations.Relu6(Check.Of([-1, 3, 9], 3)));

    /// <summary>Softplus values.</summary>
    [Fact] public void Softplus() => Check.Close([0.313262f, 0.693147f, 2.126928f], Activations.Softplus(MakeInput()));

    /// <summary>Large inputs stay finite.</summary>
    [Fact] public void SoftplusDoesNotOverflow() => Check.Close([200], Activations.Softplus(Check.Of([200], 1)));

    /// <summary>Mish values.</summary>
    [Fact] public void Mish() => Check.Close([-0.303401f, 0, 1.943959f], Activations.Mish(MakeInput()));

    /// <summary>Hard swish values.</summary>
    [Fact] public void HardSwish() => Check.Close([-0.333333f, 0, 1.666667f], Activations.HardSwish(MakeInput()));

    /// <summary>One half gates the other.</summary>
    [Fact] public void Glu() => Check.Close([1, 1], [2], Activations.Glu(Check.Of([4, 0], 1, 2)));
}

/// <summary>Tests for noise, dropout variants and penalties.</summary>
public class ExtraRegularizationTests {
    /// <summary>A channel is kept or dropped as a whole.</summary>
    [Fact] public void SpatialDropoutDropsWholeChannels() {
        float[] output = Regularization.SpatialDropout(Tensor.Ones(1, 64, 3), 0.5f, training: true).ToArray();
        for (int channel = 0; channel < 64; channel++) {
            Assert.True(output[3 * channel] == output[3 * channel + 1] && output[3 * channel] == output[3 * channel + 2]);
        }
    }

    /// <summary>The statistics survive dropout.</summary>
    [Fact] public void AlphaDropoutKeepsMeanAndVariance() {
        float[] output = Regularization.AlphaDropout(Tensor.Randn(100_000), 0.2f, training: true).ToArray();
        Check.Close(0, output.Average(), 0.03);
        Check.Close(1, output.Average(value => value * value), 0.05);
    }

    /// <summary>Evaluation leaves the input unchanged.</summary>
    [Fact] public void NoiseIsOffInEvaluation() {
        Tensor input = Tensor.Ones(4);
        Assert.Same(input, Regularization.GaussianNoise(input, 1, training: false));
        Assert.Same(input, Regularization.GaussianDropout(input, 0.5f, training: false));
        Assert.Same(input, Regularization.AlphaDropout(input, 0.5f, training: false));
        Assert.Same(input, Regularization.SpatialDropout(input, 0.5f, training: false));
    }

    /// <summary>L1 and L2 penalties.</summary>
    [Fact] public void Penalties() {
        Tensor[] weights = [Check.Of([1, -2], 2), Check.Of([3], 1)];
        Check.Close(0.6, Regularization.L1Penalty(weights, 0.1f).Item());
        Check.Close(1.4, Regularization.L2Penalty(weights, 0.1f).Item());
    }
}

/// <summary>Tests for the further normalizations.</summary>
public class ExtraNormTests {
    /// <summary>Batch norm on [batch, channels, time].</summary>
    [Fact] public void BatchNormWorksOnSequences() {
        Tensor mean = Tensor.Zeros(1, 1, 1), variance = Tensor.Ones(1, 1, 1);
        Tensor output = Norms.BatchNorm(Check.Of([1, 3], 1, 1, 2), Tensor.Ones(1, 1, 1), Tensor.Zeros(1, 1, 1),
                                        ref mean, ref variance, training: true);
        Check.Close([-1, 1], output);
        Check.Close([0.2f], mean);
    }

    /// <summary>Weights get the requested length.</summary>
    [Fact] public void WeightNorm()
        => Check.Close([1.2f, 1.6f], Norms.WeightNorm(Check.Of([3, 4], 1, 2), Check.Of([2], 1, 1)));

    /// <summary>The largest singular value becomes 1.</summary>
    [Fact] public void SpectralNormMakesTheLargestStretchOne()
        => Check.Close([1, 0, 0, 0.5f], Norms.SpectralNorm(Check.Of([4, 0, 0, 2], 2, 2), iterations: 20));
}

/// <summary>Tests for the further losses.</summary>
public class ExtraLossTests {
    /// <summary>Builds a vector.</summary>
    /// <returns>The tensor.</returns>
    /// <param name="values">Elements of the vector.</param>
    static Tensor Vector(params float[] values) => Check.Of(values, values.Length);

    /// <summary>Hinge loss.</summary>
    [Fact] public void Hinge() => Check.Close(0.75, Losses.Hinge(Vector(0.5f, 2), Vector(-1, 1)).Item());

    /// <summary>Squared hinge loss.</summary>
    [Fact] public void SquaredHinge() => Check.Close(1.125, Losses.SquaredHinge(Vector(0.5f, 2), Vector(-1, 1)).Item());

    /// <summary>Poisson loss.</summary>
    [Fact] public void Poisson() => Check.Close(1, Losses.PoissonNll(Vector(0), Vector(5)).Item());

    /// <summary>Likelihood loss under a normal distribution.</summary>
    [Fact] public void GaussianNll() => Check.Close(0.5, Losses.GaussianNll(Vector(1), Vector(0), Vector(1)).Item());

    /// <summary>Log-cosh loss.</summary>
    [Fact] public void LogCosh() => Check.Close(Math.Log(Math.Cosh(1)), Losses.LogCosh(Vector(1), Vector(0)).Item());

    /// <summary>Ranking loss with a margin.</summary>
    [Fact] public void MarginRanking() => Check.Close(1.5, Losses.MarginRanking(Vector(1), Vector(2), Vector(1), 0.5f).Item());

    /// <summary>Vectors with the same direction have distance 0.</summary>
    [Fact] public void CosineDistanceOfParallelVectorsIsZero()
        => Check.Close(0, Losses.CosineDistance(Check.Of([1, 2], 1, 2), Check.Of([2, 4], 1, 2)).Item());

    /// <summary>Ignored targets do not count.</summary>
    [Fact] public void CrossEntropyIgnoresPadding() {
        Tensor logits = Check.Of([0, 0, 9, -9], 1, 2, 2);
        Check.Close(Math.Log(2), Losses.MaskedCrossEntropy(logits, Check.Of([0, -100], 1, 2)).Item());
    }

    /// <summary>Class weights change the average.</summary>
    [Fact] public void CrossEntropyWeighsClasses() {
        Tensor logits = Check.Of([0, 0, 0, 2], 2, 2);
        double first = Math.Log(2), second = Math.Log(1 + Math.Exp(-2));
        Check.Close((3 * first + second) / 4,
                    Losses.MaskedCrossEntropy(logits, Vector(0, 1), classWeights: Vector(3, 1)).Item());
    }
}

/// <summary>Tests for the further initializers.</summary>
public class ExtraInitializerTests {
    /// <summary>Standard deviation around zero.</summary>
    /// <returns>The deviation.</returns>
    /// <param name="tensor">Values to measure.</param>
    static double Std(Tensor tensor) => Math.Sqrt(tensor.ToArray().Average(value => (double) value * value));

    /// <summary>LeCun normal spread.</summary>
    [Fact] public void LecunNormal() => Check.Close(0.1, Std(Initializers.LecunNormal([100, 100])), 0.01);

    /// <summary>LeCun uniform limits.</summary>
    [Fact] public void LecunUniform()
        => Assert.All(Initializers.LecunUniform([100, 100]).ToArray(), value => Assert.InRange(value, -0.1733f, 0.1733f));

    /// <summary>A truncated tensor has the shape and range asked for.</summary>
    [Fact] public void TruncatedNormalTensor() {
        Tensor tensor = Initializers.TruncatedNormal([50, 4], 0, 1, -0.5f, 0.5f, new Random(1));
        Assert.Equal([50, 4], tensor.Shape);
        Assert.All(tensor.ToArray(), value => Assert.InRange(value, -0.5f, 0.5f));
    }
}
