namespace Grove.Optim.Tests;

/// <summary>Tests for optimizer steps.</summary>
public class OptimizerTests {
    /// <summary>A parameter with a known gradient.</summary>
    /// <returns>The parameter.</returns>
    static Parameter MakeParameter() => Check.Param([1, -2], [0.5f, -1], 2);

    /// <summary>Plain gradient descent.</summary>
    [Fact]
    public void Sgd() {
        Parameter parameter = MakeParameter(); Tensor? velocity = null;
        Optimizers.SgdStep(parameter, ref velocity, 0.1f);
        Check.Close([0.95f, -1.9f], parameter.Value);
    }

    /// <summary>Gradient descent with momentum.</summary>
    [Fact]
    public void Momentum() {
        Parameter parameter = MakeParameter(); Tensor? velocity = null;
        Optimizers.SgdStep(parameter, ref velocity, 0.1f, 0.9f);
        Optimizers.SgdStep(parameter, ref velocity, 0.1f, 0.9f);
        Check.Close([0.855f, -1.71f], parameter.Value);
    }

    /// <summary>Nesterov momentum.</summary>
    [Fact]
    public void Nesterov() {
        Parameter parameter = MakeParameter(); Tensor? velocity = null;
        Optimizers.SgdStep(parameter, ref velocity, 0.1f, 0.9f, nesterov: true);
        Check.Close([0.905f, -1.81f], parameter.Value);
    }

    /// <summary>One Adagrad step.</summary>
    [Fact]
    public void Adagrad() {
        Parameter parameter = MakeParameter(); Tensor? squaredSum = null;
        Optimizers.AdagradStep(parameter, ref squaredSum, 0.1f);
        Check.Close([0.9f, -1.9f], parameter.Value);
    }

    /// <summary>One RMSProp step.</summary>
    [Fact]
    public void Rmsprop() {
        Parameter parameter = MakeParameter(); Tensor? s = null;
        Optimizers.RmspropStep(parameter, ref s, 0.1f);
        Check.Close([0, -1], parameter.Value);
    }

    /// <summary>The first Adam step has the size of the learning rate.</summary>
    [Fact]
    public void AdamFirstStepMovesByLearningRate() {
        Parameter parameter = MakeParameter(); Tensor? firstMoment = null, velocity = null;
        Optimizers.AdamStep(parameter, ref firstMoment, ref velocity, 1, 0.1f);
        Check.Close([0.9f, -1.9f], parameter.Value);
    }

    /// <summary>Several steps equal the formula, and neither old weights nor old averages that someone kept are changed.</summary>
    [Fact]
    public void AdamMatchesTheFormulaAndKeepsOldTensors() {
        const int Count = 37;
        const double Rate = 0.01, Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-8, Decay = 0.1;
        Tensor.Seed(4);
        Parameter parameter = new() { Value = Tensor.Randn(Count) };
        Tensor? first = null, second = null;
        double[] value = [.. parameter.Value.ToArray().Select(number => (double) number)], average = new double[Count], square = new double[Count];
        for (int step = 1; step <= 5; step++) {
            parameter.Grad = Tensor.Randn(Count);
            Tensor?[] kept = [parameter.Value, first, second];
            float[]?[] before = [.. kept.Select(tensor => tensor?.ToArray().ToArray())];
            Optimizers.AdamStep(parameter, ref first, ref second, step, (float) Rate, weightDecay: (float) Decay);
            float[] gradient = parameter.Grad.ToArray();
            for (int i = 0; i < Count; i++) {
                average[i] = Beta1 * average[i] + (1 - Beta1) * gradient[i];
                square[i] = Beta2 * square[i] + (1 - Beta2) * gradient[i] * gradient[i];
                value[i] -= Rate * (average[i] / (1 - Math.Pow(Beta1, step)) / (Math.Sqrt(square[i] / (1 - Math.Pow(Beta2, step))) + Epsilon) + Decay * value[i]);
            }
            for (int i = 0; i < kept.Length; i++) {
                Assert.Equal(before[i], kept[i]?.ToArray());
            }
        }
        Check.Close([.. value.Select(number => (float) number)], parameter.Value, 1e-4);
    }

    /// <summary>Decay is applied apart from the gradient.</summary>
    [Fact]
    public void AdamWDecaysWeightsDirectly() {
        Parameter parameter = MakeParameter(); Tensor? firstMoment = null, velocity = null;
        Optimizers.AdamStep(parameter, ref firstMoment, ref velocity, 1, 0.1f, weightDecay: 0.1f);
        Check.Close([0.89f, -1.88f], parameter.Value);
    }

    /// <summary>Decay goes through the moments.</summary>
    [Fact]
    public void AdamWithL2AddsDecayToTheGradient() {
        Parameter parameter = Check.Param([1], [0], 1); Tensor? firstMoment = null, velocity = null;
        Optimizers.AdamStep(parameter, ref firstMoment, ref velocity, 1, 0.1f, weightDecay: 0.1f, decoupled: false);
        Check.Close([0.9f], parameter.Value);
    }

    /// <summary>One Lion step.</summary>
    [Fact]
    public void Lion() {
        Parameter parameter = MakeParameter(); Tensor? firstMoment = null;
        Optimizers.LionStep(parameter, ref firstMoment, 0.1f);
        Check.Close([0.9f, -1.9f], parameter.Value);
        Check.Close([0.005f, -0.01f], firstMoment!);
    }

    /// <summary>The trust ratio scales the update.</summary>
    [Fact]
    public void LambStepHasTheNormOfTheWeights() {
        Parameter parameter = MakeParameter(); Tensor? firstMoment = null, velocity = null;
        Optimizers.LambStep(parameter, ref firstMoment, ref velocity, 1, 0.1f, weightDecay: 0);
        float change = MathF.Sqrt(2.5f) * 0.1f;   // lr * ||theta|| / sqrt(2) per element
        Check.Close([1 - change, -2 + change], parameter.Value);
    }

    /// <summary>One Adafactor step.</summary>
    [Fact]
    public void Adafactor() {
        Parameter parameter = Check.Param([1, 1, 1, 1], [2, 2, 2, 2], 2, 2); Tensor? rowStatistic = null, columnStatistic = null;
        Optimizers.AdafactorStep(parameter, ref rowStatistic, ref columnStatistic, 1, 0.1f);
        Check.Close([0.9f, 0.9f, 0.9f, 0.9f], parameter.Value);
    }

    /// <summary>The step size is chosen automatically.</summary>
    [Fact]
    public void AdafactorRelativeStepWhenNoRateIsGiven() {
        Parameter parameter = Check.Param([1, 1, 1, 1], [2, 2, 2, 2], 2, 2); Tensor? rowStatistic = null, columnStatistic = null;
        Optimizers.AdafactorStep(parameter, ref rowStatistic, ref columnStatistic, 1, null);
        Check.Close([0.99f, 0.99f, 0.99f, 0.99f], parameter.Value);
    }

    /// <summary>The result is close to orthogonal.</summary>
    [Fact]
    public void NewtonSchulzKeepsShapeAndNearlyOrthogonalizes() {
        Tensor result = Optimizers.NewtonSchulz5(Check.Of([3, 0, 0, 3, 0, 0], 3, 2));
        Assert.Equal([3, 2], result.Shape);
        float[] gram = result.T.MatMul(result).ToArray();
        Assert.InRange(gram[0], 0.4f, 1.6f);
        Check.Close(0, gram[1]);
    }

    /// <summary>Muon goes downhill.</summary>
    [Fact]
    public void MuonMovesAgainstTheGradient() {
        Parameter parameter = Check.Param([0, 0, 0, 0], [1, 0, 0, 1], 2, 2); Tensor? buffer = null;
        Optimizers.MuonStep(parameter, ref buffer, 0.1f);
        float[] velocity = parameter.Value.ToArray();
        Assert.True(velocity[0] < 0 && velocity[3] < 0);
        Check.Close(0, velocity[1]);
    }
}

/// <summary>Tests for gradient processing.</summary>
public class GradientTests {
    /// <summary>A weight without a gradient, such as that of an expert that no token chose, is left alone.</summary>
    [Fact]
    public void SkipsWeightsWithoutGradient() {
        Parameter used = Check.Param([0], [3], 1), idle = new() { Value = Tensor.Ones(1) };
        Check.Close(3, Gradients.ClipGradNorm([idle, used], 1));
        Gradients.ClipGradValue([idle, used], 0.5f);
        Check.Close([0.5f], used.Grad);
        Assert.Null(idle.Grad);
    }

    /// <summary>Gradients are scaled to the largest norm.</summary>
    [Fact]
    public void ClipByNorm() {
        Parameter[] parameters = [Check.Param([0], [3], 1), Check.Param([0], [4], 1)];
        Check.Close(5, Gradients.ClipGradNorm(parameters, 1));
        Check.Close([0.6f], parameters[0].Grad);
        Check.Close([0.8f], parameters[1].Grad);
    }

    /// <summary>Each gradient value is limited.</summary>
    [Fact]
    public void ClipByValue() {
        Parameter parameter = Check.Param([0, 0], [5, -5], 2);
        Gradients.ClipGradValue([parameter], 1);
        Check.Close([1, -1], parameter.Grad);
    }

    /// <summary>Running average of weights.</summary>
    [Fact]
    public void Ema() {
        Parameter[] averaged = [Check.Param([1], [0], 1)], model = [Check.Param([3], [0], 1)];
        Gradients.EmaUpdate(averaged, model, 0.75f);
        Check.Close([1.5f], averaged[0].Value);
    }
}

/// <summary>Tests for blockwise 8-bit storage.</summary>
public class BlockQuantizationTests {
    /// <summary>Each block has its own scale.</summary>
    [Fact]
    public void ScalesArePerBlock() {
        (sbyte[]? codes, float[]? scales) = BlockQuantization.QuantizeBlockwise([1, -2, 0, 0, 4], blockSize: 2);
        Assert.Equal(new sbyte[] { 64, -127, 0, 0, 127 }, codes);
        Check.Close([2, 0, 4], scales);
    }

    /// <summary>Restored values are near the originals.</summary>
    [Fact]
    public void RoundTripIsClose() {
        float[] values = [0.1f, -0.7f, 0.33f];
        (sbyte[]? codes, float[]? scales) = BlockQuantization.QuantizeBlockwise(values);
        Check.Close(values, BlockQuantization.DequantizeBlockwise(codes, scales), 0.7 / 127);
    }
}
