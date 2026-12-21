namespace Grove.Optim.Tests;

public class OptimizerTests {
    static Parameter MakeParameter() => Check.Param([1, -2], [0.5f, -1], 2);

    [Fact]
    public void Sgd() {
        var parameter = MakeParameter(); Tensor? velocity = null;
        Optimizers.SgdStep(parameter, ref velocity, 0.1f);
        Check.Close([0.95f, -1.9f], parameter.Value);
    }

    [Fact]
    public void Momentum() {
        var parameter = MakeParameter(); Tensor? velocity = null;
        Optimizers.SgdStep(parameter, ref velocity, 0.1f, 0.9f);
        Optimizers.SgdStep(parameter, ref velocity, 0.1f, 0.9f);
        Check.Close([0.855f, -1.71f], parameter.Value);
    }

    [Fact]
    public void Nesterov() {
        var parameter = MakeParameter(); Tensor? velocity = null;
        Optimizers.SgdStep(parameter, ref velocity, 0.1f, 0.9f, nesterov: true);
        Check.Close([0.905f, -1.81f], parameter.Value);
    }

    [Fact]
    public void Adagrad() {
        var parameter = MakeParameter(); Tensor? squaredSum = null;
        Optimizers.AdagradStep(parameter, ref squaredSum, 0.1f);
        Check.Close([0.9f, -1.9f], parameter.Value);
    }

    [Fact]
    public void Rmsprop() {
        var parameter = MakeParameter(); Tensor? s = null;
        Optimizers.RmspropStep(parameter, ref s, 0.1f);
        Check.Close([0, -1], parameter.Value);
    }

    [Fact]
    public void AdamFirstStepMovesByLearningRate() {
        var parameter = MakeParameter(); Tensor? firstMoment = null, velocity = null;
        Optimizers.AdamStep(parameter, ref firstMoment, ref velocity, 1, 0.1f);
        Check.Close([0.9f, -1.9f], parameter.Value);
    }

    [Fact]
    public void AdamWDecaysWeightsDirectly() {
        var parameter = MakeParameter(); Tensor? firstMoment = null, velocity = null;
        Optimizers.AdamStep(parameter, ref firstMoment, ref velocity, 1, 0.1f, weightDecay: 0.1f);
        Check.Close([0.89f, -1.88f], parameter.Value);
    }

    [Fact]
    public void AdamWithL2AddsDecayToTheGradient() {
        var parameter = Check.Param([1], [0], 1); Tensor? firstMoment = null, velocity = null;
        Optimizers.AdamStep(parameter, ref firstMoment, ref velocity, 1, 0.1f, weightDecay: 0.1f, decoupled: false);
        Check.Close([0.9f], parameter.Value);
    }

    [Fact]
    public void Lion() {
        var parameter = MakeParameter(); Tensor? firstMoment = null;
        Optimizers.LionStep(parameter, ref firstMoment, 0.1f);
        Check.Close([0.9f, -1.9f], parameter.Value);
        Check.Close([0.005f, -0.01f], firstMoment!);
    }

    [Fact]
    public void LambStepHasTheNormOfTheWeights() {
        var parameter = MakeParameter(); Tensor? firstMoment = null, velocity = null;
        Optimizers.LambStep(parameter, ref firstMoment, ref velocity, 1, 0.1f, weightDecay: 0);
        float change = MathF.Sqrt(2.5f) * 0.1f;   // lr * ||theta|| / sqrt(2) per element
        Check.Close([1 - change, -2 + change], parameter.Value);
    }

    [Fact]
    public void Adafactor() {
        var parameter = Check.Param([1, 1, 1, 1], [2, 2, 2, 2], 2, 2); Tensor? rowStatistic = null, columnStatistic = null;
        Optimizers.AdafactorStep(parameter, ref rowStatistic, ref columnStatistic, 1, 0.1f);
        Check.Close([0.9f, 0.9f, 0.9f, 0.9f], parameter.Value);
    }

    [Fact]
    public void AdafactorRelativeStepWhenNoRateIsGiven() {
        var parameter = Check.Param([1, 1, 1, 1], [2, 2, 2, 2], 2, 2); Tensor? rowStatistic = null, columnStatistic = null;
        Optimizers.AdafactorStep(parameter, ref rowStatistic, ref columnStatistic, 1, null);
        Check.Close([0.99f, 0.99f, 0.99f, 0.99f], parameter.Value);
    }

    [Fact]
    public void NewtonSchulzKeepsShapeAndNearlyOrthogonalizes() {
        var result = Optimizers.NewtonSchulz5(Check.Of([3, 0, 0, 3, 0, 0], 3, 2));
        Assert.Equal(new[] { 3, 2 }, result.Shape);
        var gram = result.T.MatMul(result).ToArray();
        Assert.InRange(gram[0], 0.4f, 1.6f);
        Check.Close(0, gram[1]);
    }

    [Fact]
    public void MuonMovesAgainstTheGradient() {
        var parameter = Check.Param([0, 0, 0, 0], [1, 0, 0, 1], 2, 2); Tensor? buffer = null;
        Optimizers.MuonStep(parameter, ref buffer, 0.1f);
        var velocity = parameter.Value.ToArray();
        Assert.True(velocity[0] < 0 && velocity[3] < 0);
        Check.Close(0, velocity[1]);
    }
}

public class GradientTests {
    [Fact]
    public void ClipByNorm() {
        Parameter[] parameters = [Check.Param([0], [3], 1), Check.Param([0], [4], 1)];
        Check.Close(5, Gradients.ClipGradNorm(parameters, 1));
        Check.Close([0.6f], parameters[0].Grad);
        Check.Close([0.8f], parameters[1].Grad);
    }

    [Fact]
    public void ClipByValue() {
        var parameter = Check.Param([0, 0], [5, -5], 2);
        Gradients.ClipGradValue([parameter], 1);
        Check.Close([1, -1], parameter.Grad);
    }

    [Fact]
    public void Ema() {
        Parameter[] averaged = [Check.Param([1], [0], 1)], model = [Check.Param([3], [0], 1)];
        Gradients.EmaUpdate(averaged, model, 0.75f);
        Check.Close([1.5f], averaged[0].Value);
    }
}

public class BlockQuantizationTests {
    [Fact]
    public void ScalesArePerBlock() {
        var (codes, scales) = BlockQuantization.QuantizeBlockwise([1, -2, 0, 0, 4], blockSize: 2);
        Assert.Equal(new sbyte[] { 64, -127, 0, 0, 127 }, codes);
        Check.Close([2, 0, 4], scales);
    }

    [Fact]
    public void RoundTripIsClose() {
        float[] values = [0.1f, -0.7f, 0.33f];
        var (codes, scales) = BlockQuantization.QuantizeBlockwise(values);
        Check.Close(values, BlockQuantization.DequantizeBlockwise(codes, scales), 0.7 / 127);
    }
}
