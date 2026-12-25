namespace Grove.Optim.Tests;

/// <summary>Tests for the further optimizer steps.</summary>
public class ExtraOptimizerStepTests {
    /// <summary>A parameter with a known gradient.</summary>
    /// <returns>The parameter.</returns>
    static Parameter MakeParameter() => Check.Param([1, -2], [0.5f, -1], 2);

    /// <summary>One Adadelta step.</summary>
    [Fact] public void Adadelta() {
        Parameter parameter = MakeParameter();
        Tensor? squaredGradient = null, squaredUpdate = null;
        Optimizers.AdadeltaStep(parameter, ref squaredGradient, ref squaredUpdate, 1, rho: 0.9f, epsilon: 1e-6f);
        Check.Close([0.996838f, -1.996838f], parameter.Value);
    }

    /// <summary>One Adamax step.</summary>
    [Fact] public void Adamax() {
        Parameter parameter = MakeParameter();
        Tensor? firstMoment = null, largest = null;
        Optimizers.AdamaxStep(parameter, ref firstMoment, ref largest, 1, 0.1f);
        Check.Close([0.9f, -1.9f], parameter.Value);
    }

    /// <summary>One NAdam step.</summary>
    [Fact] public void NAdam() {
        Parameter parameter = MakeParameter();
        Tensor? firstMoment = null, secondMoment = null;
        Optimizers.NAdamStep(parameter, ref firstMoment, ref secondMoment, 1, 0.1f);
        Check.Close([0.852632f, -1.852632f], parameter.Value);
    }

    /// <summary>The first step ignores the second moment.</summary>
    [Fact] public void RAdamStartsAsMomentumOnly() {
        Parameter parameter = MakeParameter();
        Tensor? firstMoment = null, secondMoment = null;
        Optimizers.RAdamStep(parameter, ref firstMoment, ref secondMoment, 1, 0.1f);
        Check.Close([0.95f, -1.9f], parameter.Value);
    }

    /// <summary>Compression changes nothing when all values are equal.</summary>
    [Fact] public void EightBitAdamMatchesAdamOnUniformGradients() {
        Parameter parameter = Check.Param([1, 1], [1, 1], 2);
        QuantizedState? firstMoment = null, secondMoment = null;
        Optimizers.EightBitAdamStep(parameter, ref firstMoment, ref secondMoment, 1, 0.1f);
        Check.Close([0.9f, 0.9f], parameter.Value);
    }

    /// <summary>With no history the direction is the gradient.</summary>
    [Fact] public void LbfgsWithoutHistoryIsSteepestDescent()
        => Check.Close([1, -2], Optimizers.LbfgsDirection(Check.Of([1, -2], 2), [], []));

    /// <summary>History rescales the direction.</summary>
    [Fact] public void LbfgsUsesCurvature()
        => Check.Close([1, 2], Optimizers.LbfgsDirection(Check.Of([2, 4], 2), [Check.Of([1, 1], 2)], [Check.Of([2, 2], 2)]));
}

/// <summary>Tests for optimizer objects.</summary>
public class OptimizerObjectTests {
    /// <summary>Each weight has its own momentum.</summary>
    [Fact] public void KeepsStatePerParameter() {
        Parameter first = Check.Param([1], [1], 1), second = Check.Param([1], [2], 1);
        Optimizer optimizer = new Sgd(0.1f, momentum: 0.9f);
        optimizer.Step([first, second]);
        optimizer.Step([first, second]);
        Check.Close([0.71f], first.Value);
        Check.Close([0.42f], second.Value);
    }

    /// <summary>A weight without a gradient is not changed.</summary>
    [Fact] public void SkipsParametersWithoutGradient() {
        Parameter frozen = new() { Value = Check.Of([1], 1) };
        new AdamW(0.1f).Step([frozen]);
        Check.Close([1], frozen.Value);
    }

    /// <summary>One step of each optimizer goes downhill.</summary>
    [Fact] public void EveryOptimizerLowersAQuadratic() {
        Optimizer[] optimizers = [new Sgd(0.1f), new Adagrad(0.1f), new RmsProp(0.01f), new Adam(0.1f), new AdamW(0.1f),
                                  new Lion(0.01f), new Lamb(0.01f), new Adafactor(0.01f), new Muon(0.01f), new Adadelta(),
                                  new Adamax(0.1f), new NAdam(0.1f), new RAdam(0.1f), new EightBitAdam(0.1f), new Lbfgs(0.1f)];
        foreach (Optimizer optimizer in optimizers) {
            Parameter parameter = Check.Param([1, 1, 1, 1], [2, 2, 2, 2], 2, 2);
            optimizer.Step([parameter]);
            Assert.True(parameter.Value.ToArray().Sum() < 4, optimizer.GetType().Name);
        }
    }
}
