using Grove.Core;

namespace Grove.Optim;

/// <summary>Updates weights from their gradients and keeps its own state for each weight.</summary>
/// <remarks><c>Trainer</c> calls it for you. Write the loop yourself only for unusual training, such as two networks that compete. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Optimizer" /></example>
public abstract class Optimizer {
    private readonly Dictionary<Parameter, Slot> slots = [];
    private readonly Dictionary<Parameter, (float RateScale, float? WeightDecay)> groups = [];
    private float? groupDecay;

    /// <summary>Sets the starting step size.</summary>
    /// <param name="learningRate">Step size.</param>
    private protected Optimizer(float learningRate) => LearningRate = learningRate;

    /// <summary>Step size. A scheduler can change it between steps.</summary>
    public float LearningRate { get; set; }

    /// <summary>Updates every weight that has a gradient. Weights without one are left alone.</summary>
    /// <param name="parameters">Weights to update.</param>
    public void Step(IEnumerable<Parameter> parameters) {
        using IDisposable pause = Autograd.NoGrad();     // otherwise the state would keep every old step in memory
        foreach (Parameter parameter in parameters) {
            if (parameter.Grad is null) {
                continue;
            }
            if (!slots.TryGetValue(parameter, out Slot? slot)) {
                slots[parameter] = slot = new Slot();
            }
            slot.Step++;
            (float rateScale, groupDecay) = groups.GetValueOrDefault(parameter, (1, null));
            float baseRate = LearningRate;
            LearningRate = baseRate * rateScale;
            try {
                Update(parameter, slot);
            } finally {
                LearningRate = baseRate;
            }
        }
    }

    /// <summary>Gives some weights their own settings, for example no weight decay for biases or a small step for pretrained layers.</summary>
    /// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Optimizer.SetGroup" /></example>
    /// <param name="parameters">Weights to treat differently.</param>
    /// <param name="rateScale">Multiplier on the learning rate, so schedules still work.</param>
    /// <param name="weightDecay">Own weight decay, or null for the usual one.</param>
    public void SetGroup(IEnumerable<Parameter> parameters, float rateScale = 1, float? weightDecay = null) {
        if (weightDecay is not null && !UsesWeightDecay) {
            throw new NotSupportedException($"{GetType().Name} has no weight decay.");
        }
        foreach (Parameter parameter in parameters) {
            groups[parameter] = (rateScale, weightDecay);
        }
    }

    /// <summary>Everything the optimizer remembers, for saving. Settings are not included.</summary>
    /// <param name="parameters">Weights with their names.</param>
    /// <returns>State tensors by name.</returns>
    public Dictionary<string, Tensor> StateDict(IEnumerable<(string Name, Parameter Value)> parameters) {
        Dictionary<string, Tensor> state = [];
        foreach ((string name, Parameter parameter) in parameters) {
            if (slots.TryGetValue(parameter, out Slot? slot)) {
                foreach ((string field, Tensor value) in slot.Save()) {
                    state[$"{name}.{field}"] = value;
                }
            }
        }
        return state;
    }

    /// <summary>Restores what <see cref="StateDict"/> returned.</summary>
    /// <param name="parameters">Weights with the same names as before.</param>
    /// <param name="state">Saved state.</param>
    public void LoadStateDict(IEnumerable<(string Name, Parameter Value)> parameters, IReadOnlyDictionary<string, Tensor> state) {
        Dictionary<string, Parameter> byName = parameters.ToDictionary(entry => entry.Name, entry => entry.Value);
        Dictionary<Parameter, Slot> loaded = [];
        foreach (IGrouping<string, KeyValuePair<string, Tensor>> group in state.GroupBy(entry => entry.Key[..Math.Max(0, entry.Key.LastIndexOf('.'))])) {
            if (!byName.TryGetValue(group.Key, out Parameter? parameter)) {
                throw new ArgumentException($"The optimizer state belongs to an unknown weight '{group.Key}'.", nameof(state));
            }
            loaded[parameter] = Slot.Load(group.ToDictionary(entry => entry.Key[(group.Key.Length + 1)..], entry => entry.Value));
        }
        slots.Clear();
        foreach ((Parameter parameter, Slot slot) in loaded) {
            slots[parameter] = slot;
        }
    }

    /// <summary>True if this optimizer can pull weights toward zero.</summary>
    private protected virtual bool UsesWeightDecay => false;

    /// <summary>Weight decay of the current weight.</summary>
    /// <param name="usual">Setting for weights without their own.</param>
    /// <returns>The value to use.</returns>
    private protected float WeightDecay(float usual) => groupDecay ?? usual;

    /// <summary>Applies one update to a weight.</summary>
    /// <param name="parameter">Weights and their gradient.</param>
    /// <param name="slot">State kept for this weight.</param>
    private protected abstract void Update(Parameter parameter, Slot slot);

    /// <summary>State kept for one weight. Each optimizer uses the fields it needs.</summary>
    private protected sealed class Slot {
        /// <summary>Number of updates so far.</summary>
        public int Step;

        /// <summary>First running statistic.</summary>
        public Tensor? First;

        /// <summary>Second running statistic.</summary>
        public Tensor? Second;

        /// <summary>First statistic in 8 bits.</summary>
        public QuantizedState? CompressedFirst;

        /// <summary>Second statistic in 8 bits.</summary>
        public QuantizedState? CompressedSecond;

        /// <summary>Weights before the last update.</summary>
        public Tensor? PreviousValue;

        /// <summary>Gradient before the last update.</summary>
        public Tensor? PreviousGradient;

        /// <summary>Recent weight changes.</summary>
        public readonly List<Tensor> Steps = [];

        /// <summary>Recent gradient changes.</summary>
        public readonly List<Tensor> GradientChanges = [];

        /// <summary>Lists all fields that are in use.</summary>
        /// <returns>Field names without dots, and their values.</returns>
        public IEnumerable<(string Field, Tensor Value)> Save() {
            yield return ("step", Tensor.Full(Step));
            foreach ((string field, Tensor? value) in ((string, Tensor?)[]) [
                ("first", First), ("second", Second), ("previousValue", PreviousValue), ("previousGradient", PreviousGradient),
                ("firstCodes", CompressedFirst?.Stored.Codes), ("firstScales", CompressedFirst?.Stored.Scales),
                ("secondCodes", CompressedSecond?.Stored.Codes), ("secondScales", CompressedSecond?.Stored.Scales)]) {
                if (value is not null) {
                    yield return (field, value);
                }
            }
            for (int i = 0; i < Steps.Count; i++) {
                yield return ($"steps{i}", Steps[i]);
                yield return ($"changes{i}", GradientChanges[i]);
            }
        }

        /// <summary>Rebuilds a slot.</summary>
        /// <param name="fields">What <see cref="Save"/> returned.</param>
        /// <returns>The slot.</returns>
        public static Slot Load(IReadOnlyDictionary<string, Tensor> fields) {
            Slot slot = new() {
                Step = (int) fields["step"].Item(),
                First = fields.GetValueOrDefault("first"),
                Second = fields.GetValueOrDefault("second"),
                PreviousValue = fields.GetValueOrDefault("previousValue"),
                PreviousGradient = fields.GetValueOrDefault("previousGradient"),
                CompressedFirst = fields.TryGetValue("firstCodes", out Tensor? first) ? QuantizedState.Restore(first, fields["firstScales"]) : null,
                CompressedSecond = fields.TryGetValue("secondCodes", out Tensor? second) ? QuantizedState.Restore(second, fields["secondScales"]) : null
            };
            for (int i = 0; fields.TryGetValue($"steps{i}", out Tensor? step); i++) {
                slot.Steps.Add(step);
                slot.GradientChanges.Add(fields[$"changes{i}"]);
            }
            return slot;
        }
    }
}

/// <summary>Gradient descent, with optional momentum.</summary>
/// <remarks>Use it with momentum 0.9 for CNNs if there is time to tune the rate. It can beat <see cref="AdamW"/>, but forgives less. Rates around 0.1 are usual. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class Sgd : Optimizer {
    private readonly float momentum;
    private readonly bool nesterov;
    private readonly float weightDecay;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="momentum">Share of the previous velocity that is kept.</param>
    /// <param name="nesterov">Look one step ahead.</param>
    /// <param name="weightDecay">Pull of the weights toward zero.</param>
    public Sgd(float learningRate, float momentum = 0, bool nesterov = false, float weightDecay = 0) : base(learningRate) {
        this.momentum = momentum;
        this.nesterov = nesterov;
        this.weightDecay = weightDecay;
    }

    /// <inheritdoc/>
    private protected override bool UsesWeightDecay => true;

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot) {
        Tensor gradient = parameter.Grad;
        float decay = WeightDecay(weightDecay);
        if (decay is not 0) {
            parameter.Grad = gradient + decay * parameter.Value;
        }
        Optimizers.SgdStep(parameter, ref slot.First, LearningRate, momentum, nesterov);
        parameter.Grad = gradient;
    }
}

/// <summary>Shrinks the step for weights that have had large gradients.</summary>
public sealed class Adagrad : Optimizer {
    private readonly float epsilon;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public Adagrad(float learningRate, float epsilon = 1e-10f) : base(learningRate) {
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.AdagradStep(parameter, ref slot.First, LearningRate, epsilon);
}

/// <summary>Scales each step by a running average of squared gradients.</summary>
/// <remarks>Use it to repeat older results, often for recurrent networks and reinforcement learning. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class RmsProp : Optimizer {
    private readonly float decay;
    private readonly float epsilon;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="decay">Decay of the running average.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public RmsProp(float learningRate, float decay = 0.99f, float epsilon = 1e-8f) : base(learningRate) {
        this.decay = decay;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.RmspropStep(parameter, ref slot.First, LearningRate, decay, epsilon);
}

/// <summary>Adam. Weight decay is added to the gradient.</summary>
/// <remarks>Use <see cref="AdamW"/> instead, unless you want to repeat an older result. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class Adam : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float epsilon;
    private readonly float weightDecay;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="weightDecay">Pull of the weights toward zero.</param>
    public Adam(float learningRate = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f, float weightDecay = 0) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
        this.weightDecay = weightDecay;
    }

    /// <inheritdoc/>
    private protected override bool UsesWeightDecay => true;

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.AdamStep(parameter, ref slot.First, ref slot.Second, slot.Step, LearningRate, beta1, beta2, epsilon,
                               WeightDecay(weightDecay), decoupled: false);
}

/// <summary>Adam with weight decay applied apart from the gradient.</summary>
/// <remarks>The first choice for almost everything. Try rates from 0.0001 to 0.01, and much smaller ones for pretrained models. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Optimizer" /></example>
public sealed class AdamW : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float epsilon;
    private readonly float weightDecay;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="weightDecay">Pull of the weights toward zero.</param>
    public AdamW(float learningRate = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f, float weightDecay = 0.01f) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
        this.weightDecay = weightDecay;
    }

    /// <inheritdoc/>
    private protected override bool UsesWeightDecay => true;

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.AdamStep(parameter, ref slot.First, ref slot.Second, slot.Step, LearningRate, beta1, beta2, epsilon,
                               WeightDecay(weightDecay), decoupled: true);
}

/// <summary>Steps by the sign of a momentum.</summary>
/// <remarks>Use it to save memory, because it keeps one value per weight instead of two. It needs a rate 3 to 10 times smaller than <see cref="AdamW"/>. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class Lion : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float weightDecay;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the stored momentum.</param>
    /// <param name="weightDecay">Pull of the weights toward zero.</param>
    public Lion(float learningRate, float beta1 = 0.9f, float beta2 = 0.99f, float weightDecay = 0) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.weightDecay = weightDecay;
    }

    /// <inheritdoc/>
    private protected override bool UsesWeightDecay => true;

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.LionStep(parameter, ref slot.First, LearningRate, beta1, beta2, WeightDecay(weightDecay));
}

/// <summary>Adam with a trust ratio for each weight tensor, for large batches.</summary>
/// <remarks>Use it for very large batches of thousands of samples. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class Lamb : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float epsilon;
    private readonly float weightDecay;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="weightDecay">Pull of the weights toward zero.</param>
    public Lamb(float learningRate, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-6f, float weightDecay = 0.01f) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
        this.weightDecay = weightDecay;
    }

    /// <inheritdoc/>
    private protected override bool UsesWeightDecay => true;

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.LambStep(parameter, ref slot.First, ref slot.Second, slot.Step, LearningRate, beta1, beta2, epsilon, WeightDecay(weightDecay));
}

/// <summary>Keeps one statistic per row and column, which saves memory.</summary>
/// <remarks>Use it if the memory is too small for <see cref="AdamW"/>. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class Adafactor : Optimizer {
    private readonly float clipThreshold;
    private readonly bool automaticRate;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size, or null to choose it automatically.</param>
    /// <param name="clipThreshold">Largest allowed size of an update.</param>
    public Adafactor(float? learningRate = null, float clipThreshold = 1f) : base(learningRate ?? 0) {
        automaticRate = learningRate is null;
        this.clipThreshold = clipThreshold;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot) {
        int[] shape = parameter.Value.Shape;
        Parameter matrix = Matrix.From(parameter);
        float? rate = automaticRate ? null : LearningRate;
        Optimizers.AdafactorStep(matrix, ref slot.First, ref slot.Second, slot.Step, rate, clipThreshold);
        parameter.Value = matrix.Value.Reshape(shape);
    }
}

/// <summary>Makes matrix updates orthogonal. Vectors use Adam.</summary>
/// <remarks>Use it for the large matrices of transformers. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class Muon : Optimizer {
    private readonly float momentum;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="momentum">Share of the previous momentum that is kept.</param>
    public Muon(float learningRate, float momentum = 0.95f) : base(learningRate) {
        this.momentum = momentum;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot) {
        int[] shape = parameter.Value.Shape;
        if (shape.Length < 2) {
            Optimizers.AdamStep(parameter, ref slot.First, ref slot.Second, slot.Step, LearningRate);
            return;
        }
        Parameter matrix = Matrix.From(parameter);
        Optimizers.MuonStep(matrix, ref slot.First, LearningRate, momentum);
        parameter.Value = matrix.Value.Reshape(shape);
    }
}

/// <summary>Takes its step size from earlier updates.</summary>
public sealed class Adadelta : Optimizer {
    private readonly float rho;
    private readonly float epsilon;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Multiplier on the update.</param>
    /// <param name="rho">Decay of the running averages.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public Adadelta(float learningRate = 1f, float rho = 0.9f, float epsilon = 1e-6f) : base(learningRate) {
        this.rho = rho;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.AdadeltaStep(parameter, ref slot.First, ref slot.Second, LearningRate, rho, epsilon);
}

/// <summary>Adam based on the largest recent gradient.</summary>
public sealed class Adamax : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float epsilon;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public Adamax(float learningRate = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.AdamaxStep(parameter, ref slot.First, ref slot.Second, slot.Step, LearningRate, beta1, beta2, epsilon);
}

/// <summary>Adam with Nesterov momentum.</summary>
public sealed class NAdam : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float epsilon;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public NAdam(float learningRate = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.NAdamStep(parameter, ref slot.First, ref slot.Second, slot.Step, LearningRate, beta1, beta2, epsilon);
}

/// <summary>Adam with a gentle start.</summary>
public sealed class RAdam : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float epsilon;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public RAdam(float learningRate = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.RAdamStep(parameter, ref slot.First, ref slot.Second, slot.Step, LearningRate, beta1, beta2, epsilon);
}

/// <summary>Adam that stores its moments in 8 bits.</summary>
/// <remarks>Use it if the memory is too small for <see cref="AdamW"/> and you want nearly the same results. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class EightBitAdam : Optimizer {
    private readonly float beta1;
    private readonly float beta2;
    private readonly float epsilon;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public EightBitAdam(float learningRate = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) : base(learningRate) {
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot)
        => Optimizers.EightBitAdamStep(parameter, ref slot.CompressedFirst, ref slot.CompressedSecond, slot.Step, LearningRate,
                                       beta1, beta2, epsilon);
}

/// <summary>Limited-memory quasi-Newton steps, kept separately for each weight tensor, without a line search.</summary>
/// <remarks>Use it for small problems where all data is one batch. It does not suit noisy small batches. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class Lbfgs : Optimizer {
    private readonly int historySize;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="learningRate">Multiplier on the direction.</param>
    /// <param name="historySize">Number of past steps to remember.</param>
    public Lbfgs(float learningRate = 1f, int historySize = 10) : base(learningRate) {
        this.historySize = historySize;
    }

    /// <inheritdoc/>
    private protected override void Update(Parameter parameter, Slot slot) {
        Tensor value = parameter.Value, gradient = parameter.Grad;
        if (slot.PreviousValue is not null) {
            Tensor step = value - slot.PreviousValue, change = gradient - slot.PreviousGradient!;
            if ((step * change).Sum().Item() > 1e-10f) {
                slot.Steps.Add(step);
                slot.GradientChanges.Add(change);
                if (slot.Steps.Count > historySize) {
                    slot.Steps.RemoveAt(0);
                    slot.GradientChanges.RemoveAt(0);
                }
            }
        }
        slot.PreviousValue = value;
        slot.PreviousGradient = gradient;
        parameter.Value = value - LearningRate * Optimizers.LbfgsDirection(gradient, slot.Steps, slot.GradientChanges);
    }
}

/// <summary>Views a weight of any rank as a matrix, for optimizers that need rows and columns.</summary>
static class Matrix {
    /// <summary>Makes a matrix view of a weight and its gradient.</summary>
    /// <param name="parameter">Weight of any rank.</param>
    /// <returns>A new parameter with two dimensions.</returns>
    public static Parameter From(Parameter parameter) {
        int rows = parameter.Value.Rank < 2 ? 1 : parameter.Value.Size(0);
        return new Parameter() { Value = parameter.Value.Reshape(rows, -1), Grad = parameter.Grad.Reshape(rows, -1) };
    }
}
