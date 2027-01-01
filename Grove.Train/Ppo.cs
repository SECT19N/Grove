using Grove.Core;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train;

/// <summary>A task while it is played, whatever its actions are. Keeps the code for learning the same for all of them.</summary>
/// <param name="Reset">Starts a new episode.</param>
/// <param name="Step">Does something.</param>
readonly record struct Playing(Func<Random, float[]> Reset, Func<float[], StepResult> Step) {
    /// <summary>Plays without learning, and returns the mean sum of the rewards per episode.</summary>
    public static double Evaluate(Func<Random, float[]> reset, Func<float[], StepResult> act, int episodes, Random random) {
        double total = 0;
        for (int episode = 0; episode < episodes; episode++) {
            float[] state = reset(random);
            StepResult result;
            do {
                result = act(state);
                state = result.State;
                total += result.Reward;
            } while (!result.IsOver && !result.IsCut);
        }
        return total / episodes;
    }

    /// <summary>Puts states or actions below each other.</summary>
    public static Tensor Rows(IEnumerable<float[]> values) {
        float[][] rows = [.. values];
        return Tensor.FromArray([.. rows.SelectMany(row => row)], rows.Length, rows[0].Length);
    }

    /// <summary>Makes a network with its weights, and checks that it gives the right number of values.</summary>
    public static Module Build(Func<Module> create, int inputs, int outputs) {
        Module network = create();
        network.Build(Tensor.Zeros(1, inputs));
        using IDisposable pause = Autograd.NoGrad();
        int[] shape = network.Forward(Tensor.Zeros(1, inputs)).Shape;
        return shape is [1, int width] && width == outputs ? network : throw new ArgumentException($"The network must give [batch, {outputs}], but gives [{string.Join(", ", shape)}] for one state.", nameof(create));
    }
}

/// <summary>What an action is, and how its chances follow from the output of a network.</summary>
abstract class ActionKind {
    /// <summary>Numbers that the network gives for each state.</summary>
    public abstract int Outputs { get; }

    /// <summary>Numbers that make one action.</summary>
    public virtual int Size => 1;

    /// <summary>Weights besides those of the network.</summary>
    public virtual Parameter[] Weights => [];

    /// <summary>Turns the raw output into the form that the other methods take.</summary>
    public virtual Tensor Prepare(Tensor output) => output;

    /// <summary>Draws an action from one prepared row, and gives the logarithm of its chance.</summary>
    public abstract (float[] Action, float LogChance) Draw(ReadOnlySpan<float> row, Random random);

    /// <summary>Logarithm of the chance of each action, [batch].</summary>
    public abstract Tensor LogChances(Tensor prepared, Tensor actions);

    /// <summary>How decided the agent is on average: the entropy with a minus.</summary>
    public abstract Tensor Certainty(Tensor prepared);
}

/// <summary>One of a fixed number of actions.</summary>
sealed class ChosenAction(int count) : ActionKind {
    /// <inheritdoc/>
    public override int Outputs => count;

    /// <inheritdoc/>
    public override Tensor Prepare(Tensor output) => Activations.LogSoftmax(output);

    /// <inheritdoc/>
    public override (float[] Action, float LogChance) Draw(ReadOnlySpan<float> row, Random random) {
        int action = 0;
        double draw = random.NextDouble();
        while (action < count - 1 && (draw -= Math.Exp(row[action])) >= 0) {
            action++;
        }
        return ([action], row[action]);
    }

    /// <inheritdoc/>
    public override Tensor LogChances(Tensor prepared, Tensor actions) => Agent.Pick(prepared, actions.Squeeze(1));

    /// <inheritdoc/>
    public override Tensor Certainty(Tensor prepared) => (prepared.Exp() * prepared).Sum(1).Mean();
}

/// <summary>Numbers drawn from bell curves. The network gives their middles, and one learned width per number says how much is tried around them.</summary>
sealed class DrawnNumbers(int size) : ActionKind {
    const float StartLogWidth = -0.5f;

    private readonly Parameter logWidths = new() { Value = Tensor.Full(StartLogWidth, size) };

    /// <inheritdoc/>
    public override int Outputs => size;

    /// <inheritdoc/>
    public override int Size => size;

    /// <inheritdoc/>
    public override Parameter[] Weights => [logWidths];

    /// <inheritdoc/>
    public override (float[] Action, float LogChance) Draw(ReadOnlySpan<float> row, Random random) {
        float[] widths = logWidths.Value.ToArray(), action = new float[size];
        double chance = 0;
        for (int i = 0; i < size; i++) {
            double drawn = BellCurve.Draw(random);
            action[i] = (float) (row[i] + Math.Exp(widths[i]) * drawn);
            chance -= drawn * drawn / 2 + widths[i] + BellCurve.LogRoot;
        }
        return (action, (float) chance);
    }

    /// <inheritdoc/>
    public override Tensor LogChances(Tensor prepared, Tensor actions) => BellCurve.LogDensity(actions, prepared, logWidths.Value);

    /// <inheritdoc/>
    public override Tensor Certainty(Tensor prepared) => -(logWidths.Value + (BellCurve.LogRoot + 0.5f)).Sum();
}

/// <summary>Learning with PPO, for every kind of action.</summary>
static class Ppo {
    /// <summary>Trains a network that acts, with the help of a second one that judges states.</summary>
    public static (Module Policy, List<double> Episodes) Train(Func<Playing> createTask, int stateSize, ActionKind kind, Func<int, Module> createNetwork, PpoOptions options) {
        Random random = new(options.Seed);
        int count = options.Environments, length = options.StepsPerRound, total = count * length, rounds = Math.Max(1, options.Steps / total);
        Playing[] tasks = [.. Enumerable.Range(0, count).Select(_ => createTask())];
        float[][] states = Array.ConvertAll(tasks, task => task.Reset(random));
        Module policy = Playing.Build(() => createNetwork(kind.Outputs), stateSize, kind.Outputs), critic = Playing.Build(() => createNetwork(1), stateSize, 1);
        Parameter[] weights = [.. policy.Parameters(), .. critic.Parameters(), .. kind.Weights];
        Adam optimizer = new(options.LearningRate);
        List<double> episodes = [];
        double[] running = new double[count];
        for (int round = 0; round < rounds; round++) {
            optimizer.LearningRate = options.LearningRate * (1 - (float) round / rounds);
            // Everything is stored one environment after another, so each one has its steps in a row.
            float[][] seen = new float[total][], after = new float[total][], actions = new float[total][];
            float[] rewards = new float[total], logChances = new float[total];
            bool[] isOver = new bool[total], isLast = new bool[total];
            using (Autograd.NoGrad()) {
                for (int time = 0; time < length; time++) {
                    float[] outputs = kind.Prepare(policy.Forward(Playing.Rows(states))).ToArray();
                    for (int i = 0; i < count; i++) {
                        int place = i * length + time;
                        (float[] action, float logChance) = kind.Draw(outputs.AsSpan(i * kind.Outputs, kind.Outputs), random);
                        StepResult result = tasks[i].Step(action);
                        (seen[place], after[place], actions[place], rewards[place], logChances[place]) = (states[i], result.State, action, options.RewardScale * result.Reward, logChance);
                        (isOver[place], isLast[place]) = (result.IsOver, result.IsOver || result.IsCut || time == length - 1);
                        running[i] += result.Reward;
                        states[i] = result.State;
                        if (result.IsOver || result.IsCut) {
                            episodes.Add(running[i]);
                            (running[i], states[i]) = (0, tasks[i].Reset(random));
                        }
                    }
                }
            }
            Learn(Playing.Rows(seen), Playing.Rows(after), Playing.Rows(actions), rewards, logChances, isOver, isLast);
        }
        return (policy, episodes);

        void Learn(Tensor seen, Tensor after, Tensor actions, float[] rewards, float[] logChances, bool[] isOver, bool[] isLast) {
            float[] values, nextValues;
            using (Autograd.NoGrad()) {
                (values, nextValues) = (critic.Forward(seen).ToArray(), critic.Forward(after).ToArray());
            }
            float[] advantages = ReinforcementLearning.Gae(rewards, values, nextValues, isOver, isLast, options.Discount, options.Smoothing);
            Tensor gains = Tensor.FromArray(advantages, total), returns = gains + Tensor.FromArray(values, total), before = Tensor.FromArray(logChances, total);
            int[] order = [.. Enumerable.Range(0, total)];
            for (int epoch = 0; epoch < options.Epochs; epoch++) {
                random.Shuffle(order);
                foreach (int[] rows in order.Chunk(options.BatchSize)) {
                    Tensor batch = Tensor.FromArray(Array.ConvertAll(rows, row => (float) row), rows.Length), inputs = seen.IndexSelect(0, batch), gain = gains.IndexSelect(0, batch);
                    if (rows.Length > 1) {
                        gain = (gain - gain.Mean()) / (MathOps.Std(gain, 0, unbiased: false) + 1e-8f);
                    }
                    Tensor outputs = kind.Prepare(policy.Forward(inputs));
                    Tensor loss = ReinforcementLearning.PpoLoss(kind.LogChances(outputs, actions.IndexSelect(0, batch)), before.IndexSelect(0, batch), gain, options.ClipRange)
                                  + 0.5f * Losses.Mse(critic.Forward(inputs).Squeeze(1), returns.IndexSelect(0, batch)) + options.EntropyWeight * kind.Certainty(outputs);
                    foreach (Parameter weight in weights) {
                        weight.ZeroGrad();
                    }
                    loss.Backward();
                    Gradients.ClipGradNorm(weights, 0.5f);
                    optimizer.Step(weights);
                }
            }
        }
    }
}
