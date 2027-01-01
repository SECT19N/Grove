using Grove.Core;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train;

/// <summary>Settings for <see cref="ContinuousAgent.TrainSac"/>.</summary>
public sealed record SacOptions {
    /// <summary>Actions in the environment.</summary>
    public int Steps { get; init; } = 20_000;

    /// <summary>Actions at the start that are drawn at random and only collect experience.</summary>
    public int WarmupSteps { get; init; } = 1000;

    /// <summary>Remembered steps. The oldest ones are forgotten.</summary>
    public int MemorySize { get; init; } = 100_000;

    /// <summary>Remembered steps per update.</summary>
    public int BatchSize { get; init; } = 128;

    /// <summary>Actions between two updates.</summary>
    public int StepsPerUpdate { get; init; } = 1;

    /// <summary>Step size of the optimizers at the start. It falls to 0, so late mistakes do not undo what was learned.</summary>
    public float LearningRate { get; init; } = 1e-3f;

    /// <summary>How much the next step counts compared to this one.</summary>
    public float Discount { get; init; } = 0.99f;

    /// <summary>How far the slow copies of the judges move towards the current ones in each update.</summary>
    public float CopyShare { get; init; } = 0.005f;

    /// <summary>How undecided the agent should stay, per number of an action. Lower means more decided. The reward for trying things is adjusted until it fits.</summary>
    public float WantedEntropy { get; init; } = -1;

    /// <summary>Every reward is multiplied by this while learning.</summary>
    public float RewardScale { get; init; } = 1;

    /// <summary>Start value for all random numbers except those of the weights.</summary>
    public int Seed { get; init; }
}

/// <summary>A network that has learned to act with amounts, such as how far to steer, instead of choosing from a list.</summary>
/// <remarks>Describe the task as an <see cref="IContinuousEnvironment"/>. If there are only a few possible actions, use <see cref="Agent"/>. More in the <see href="https://sect19n.github.io/Grove/guides/learning-by-trying.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="ContinuousAgent" /></example>
/// <param name="Network">Turns states [batch, size] into actions. Its first numbers are the best action.</param>
/// <param name="ActionSize">How many numbers make one action.</param>
/// <param name="IsSquashed">The numbers still have to go through tanh, as <see cref="TrainSac"/> needs it. Otherwise they are cut off at -1 and 1.</param>
/// <param name="EpisodeRewards">Sum of the rewards of each finished episode during the training, in order. The agent tries things in between, so <see cref="Evaluate"/> gives better values.</param>
public sealed record ContinuousAgent(Module Network, int ActionSize, bool IsSquashed, IReadOnlyList<double> EpisodeRewards) {
    /// <summary>Picks the best action.</summary>
    /// <param name="state">Current state.</param>
    /// <returns>Numbers from -1 to 1.</returns>
    public float[] Act(float[] state) {
        using IDisposable pause = Autograd.NoGrad();
        float[] numbers = Network.Forward(Playing.Rows([state])).ToArray()[..ActionSize];
        return IsSquashed ? Array.ConvertAll(numbers, MathF.Tanh) : CutOff(numbers);
    }

    /// <summary>Plays without learning.</summary>
    /// <param name="environment">The task.</param>
    /// <param name="episodes">Number of episodes.</param>
    /// <param name="random">Random number source for the starts.</param>
    /// <returns>Mean sum of the rewards per episode.</returns>
    public double Evaluate(IContinuousEnvironment environment, int episodes, Random random) => Playing.Evaluate(environment.Reset, state => environment.Step(Act(state)), episodes, random);

    /// <summary>Learns with PPO, in the same way as <see cref="Agent.TrainPpo"/>. The actions are drawn from a bell curve around the output of the network, and its width is learned too.</summary>
    /// <param name="createEnvironment">Makes one of the environments that run side by side.</param>
    /// <param name="createNetwork">Gets the number of outputs, and makes a network for [batch, state size]. It is called once for the actions and once for the value of a state.</param>
    /// <param name="options">Settings, or null for the usual ones.</param>
    /// <returns>The trained agent.</returns>
    public static ContinuousAgent TrainPpo(Func<IContinuousEnvironment> createEnvironment, Func<int, Module> createNetwork, PpoOptions? options = null) {
        IContinuousEnvironment first = createEnvironment();
        bool isFirst = true;
        (Module policy, List<double> episodes) = Ppo.Train(() => {
            IContinuousEnvironment environment = isFirst ? first : createEnvironment();
            isFirst = false;
            // Only the environment gets the numbers that are cut off. The chance belongs to those that were drawn.
            return new Playing(environment.Reset, action => environment.Step(CutOff(action)));
        }, first.StateSize, new DrawnNumbers(first.ActionSize), createNetwork, options ?? new PpoOptions());
        return new ContinuousAgent(policy, first.ActionSize, IsSquashed: false, episodes);
    }

    /// <summary>Learns from remembered steps, and is rewarded for staying as undecided as the task allows (soft actor-critic). It needs far fewer steps than <see cref="TrainPpo"/>, but each step takes longer.</summary>
    /// <param name="environment">The task.</param>
    /// <param name="createNetwork">Gets the number of outputs, and makes a network for [batch, size]. It is called once for the actions, with a middle and a width for each number, and four times for judges that see a state and an action side by side. Each call must make a new network without dropout or batch norm. Two layers with ReLU are a good start: a judge that is too small gives wrong advice.</param>
    /// <param name="options">Settings, or null for the usual ones.</param>
    /// <returns>The trained agent.</returns>
    public static ContinuousAgent TrainSac(IContinuousEnvironment environment, Func<int, Module> createNetwork, SacOptions? options = null) {
        options ??= new SacOptions();
        Random random = new(options.Seed);
        int size = environment.ActionSize;
        float[] state = environment.Reset(random);
        Module policy = Playing.Build(() => createNetwork(2 * size), environment.StateSize, 2 * size);
        // Two judges, because the lower of two guesses is less often too hopeful.
        Module[] judges = [Judge(), Judge()], slow = [Judge(), Judge()];
        Parameter[] acting = [.. policy.Parameters()], judging = [.. judges.SelectMany(judge => judge.Parameters())], copied = [.. slow.SelectMany(judge => judge.Parameters())];
        if (acting.Concat(judging).Concat(copied).Distinct().Count() != acting.Length + judging.Length + copied.Length) {
            throw new ArgumentException("Each call must make a new network.", nameof(createNetwork));
        }
        MoveCopies(1);
        Parameter logWeight = new() { Value = Tensor.Zeros(1) };                                 // how much trying things counts
        Adam actingOptimizer = new(options.LearningRate), judgingOptimizer = new(options.LearningRate), weightOptimizer = new(options.LearningRate);
        ReplayBuffer memory = new(options.MemorySize);
        List<double> episodes = [];
        double reward = 0;
        for (int step = 0; step < options.Steps; step++) {
            float[] action;
            if (step < options.WarmupSteps) {
                action = [.. Enumerable.Range(0, size).Select(_ => 2 * random.NextSingle() - 1)];
            } else {
                using IDisposable pause = Autograd.NoGrad();
                action = Try(Playing.Rows([state])).Actions.ToArray();
            }
            StepResult result = environment.Step(action);
            memory.Add(state, action, options.RewardScale * result.Reward, result.State, result.IsOver);           // an episode that was only cut off still has a future
            reward += result.Reward;
            state = result.State;
            if (result.IsOver || result.IsCut) {
                episodes.Add(reward);
                (reward, state) = (0, environment.Reset(random));
            }
            if (step >= options.WarmupSteps && step % options.StepsPerUpdate is 0) {
                actingOptimizer.LearningRate = judgingOptimizer.LearningRate = weightOptimizer.LearningRate = options.LearningRate * (1 - (float) step / options.Steps);
                Learn();
            }
        }
        return new ContinuousAgent(policy, size, IsSquashed: true, episodes);

        Module Judge() => Playing.Build(() => createNetwork(1), environment.StateSize + size, 1);

        (Tensor Actions, Tensor LogChances) Try(Tensor states) {
            const float Narrowest = -5, Widest = 2;
            Tensor output = policy.Forward(states), middles = output.Slice(1, 0, size), logWidths = output.Slice(1, size, 2 * size).Clamp(Narrowest, Widest);
            Tensor drawn = middles + logWidths.Exp() * Tensor.FromArray([.. Enumerable.Range(0, states.Size(0) * size).Select(_ => (float) BellCurve.Draw(random))], states.Size(0), size);
            return (drawn.Tanh(), BellCurve.SquashedLogDensity(drawn, middles, logWidths));
        }

        static Tensor Lower(Module[] pair, Tensor states, Tensor actions) {
            Tensor both = Tensor.Cat(1, states, actions);
            return pair[0].Forward(both).Minimum(pair[1].Forward(both)).Squeeze(1);
        }

        void MoveCopies(float share) {
            foreach ((Parameter from, Parameter to) in judging.Zip(copied)) {
                to.Value = share is 1 ? from.Value.Detach() : to.Value.Detach() + share * (from.Value.Detach() - to.Value.Detach());
            }
        }

        void Learn() {
            (Tensor states, Tensor actions, Tensor rewards, Tensor next, Tensor isOver) = memory.Sample(options.BatchSize, random);
            actions = actions.Reshape(options.BatchSize, size);
            float weight = MathF.Exp(logWeight.Value.Item());
            Tensor targets;
            using (Autograd.NoGrad()) {
                (Tensor nextActions, Tensor nextChances) = Try(next);
                targets = rewards + options.Discount * (1f - isOver) * (Lower(slow, next, nextActions) - weight * nextChances);
            }
            Tensor both = Tensor.Cat(1, states, actions);
            Update(judging, judgingOptimizer, Losses.Mse(judges[0].Forward(both).Squeeze(1), targets) + Losses.Mse(judges[1].Forward(both).Squeeze(1), targets));
            (Tensor tried, Tensor logChances) = Try(states);
            Update(acting, actingOptimizer, (weight * logChances - Lower(judges, states, tried)).Mean());
            // More weight if the agent is more decided than wanted, and less if it is not.
            float surplus = logChances.Mean().Item() + options.WantedEntropy * size;
            Update([logWeight], weightOptimizer, -surplus * logWeight.Value.Sum());
            MoveCopies(options.CopyShare);
        }

        static void Update(Parameter[] weights, Adam optimizer, Tensor loss) {
            foreach (Parameter weight in weights) {
                weight.ZeroGrad();
            }
            loss.Backward();
            optimizer.Step(weights);
        }
    }

    private static float[] CutOff(float[] numbers) => Array.ConvertAll(numbers, number => Math.Clamp(number, -1, 1));
}
