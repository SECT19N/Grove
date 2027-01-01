using Grove.Core;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Train;

/// <summary>Settings for <see cref="Agent.TrainDqn"/>.</summary>
public sealed record DqnOptions {
    /// <summary>Actions in the environment.</summary>
    public int Steps { get; init; } = 50_000;

    /// <summary>Actions at the start that only collect experience.</summary>
    public int WarmupSteps { get; init; } = 1000;

    /// <summary>Remembered steps. The oldest ones are forgotten.</summary>
    public int MemorySize { get; init; } = 50_000;

    /// <summary>Remembered steps per update.</summary>
    public int BatchSize { get; init; } = 64;

    /// <summary>Actions between two updates.</summary>
    public int StepsPerUpdate { get; init; } = 2;

    /// <summary>Actions until the slow copy of the network, which judges the future, is replaced by the current one.</summary>
    public int StepsPerCopy { get; init; } = 250;

    /// <summary>Step size of the optimizer at the start. It falls to 0, so late mistakes do not undo what was learned.</summary>
    public float LearningRate { get; init; } = 2.5e-3f;

    /// <summary>How much the next step counts compared to this one.</summary>
    public float Discount { get; init; } = 0.99f;

    /// <summary>Share of random actions at the end. It falls to this value during the first fifth of the training.</summary>
    public float RandomShare { get; init; } = 0.05f;

    /// <summary>Start value for all random numbers except those of the weights.</summary>
    public int Seed { get; init; }
}

/// <summary>Settings for <see cref="Agent.TrainPpo"/>.</summary>
public sealed record PpoOptions {
    /// <summary>Actions in all environments together.</summary>
    public int Steps { get; init; } = 100_000;

    /// <summary>Environments that run side by side.</summary>
    public int Environments { get; init; } = 8;

    /// <summary>Actions in each environment between two rounds of learning.</summary>
    public int StepsPerRound { get; init; } = 64;

    /// <summary>Passes over the collected steps in each round.</summary>
    public int Epochs { get; init; } = 10;

    /// <summary>Steps per update.</summary>
    public int BatchSize { get; init; } = 128;

    /// <summary>Step size of the optimizer at the start. It falls to 0.</summary>
    public float LearningRate { get; init; } = 1e-3f;

    /// <summary>How much the next step counts compared to this one.</summary>
    public float Discount { get; init; } = 0.99f;

    /// <summary>0 trusts the predicted values, 1 trusts the real rewards.</summary>
    public float Smoothing { get; init; } = 0.95f;

    /// <summary>How far the chances of an action may move in one round.</summary>
    public float ClipRange { get; init; } = 0.2f;

    /// <summary>Reward for staying undecided. Raise it if the agent settles too early.</summary>
    public float EntropyWeight { get; init; }

    /// <summary>Every reward is multiplied by this while learning. The network that judges the states learns badly if the sums are far from 1, so try 0.1 if an episode brings hundreds.</summary>
    public float RewardScale { get; init; } = 1;

    /// <summary>Start value for all random numbers except those of the weights.</summary>
    public int Seed { get; init; }
}

/// <summary>Remembers steps and hands out random ones. Neighboring steps are so similar that learning from them in order would not work.</summary>
public sealed class ReplayBuffer {
    private readonly List<(float[] State, float[] Action, float Reward, float[] Next, bool IsOver)> steps = [];
    private readonly int capacity;
    private int oldest;

    /// <summary>Creates an empty memory.</summary>
    /// <param name="capacity">Steps to keep. After that, each new one replaces the oldest.</param>
    public ReplayBuffer(int capacity) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        this.capacity = capacity;
    }

    /// <summary>Number of remembered steps.</summary>
    public int Count => steps.Count;

    /// <summary>Remembers a step with one of several actions.</summary>
    /// <param name="state">State before the action.</param>
    /// <param name="action">What was done.</param>
    /// <param name="reward">Reward for it.</param>
    /// <param name="next">State after the action.</param>
    /// <param name="isOver">The task ended with this step.</param>
    public void Add(float[] state, int action, float reward, float[] next, bool isOver) => Add(state, [action], reward, next, isOver);

    /// <summary>Remembers a step whose action is made of numbers.</summary>
    /// <param name="state">State before the action.</param>
    /// <param name="action">What was done. All actions in one memory have the same size.</param>
    /// <param name="reward">Reward for it.</param>
    /// <param name="next">State after the action.</param>
    /// <param name="isOver">The task ended with this step.</param>
    public void Add(float[] state, float[] action, float reward, float[] next, bool isOver) {
        if (steps.Count < capacity) {
            steps.Add((state, action, reward, next, isOver));
        } else {
            steps[oldest] = (state, action, reward, next, isOver);
            oldest = (oldest + 1) % capacity;
        }
    }

    /// <summary>Picks random steps. One can appear twice.</summary>
    /// <param name="count">Number of steps.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>States and next states [count, size], actions [count], or [count, size] if they have several numbers, and rewards and ends (1 or 0) [count].</returns>
    public (Tensor States, Tensor Actions, Tensor Rewards, Tensor Next, Tensor IsOver) Sample(int count, Random random) {
        if (steps.Count is 0) {
            throw new InvalidOperationException("Nothing is remembered yet.");
        }
        (float[] State, float[] Action, float Reward, float[] Next, bool IsOver)[] chosen = [.. Enumerable.Range(0, count).Select(_ => steps[random.Next(steps.Count)])];
        Tensor actions = Playing.Rows(chosen.Select(step => step.Action));
        return (Playing.Rows(chosen.Select(step => step.State)), actions.Size(1) is 1 ? actions.Squeeze(1) : actions, Tensor.FromArray(Array.ConvertAll(chosen, step => step.Reward), count),
                Playing.Rows(chosen.Select(step => step.Next)), Tensor.FromArray(Array.ConvertAll(chosen, step => step.IsOver ? 1f : 0), count));
    }
}

/// <summary>A network that has learned to act.</summary>
/// <remarks>Use it if there are no right answers to learn from, only a reward. Start with <c>TrainPpo</c>. If an action is an amount, such as how far to steer, use <see cref="ContinuousAgent"/>. If you have examples of right answers, normal training is far easier. More in the <see href="https://sect19n.github.io/Grove/guides/learning-by-trying.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Agent" /></example>
/// <param name="Network">Turns states [batch, size] into one score per action [batch, actions]. The action with the highest score is the best.</param>
/// <param name="EpisodeRewards">Sum of the rewards of each finished episode during the training, in order. With random actions in between, so <see cref="Evaluate"/> gives better values.</param>
public sealed record Agent(Module Network, IReadOnlyList<double> EpisodeRewards) {
    /// <summary>Picks the best action.</summary>
    /// <param name="state">Current state.</param>
    /// <returns>Number of the action.</returns>
    public int Act(float[] state) {
        using IDisposable pause = Autograd.NoGrad();
        return Best(Network.Forward(Playing.Rows([state])).ToArray());
    }

    /// <summary>Plays without learning.</summary>
    /// <param name="environment">The task.</param>
    /// <param name="episodes">Number of episodes.</param>
    /// <param name="random">Random number source for the starts.</param>
    /// <returns>Mean sum of the rewards per episode.</returns>
    public double Evaluate(IEnvironment environment, int episodes, Random random) => Playing.Evaluate(environment.Reset, state => environment.Step(Act(state)), episodes, random);

    /// <summary>Learns how much reward each action brings in the long run (deep Q-learning, with two networks against too high hopes). It needs few steps, but the results vary a lot between runs.</summary>
    /// <param name="environment">The task.</param>
    /// <param name="createNetwork">Makes a network that turns [batch, state size] into [batch, actions]. It is called twice and must not use dropout or batch norm.</param>
    /// <param name="options">Settings, or null for the usual ones.</param>
    /// <returns>The trained agent.</returns>
    public static Agent TrainDqn(IEnvironment environment, Func<Module> createNetwork, DqnOptions? options = null) {
        options ??= new DqnOptions();
        Random random = new(options.Seed);
        float[] state = environment.Reset(random);
        Module network = Playing.Build(createNetwork, environment.StateSize, environment.ActionCount), slow = Playing.Build(createNetwork, environment.StateSize, environment.ActionCount);
        Parameter[] weights = [.. network.Parameters()], slowWeights = [.. slow.Parameters()];
        if (weights.Intersect(slowWeights).Any()) {
            throw new ArgumentException("Each call must make a new network.", nameof(createNetwork));
        }
        ReplayBuffer memory = new(options.MemorySize);
        Adam optimizer = new(options.LearningRate);
        List<double> episodes = [];
        double reward = 0;
        Agent agent = new(network, episodes);
        for (int step = 0; step < options.Steps; step++) {
            if (step % options.StepsPerCopy is 0) {
                foreach ((Parameter from, Parameter to) in weights.Zip(slowWeights)) {
                    to.Value = from.Value.Detach();
                }
            }
            double randomShare = Math.Max(options.RandomShare, 1 - (1 - options.RandomShare) * step / (0.2 * options.Steps));
            int action = step < options.WarmupSteps || random.NextDouble() < randomShare ? random.Next(environment.ActionCount) : agent.Act(state);
            StepResult result = environment.Step(action);
            memory.Add(state, action, result.Reward, result.State, result.IsOver);           // an episode that was only cut off still has a future
            reward += result.Reward;
            state = result.State;
            if (result.IsOver || result.IsCut) {
                episodes.Add(reward);
                (reward, state) = (0, environment.Reset(random));
            }
            if (step >= options.WarmupSteps && step % options.StepsPerUpdate is 0) {
                optimizer.LearningRate = options.LearningRate * (1 - (float) step / options.Steps);
                Learn();
            }
        }
        return agent;

        void Learn() {
            (Tensor states, Tensor actions, Tensor rewards, Tensor next, Tensor isOver) = memory.Sample(options.BatchSize, random);
            Tensor targets;
            using (Autograd.NoGrad()) {
                // The current network picks the next action and the slow one judges it. A single network would believe its own mistakes.
                Tensor future = Pick(slow.Forward(next), network.Forward(next).Argmax(1));
                targets = rewards + options.Discount * (1f - isOver) * future;
            }
            network.ZeroGrad();
            Losses.Mse(Pick(network.Forward(states), actions), targets).Backward();             // a fall is rare, but the error is large and has to count
            Gradients.ClipGradNorm(weights, 10);
            optimizer.Step(weights);
        }
    }

    /// <summary>Makes good actions more likely in small steps, and learns with a second network how good each state is (PPO). It needs more steps than <see cref="TrainDqn"/> and is steadier.</summary>
    /// <param name="createEnvironment">Makes one of the environments that run side by side.</param>
    /// <param name="createNetwork">Gets the number of outputs, and makes a network for [batch, state size]. It is called once for the actions and once for the value of a state.</param>
    /// <param name="options">Settings, or null for the usual ones.</param>
    /// <returns>The trained agent.</returns>
    public static Agent TrainPpo(Func<IEnvironment> createEnvironment, Func<int, Module> createNetwork, PpoOptions? options = null) {
        IEnvironment first = createEnvironment();
        bool isFirst = true;
        (Module policy, List<double> episodes) = Ppo.Train(() => {
            IEnvironment environment = isFirst ? first : createEnvironment();
            isFirst = false;
            return new Playing(environment.Reset, action => environment.Step((int) action[0]));
        }, first.StateSize, new ChosenAction(first.ActionCount), createNetwork, options ?? new PpoOptions());
        return new Agent(policy, episodes);
    }

    /// <summary>One value per row, from the column that is named for it.</summary>
    internal static Tensor Pick(Tensor table, Tensor columns) => table.Gather(1, columns.Unsqueeze(1)).Squeeze(1);

    private static int Best(float[] scores) => Array.IndexOf(scores, scores.Max());
}
