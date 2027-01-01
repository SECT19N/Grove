using Grove.Nn;

namespace Grove.Train.Tests;

/// <summary>Tests for learning by trying.</summary>
public class AgentTests {
    /// <summary>A corridor with six places. The way to the right costs a little and ends with a large reward, the way to the left ends at once with a small one.</summary>
    sealed class Corridor : IEnvironment {
        private int place, steps;

        public int StateSize => 6;

        public int ActionCount => 2;

        public float[] Reset(Random random) {
            (place, steps) = (1, 0);
            return State();
        }

        public StepResult Step(int action) {
            place += action is 1 ? 1 : -1;
            steps++;
            return new StepResult(State(), place switch { 0 => 0.2f, 5 => 1, _ => -0.02f }, place is 0 or 5, steps >= 30);
        }

        private float[] State() => [.. Enumerable.Range(0, 6).Select(i => i == place ? 1f : 0)];
    }

    static Module Network(int outputs) => new Sequential(new Dense(32, Activations.Tanh), new Dense(outputs));

    /// <summary>Both ways of learning find the larger reward that comes later.</summary>
    [Fact]
    public void AgentsFindTheFarReward() {
        Tensor.Seed(1);
        const double Best = 1 - 3 * 0.02;
        Agent dqn = Agent.TrainDqn(new Corridor(), () => Network(2), new DqnOptions { Steps = 4000, WarmupSteps = 200, StepsPerCopy = 100, LearningRate = 0.003f });
        Assert.Equal(Best, dqn.Evaluate(new Corridor(), 3, new Random(1)), 1e-5);
        Agent ppo = Agent.TrainPpo(() => new Corridor(), Network, new PpoOptions { Steps = 12_000, Environments = 4, StepsPerRound = 32, LearningRate = 0.003f, EntropyWeight = 0.01f });
        Assert.Equal(Best, ppo.Evaluate(new Corridor(), 3, new Random(1)), 1e-5);
        Assert.NotEmpty(ppo.EpisodeRewards);
        Assert.Throws<ArgumentException>(() => Agent.TrainDqn(new Corridor(), () => Network(3)));
    }

    /// <summary>One episode gives the same as the simple version. A task that is over has no future, and one that was cut off has. Nothing flows from one episode into the one before.</summary>
    [Fact]
    public void GaeRespectsTheEnds() {
        Check.Close(ReinforcementLearning.Gae([1, 2, 3], [0.5f, 1, 1.5f], 2, 0.9f, 0.8f), ReinforcementLearning.Gae([1, 2, 3], [0.5f, 1, 1.5f], [1, 1.5f, 2], new bool[3], new bool[3], 0.9f, 0.8f));
        Check.Close([1 - 0.5f, 2 + 0.9f * 4 - 1, 3 + 0.9f * 2 - 1.5f], ReinforcementLearning.Gae([1, 2, 3], [0.5f, 1, 1.5f], [7, 4, 2], [true, false, false], [true, true, true], 0.9f, 0.8f));
    }

    /// <summary>One push from rest, calculated by hand, and the two ways in which an episode ends.</summary>
    [Fact]
    public void CartPoleFollowsPhysics() {
        CartPole task = new(longest: 5);
        float[] start = task.Reset(new Random(1)), state = task.Step(1).State;
        Assert.Equal(start[0] + 0.02 * start[1], state[0], 1e-6);
        Assert.Equal(start[2] + 0.02 * start[3], state[2], 1e-6);
        Assert.Equal(0.195, state[1] - start[1], 0.002);                                // 10 N on 1.1 kg for 0.02 s, a little more because the pole stays behind
        Assert.Equal(-0.29, state[3] - start[3], 0.03);
        StepResult last = default;
        for (int step = 0; step < 4; step++) {
            last = task.Step(step % 2);
        }
        Assert.True(last is { IsCut: true, IsOver: false });
        task = new CartPole();
        task.Reset(new Random(1));
        int steps = 1;
        while (!task.Step(1).IsOver) {
            steps++;
        }
        Assert.InRange(steps, 7, 12);                                                 // the known length when the cart is always pushed the same way
    }

    /// <summary>The oldest step is forgotten first.</summary>
    [Fact]
    public void ReplayBufferForgets() {
        ReplayBuffer memory = new(3);
        for (int i = 0; i < 5; i++) {
            memory.Add([i, i], i, i, [i + 1, i + 1], i is 4);
        }
        (Tensor states, Tensor actions, Tensor rewards, Tensor next, Tensor isOver) = memory.Sample(200, new Random(1));
        Assert.Equal(3, memory.Count);
        Assert.Equal([2, 3, 4], actions.ToArray().Distinct().Order());
        Assert.Equal([200, 2], states.Shape);
        Check.Close((states + 1f).ToArray(), next);
        Check.Close(rewards.Eq(4).ToArray(), isOver);
    }

    /// <summary>Two numbers are shown, and the action has to repeat them. One step per episode.</summary>
    sealed class Repeat : IContinuousEnvironment {
        private float[] shown = [];

        public int StateSize => 2;

        public int ActionSize => 2;

        public float[] Reset(Random random) => shown = [1.6f * random.NextSingle() - 0.8f, 1.6f * random.NextSingle() - 0.8f];

        public StepResult Step(float[] action) {
            Assert.Equal(2, action.Length);
            Assert.All(action, number => Assert.InRange(number, -1, 1));
            return new StepResult(shown, -action.Zip(shown, (own, wanted) => (own - wanted) * (own - wanted)).Sum(), IsOver: true);
        }
    }

    /// <summary>Both ways of learning with numbers work with several numbers per action. Doing nothing would give -0.43.</summary>
    [Fact]
    public void AgentsLearnAmounts() {
        Tensor.Seed(1);
        ContinuousAgent ppo = ContinuousAgent.TrainPpo(() => new Repeat(), Network, new PpoOptions { Steps = 15_000, StepsPerRound = 32, LearningRate = 0.003f });
        Assert.InRange(ppo.Evaluate(new Repeat(), 200, new Random(1)), -0.02, 0);
        ContinuousAgent sac = ContinuousAgent.TrainSac(new Repeat(), outputs => new Sequential(new Dense(32, Activations.Relu), new Dense(32, Activations.Relu), new Dense(outputs)),
            new SacOptions { Steps = 2500, WarmupSteps = 300, BatchSize = 64, LearningRate = 0.005f });
        Assert.InRange(sac.Evaluate(new Repeat(), 200, new Random(1)), -0.02, 0);
        Assert.Equal(2500, sac.EpisodeRewards.Count);
        Assert.Equal(2, sac.Act([0.5f, -0.5f]).Length);
    }

    /// <summary>A wrong number of outputs and a network that is used twice are refused.</summary>
    [Fact]
    public void WrongNetworksAreRefused() {
        Assert.Throws<ArgumentException>(() => ContinuousAgent.TrainPpo(() => new Repeat(), _ => Network(3)));
        Assert.Throws<ArgumentException>(() => ContinuousAgent.TrainSac(new Repeat(), _ => Network(1)));
        Module judge = Network(1);
        Assert.Throws<ArgumentException>(() => ContinuousAgent.TrainSac(new Repeat(), outputs => outputs is 1 ? judge : Network(outputs)));
    }

    /// <summary>The density of a bell curve, with the published formula in plain loops.</summary>
    [Fact]
    public void BellCurvesFollowTheFormula() {
        float[] values = [0.3f, -1.2f, 2, 0.1f], middles = [0, -1, 0.5f, 0.4f], widths = [0.5f, 2, 1, 0.1f];
        double[] expected = new double[2], squashed = new double[2];
        for (int i = 0; i < 4; i++) {
            double distance = (values[i] - middles[i]) / widths[i], density = Math.Exp(-distance * distance / 2) / (widths[i] * Math.Sqrt(2 * Math.PI));
            expected[i / 2] += Math.Log(density);
            squashed[i / 2] += Math.Log(density / (1 - Math.Pow(Math.Tanh(values[i]), 2)));
        }
        Tensor drawn = Tensor.FromArray(values, 2, 2), centers = Tensor.FromArray(middles, 2, 2), logWidths = Tensor.FromArray(Array.ConvertAll(widths, MathF.Log), 2, 2);
        Check.Close([.. expected.Select(value => (float) value)], BellCurve.LogDensity(drawn, centers, logWidths), 1e-4);
        Check.Close([.. squashed.Select(value => (float) value)], BellCurve.SquashedLogDensity(drawn, centers, logWidths), 1e-4);
        Assert.True(float.IsFinite(BellCurve.SquashedLogDensity(Tensor.Full(40, 1, 1), Tensor.Zeros(1, 1), Tensor.Zeros(1)).Item()));
    }

    /// <summary>The squashed density adds up to 1 over the whole range, and drawn numbers have the right middle and width.</summary>
    [Fact]
    public void SquashedDensityAddsUpToOne() {
        const int Points = 2000;
        // The area below the density over -1 to 1, in narrow stripes.
        float[] places = [.. Enumerable.Range(0, Points).Select(i => -1 + 2 * (i + 0.5f) / Points)];
        Tensor density = BellCurve.SquashedLogDensity(Tensor.FromArray(Array.ConvertAll(places, MathF.Atanh), Points, 1), Tensor.Full(0.4f, Points, 1), Tensor.Full(-0.5f, Points, 1)).Exp();
        Assert.Equal(1, density.Mean().Item() * 2, 0.002);
        Random random = new(1);
        double[] drawn = [.. Enumerable.Range(0, 20_000).Select(_ => BellCurve.Draw(random))];
        Assert.Equal(0, drawn.Average(), 0.03);
        Assert.Equal(1, drawn.Average(value => value * value), 0.04);
    }

    /// <summary>One step of the pendulum by hand, and the cost of standing and hanging still.</summary>
    [Fact]
    public void PendulumFollowsPhysics() {
        Pendulum task = new(longest: 3);
        float[] start = task.Reset(new Random(1));
        double angle = Math.Atan2(start[1], start[0]), speed = start[2];
        StepResult first = task.Step([0.5f]);
        Assert.Equal(-(angle * angle + 0.1 * speed * speed + 0.001), first.Reward, 1e-4);                     // half of the largest force of 2 is 1
        double faster = speed + 0.05 * (15 * Math.Sin(angle) + 3);
        Check.Close([(float) Math.Cos(angle + 0.05 * faster), (float) Math.Sin(angle + 0.05 * faster), (float) faster], first.State, 1e-4);
        Assert.False(task.Step([0]).IsCut);
        Assert.True(task.Step([-1]) is { IsCut: true, IsOver: false });
        Assert.Throws<ArgumentException>(() => task.Step([1.5f]));
        Assert.Throws<ArgumentException>(() => task.Step([float.NaN]));
        Assert.Throws<ArgumentException>(() => task.Step([0, 0]));
    }

    /// <summary>Actions with several numbers stay together.</summary>
    [Fact]
    public void ReplayBufferKeepsAmounts() {
        ReplayBuffer memory = new(10);
        for (int i = 0; i < 4; i++) {
            memory.Add([i], [i, 2 * i], i, [i + 1], false);
        }
        (Tensor states, Tensor actions, _, _, _) = memory.Sample(50, new Random(1));
        Assert.Equal([50, 2], actions.Shape);
        Check.Close((states * Tensor.FromArray([1, 2], 1, 2)).ToArray(), actions);
    }
}
