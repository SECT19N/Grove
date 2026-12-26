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
}
