# Learning by trying

An agent learns a game, a control or a simulation by trying. Describe the task as an `IEnvironment`: `Reset` starts an episode, and `Step(action)` gives the new state and a reward. `CartPole`, a pole that must be balanced, is built in.

```csharp
Module Network(int outputs) => new Sequential(new Dense(64, Activations.Tanh), new Dense(64, Activations.Tanh), new Dense(outputs));

Agent agent = Agent.TrainPpo(() => new CartPole(), Network, new PpoOptions { Steps = 100_000 });
Console.WriteLine(agent.Evaluate(new CartPole(), 50, new Random()));                               // 500 is the best possible
int action = agent.Act(state);
```

- `Agent.TrainPpo` is the first choice: steady, but it needs many steps. `Agent.TrainDqn` learns from fewer steps, because it remembers old ones, and varies more. Give it a network with ReLU.
- Always train with several seeds. With ten seeds on `CartPole`, PPO with 100,000 steps reached 500 every time. DQN with 50,000 steps reached 500 nine times and 144 once.
- The states are lists of numbers.

## Actions that are amounts

How far to steer, how much to heat, how strong to push: describe such a task as an `IContinuousEnvironment`. An action is then a `float[]` with numbers from -1 to 1. `Pendulum` is built in: a motor that is too weak to lift a pendulum has to swing it higher and higher, and then keep it upright.

```csharp
Module Network(int outputs) => new Sequential(new Dense(64, Activations.Relu), new Dense(64, Activations.Relu), new Dense(outputs));

ContinuousAgent agent = ContinuousAgent.TrainSac(new Pendulum(), Network, new SacOptions { Steps = 15_000 });
Console.WriteLine(agent.Evaluate(new Pendulum(), 50, new Random()));                               // about -150 is good, -1200 is doing nothing
float[] action = agent.Act(state);
```

There are two ways to learn. Ten seeds of each on `Pendulum`, on an i5-1135G7 with three trainings at a time:

| | Steps | Time | Mean reward | Worst seed |
|---|---|---|---|---|
| `TrainSac` | 15,000 | 27 s | -149 | -173 |
| `TrainPpo` | 300,000 | 24 s | -164 | -185 |

- **SAC needs far fewer steps**, because it remembers old ones. Use it if a step takes long, as in a large simulation or with a real machine.
- **PPO takes much less time per step**, and runs several environments side by side. Use it if steps cost nothing.
- **Give SAC a network with two layers and ReLU.** It also has to judge actions, and with a single small layer with tanh it did not learn even simple tasks well.
- **The size of the rewards matters, above all for PPO.** An episode of `Pendulum` brings down to -1600 points. With the usual settings, PPO only reached -600 to -1200 after 200,000 steps. The sample `pendulum` uses `RewardScale = 0.1f`, and `Discount = 0.95f`, because nothing that lies more than a few seconds ahead matters there.
- If the actions are a few fixed choices, use `Agent`. Mixing choices and amounts in one action is not possible yet.
- To keep an agent, save its `Network` with `ModelFile.Save`, and make the record again with the same `ActionSize` and `IsSquashed` after loading.
