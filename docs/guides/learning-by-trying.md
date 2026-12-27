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
- Only tasks with a fixed number of actions work. The states are lists of numbers.
