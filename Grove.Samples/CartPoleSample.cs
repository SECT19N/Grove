using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Nn;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Learns to balance a pole by trying. Such results depend on luck, so each way of learning runs several times.</summary>
static class CartPoleSample {
    /// <summary>Compares DQN and PPO. 500 is the best possible result.</summary>
    /// <param name="arguments">Number of runs, optional.</param>
    public static void Run(string[] arguments) {
        int runs = arguments.Length > 0 ? int.Parse(arguments[0], CultureInfo.InvariantCulture) : 5;
        Report("DQN", seed => Agent.TrainDqn(new CartPole(), () => Network(2, Activations.Relu), new DqnOptions { Seed = seed }));
        Report("PPO", seed => Agent.TrainPpo(() => new CartPole(), outputs => Network(outputs, Activations.Tanh), new PpoOptions { Seed = seed }));

        void Report(string name, Func<int, Agent> train) {
            Stopwatch watch = Stopwatch.StartNew();
            double[] scores = new double[runs];
            for (int seed = 0; seed < runs; seed++) {
                Tensor.Seed(seed);
                scores[seed] = train(seed).Evaluate(new CartPole(), 50, new Random(1000 + seed));
            }
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name}: mean {scores.Average():F0} of 500 steps, single runs {string.Join(", ", scores.Select(score => score.ToString("F0", CultureInfo.InvariantCulture)))}, {watch.Elapsed.TotalSeconds / runs:F0} s per run"));
        }
    }

    static Module Network(int outputs, Func<Tensor, Tensor> activation) => new Sequential(new Dense(64, activation), new Dense(64, activation), new Dense(outputs));
}
