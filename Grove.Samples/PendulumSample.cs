using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Nn;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Learns to swing up a pendulum with a weak motor. The action is how strongly the motor pushes.</summary>
static class PendulumSample {
    /// <summary>Compares PPO and SAC. An agent that does nothing gets about -1200, and a good one about -150.</summary>
    /// <param name="arguments">Number of runs, optional.</param>
    public static void Run(string[] arguments) {
        int runs = arguments.Length > 0 ? int.Parse(arguments[0], CultureInfo.InvariantCulture) : 5;
        // An episode brings down to -1600 points, so the rewards are made smaller. The swinging takes about 2 seconds or 40 steps, so PPO does not have to look far ahead.
        Report("PPO, 300,000 steps", seed => ContinuousAgent.TrainPpo(() => new Pendulum(), outputs => Network(outputs, Activations.Tanh),
            new PpoOptions { Seed = seed, Steps = 300_000, StepsPerRound = 128, Discount = 0.95f, RewardScale = 0.1f }));
        Report("SAC, 15,000 steps", seed => ContinuousAgent.TrainSac(new Pendulum(), outputs => Network(outputs, Activations.Relu), new SacOptions { Seed = seed, Steps = 15_000 }));

        void Report(string name, Func<int, ContinuousAgent> train) {
            Stopwatch watch = Stopwatch.StartNew();
            double[] scores = new double[runs];
            for (int seed = 0; seed < runs; seed++) {
                Tensor.Seed(seed);
                scores[seed] = train(seed).Evaluate(new Pendulum(), 50, new Random(1000 + seed));
            }
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name}: mean {scores.Average():F0}, single runs {string.Join(", ", scores.Select(score => score.ToString("F0", CultureInfo.InvariantCulture)))}, {watch.Elapsed.TotalSeconds / runs:F0} s per run"));
        }
    }

    static Module Network(int outputs, Func<Tensor, Tensor> activation) => new Sequential(new Dense(64, activation), new Dense(64, activation), new Dense(outputs));
}
