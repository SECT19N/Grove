using System.Globalization;
using Grove.Core;
using Grove.Metrics;
using Grove.Models;

namespace Grove.Samples;

/// <summary>Finds broken machines in made-up measurements, without ever being told which ones are broken.</summary>
static class UnusualSample {
    const int Normal = 2000, Broken = 40;

    /// <summary>Compares two models.</summary>
    public static void Run() {
        Tensor.Seed(1);
        Random random = new(1);
        // Machines run slowly or fast. The temperature follows the speed, and that is what goes wrong in half of the broken ones.
        List<float> values = [];
        for (int i = 0; i < Normal + Broken; i++) {
            bool isBroken = i >= Normal, isFast = random.Next(2) is 0;
            float speed = (isFast ? 80 : 30) + 4 * Noise(), temperature = 20 + 0.6f * speed + 2 * Noise(), vibration = 1 + 0.2f * Noise();
            if (isBroken && i % 2 is 0) {
                temperature += isFast ? -22 : 22;                         // fine for another speed, but not for this one
            } else if (isBroken) {
                vibration += 1.2f + random.NextSingle();
            }
            values.AddRange([speed, temperature, vibration]);
        }
        Tensor table = Tensor.FromArray([.. values], Normal + Broken, 3), scaled = (table - table.Mean(0)) / MathOps.Std(table, 0);
        Report("Isolation forest", IsolationForest.Fit(scaled, random).Score(scaled));
        Report("Gaussian mixture", -GaussianMixture.Fit(scaled, 2, random).LogDensity(scaled));
        float[] groups = Dbscan.Fit(scaled, 0.6f, 10).ToArray();
        Console.WriteLine($"DBSCAN finds {groups.Where(group => group >= 0).Distinct().Count()} groups and {groups.Count(group => group < 0)} rows outside, {groups[Normal..].Count(group => group < 0)} of them broken.");

        float Noise() => 2 * (random.NextSingle() + random.NextSingle() + random.NextSingle()) - 3;
    }

    static void Report(string name, Tensor scores) {
        int found = scores.ToArray().Index().OrderByDescending(entry => entry.Item).Take(Broken).Count(entry => entry.Index >= Normal);
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{name}: {found} of {Broken} broken machines are among the {Broken} most unusual of {Normal + Broken} rows."));
    }
}
