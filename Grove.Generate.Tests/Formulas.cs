using System.Numerics;

namespace Grove.Generate.Tests;

/// <summary>The published calculations, written with plain loops and 64-bit numbers. Rows are positions in the text.</summary>
internal static class Formulas {
    /// <summary>Weights with the outputs first, as in published files.</summary>
    public static double[][] Dense(double[][] rows, Tensor weights, Tensor? bias = null) {
        float[] numbers = weights.ToArray();
        float[]? offsets = bias?.ToArray();
        int outputs = weights.Size(0), inputs = weights.Size(1);
        return [.. rows.Select(row => Enumerable.Range(0, outputs).Select(output => Enumerable.Range(0, inputs).Sum(input => row[input] * numbers[output * inputs + input]) + (offsets?[output] ?? 0)).ToArray())];
    }

    /// <summary>Rows of a table.</summary>
    public static double[][] Rows(Tensor table, IEnumerable<int> rows) {
        float[] numbers = table.ToArray();
        int size = table.Size(1);
        return [.. rows.Select(row => Array.ConvertAll(numbers[(row * size)..((row + 1) * size)], value => (double) value))];
    }

    public static double[][] LayerNorm(double[][] rows, Tensor scale, Tensor? shift, double epsilon) {
        float[] scales = scale.ToArray();
        float[]? shifts = shift?.ToArray();
        return [.. rows.Select(row => {
            double mean = row.Average(), spread = Math.Sqrt(row.Average(value => (value - mean) * (value - mean)) + epsilon);
            return row.Select((value, i) => (value - mean) / spread * scales[i] + (shifts?[i] ?? 0)).ToArray();
        })];
    }

    /// <param name="added">Added to the stored scale. It is 1 for Gemma.</param>
    public static double[][] RmsNorm(double[][] rows, Tensor scale, double epsilon, double added = 0) {
        float[] scales = scale.ToArray();
        return [.. rows.Select(row => {
            double size = Math.Sqrt(row.Average(value => value * value) + epsilon);
            return row.Select((value, i) => value / size * (scales[i] + added)).ToArray();
        })];
    }

    public static double[][] Add(double[][] first, double[][] second, double factor = 1) => [.. first.Zip(second, (a, b) => a.Zip(b, (c, d) => c + factor * d).ToArray())];

    public static double[][] Map(double[][] rows, Func<double, double> function) => [.. rows.Select(row => row.Select(function).ToArray())];

    public static double[][] Multiply(double[][] first, double[][] second) => [.. first.Zip(second, (a, b) => a.Zip(b, (c, d) => c * d).ToArray())];

    public static double Silu(double value) => value / (1 + Math.Exp(-value));

    public static double GeluTanh(double value) => 0.5 * value * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (value + 0.044715 * value * value * value)));

    /// <summary>The normal distribution, added up in small steps.</summary>
    public static double Gelu(double value) => value * (0.5 + Enumerable.Range(0, 2000).Sum(step => Math.Exp(-Math.Pow(value * (step + 0.5) / 2000, 2) / 2)) * value / 2000 / Math.Sqrt(2 * Math.PI));

    /// <summary>Group of a signed distance in DeBERTa: small ones have their own, and larger ones share one per step of the logarithm.</summary>
    /// <param name="distance">Query minus key.</param>
    /// <param name="buckets">position_buckets.</param>
    /// <param name="farthest">max_relative_positions.</param>
    /// <returns>Row in the table of distances.</returns>
    public static int DebertaGroup(int distance, int buckets, int farthest) {
        int half = buckets / 2, size = Math.Abs(distance);
        double group = size <= half ? size : Math.Ceiling(Math.Log((double) size / half) / Math.Log((farthest - 1.0) / half) * (half - 1)) + half;
        return Math.Min(2 * buckets - 1, Math.Max(0, (int) (Math.Sign(distance) * group) + buckets));
    }

    /// <summary>Group of a distance in T5: half of them for each direction.</summary>
    public static int T5Group(int query, int key, int groups, int farthest) {
        int side = groups / 2, exact = side / 2, distance = Math.Abs(query - key);
        int group = distance < exact ? distance : Math.Min(side - 1, (int) (exact + Math.Log((double) distance / exact) / Math.Log((double) farthest / exact) * (side - exact)));
        return key > query ? group + side : group;
    }

    /// <summary>Attention with several heads. Groups of heads can share keys and values.</summary>
    /// <param name="sees">Number to add to the score of (head, query, key), or null if the query does not see the key.</param>
    /// <param name="rotaryBase">Base of the rotary positions, or null for none. The two halves of a head are the real and the imaginary parts.</param>
    /// <param name="scale">Number to multiply the scores with, or null for 1 / sqrt(head size).</param>
    /// <param name="stretch">How much slower the rotary positions turn.</param>
    /// <param name="limit">Largest score, or null for none.</param>
    /// <param name="turned">How many numbers of each head are turned, or null for all.</param>
    /// <param name="divisors">How much slower each pair turns, or null.</param>
    /// <param name="growth">Factor for the turned numbers.</param>
    /// <param name="ofQuery">Factor for all numbers of the query at a place, or null.</param>
    public static double[][] Attend(double[][] queries, double[][] keys, double[][] values, int heads, int groups, Func<int, int, int, double?> sees, double? rotaryBase = null, double? scale = null, double stretch = 1,
                                    double? limit = null, int? turned = null, double[]? divisors = null, double growth = 1, Func<int, double>? ofQuery = null) {
        int size = queries[0].Length / heads, part = turned ?? size, half = part / 2;
        double[][] joined = [.. queries.Select(_ => new double[heads * size])];
        for (int head = 0; head < heads; head++) {
            int shared = head * groups / heads;
            for (int query = 0; query < queries.Length; query++) {
                double[] weights = [.. keys.Select((_, key) => sees(head, query, key) is double extra ? Math.Exp(Limit(Score(head, shared, query, key) * (ofQuery?.Invoke(query) ?? 1) * (scale ?? 1 / Math.Sqrt(size)), limit) + extra) : 0)];
                for (int i = 0; i < size; i++) {
                    joined[query][head * size + i] = weights.Select((weight, key) => weight * values[key][shared * size + i]).Sum() / weights.Sum();
                }
            }
        }
        return joined;

        double Score(int head, int shared, int query, int key) => rotaryBase is null ? Enumerable.Range(0, size).Sum(i => queries[query][head * size + i] * keys[key][shared * size + i]) : Enumerable.Range(0, half).Sum(pair => (Turned(queries[query], head, pair, query) * Complex.Conjugate(Turned(keys[key], shared, pair, key))).Real) * growth * growth
            + Enumerable.Range(part, size - part).Sum(i => queries[query][head * size + i] * keys[key][shared * size + i]);
        Complex Turned(double[] row, int head, int pair, int time)
            => new Complex(row[head * size + pair], row[head * size + pair + half]) * Complex.FromPolarCoordinates(1, rotaryBase is double own ? time / stretch / (divisors?[pair] ?? 1) * Math.Pow(own, -2.0 * pair / part) : 0);
    }

    /// <summary>How much slower each pair turns with yarn, step by step as in the published code of Transformers.</summary>
    public static double[] YarnDivisors(int size, double rotaryBase, double factor, double original, double fast = 32, double slow = 1, bool truncate = true) {
        double low = size * Math.Log(original / (fast * 2 * Math.PI)) / (2 * Math.Log(rotaryBase)), high = size * Math.Log(original / (slow * 2 * Math.PI)) / (2 * Math.Log(rotaryBase));
        if (truncate) {
            low = Math.Floor(low);
            high = Math.Ceiling(high);
        }
        low = Math.Max(low, 0);
        high = Math.Min(high, size - 1);
        high = low == high ? high + 0.001 : high;
        double[] divisors = new double[size / 2];
        for (int pair = 0; pair < divisors.Length; pair++) {
            double speed = 1 / Math.Pow(rotaryBase, 2.0 * pair / size), slowed = Math.Min(1, Math.Max(0, (pair - low) / (high - low)));
            divisors[pair] = speed / (speed / factor * slowed + speed * (1 - slowed));
        }
        return divisors;
    }

    /// <summary>How much slower each pair turns with the dynamic recipe, which makes the base larger.</summary>
    public static double[] DynamicDivisors(int size, double rotaryBase, double factor, int original, int length) {
        double larger = rotaryBase * Math.Pow(factor * Math.Max(length, original) / original - (factor - 1), size / (size - 2.0));
        return [.. Enumerable.Range(0, size / 2).Select(pair => Math.Pow(larger, 2.0 * pair / size) / Math.Pow(rotaryBase, 2.0 * pair / size))];
    }

    public static double Limit(double score, double? limit) => limit is double most ? most * Math.Tanh(score / most) : score;
}
