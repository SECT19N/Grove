using Grove.Core;

namespace Grove.Nn;

/// <summary>Slows rotary positions down, so that a model can read longer texts than those it first learned from.</summary>
/// <param name="Factor">How many times longer the texts may be.</param>
public sealed record RotaryScaling(float Factor) {
    /// <summary>With these limits, as in Llama 3.1, only the slow rotations are changed: those that turn less often than this many times in <see cref="OriginalLength"/> positions. Null changes all of them alike.</summary>
    public float? LowFactor { get; init; }

    /// <summary>Rotations that turn more often than this many times in <see cref="OriginalLength"/> positions stay as they are. Between the two limits, the change grows step by step.</summary>
    public float HighFactor { get; init; } = 4;

    /// <summary>Longest text that the model first learned from. Only used together with <see cref="LowFactor"/> or <see cref="LongDivisors"/>.</summary>
    public int OriginalLength { get; init; } = 8192;

    /// <summary>How many times slower each pair turns in texts up to <see cref="OriginalLength"/>, as in Phi-4 mini (longrope). Together with <see cref="LongDivisors"/> this replaces <see cref="Factor"/>. Null leaves both out.</summary>
    public IReadOnlyList<float>? ShortDivisors { get; init; }

    /// <summary>How many times slower each pair turns in longer texts. All positions of a text use the same list, so nothing can be kept from the time when it was shorter.</summary>
    public IReadOnlyList<float>? LongDivisors { get; init; }

    /// <summary>Makes the turned queries and keys larger by this factor. Models with two lists were trained with one.</summary>
    public float SizeFactor { get; init; } = 1;

    /// <summary>Longest text for the first of two lists, or null if there is only one way to turn.</summary>
    internal int? Border => LongDivisors is null ? null : OriginalLength;

    /// <summary>The factors for all rotations of a head.</summary>
    /// <param name="headSize">Features per head that are turned.</param>
    /// <param name="theta">Base of the rotation frequencies.</param>
    /// <param name="length">Length of the whole text. It only matters with two lists.</param>
    /// <returns>One factor for each pair of features.</returns>
    public float[] Factors(int headSize, float theta, int length = 0) {
        float[] factors = new float[headSize / 2];
        if ((length > OriginalLength ? LongDivisors : ShortDivisors) is IReadOnlyList<float> divisors) {
            if (divisors.Count != factors.Length) {
                throw new ArgumentException($"There are {divisors.Count} divisors for {factors.Length} pairs of features.", nameof(headSize));
            }
            return [.. divisors.Select(divisor => 1 / divisor)];
        }
        for (int pair = 0; pair < factors.Length; pair++) {
            double turns = OriginalLength * Math.Pow(theta, -2.0 * pair / headSize) / (2 * Math.PI);
            double kept = LowFactor is float low ? Math.Clamp((turns - low) / (HighFactor - low), 0, 1) : 0;
            factors[pair] = (float) (kept + (1 - kept) / Factor);
        }
        return factors;
    }
}

/// <summary>Position information for sequences.</summary>
public static class Positions {
    /// <summary>Fixed sine and cosine position encodings.</summary>
    /// <param name="maxLength">Number of positions.</param>
    /// <param name="features">Size of each encoding.</param>
    /// <returns>Table indexed [position, feature].</returns>
    public static float[,] Sinusoidal(int maxLength, int features) {
        float[,] encoding = new float[maxLength, features];
        for (int position = 0; position < maxLength; position++) {
            for (int pair = 0; pair < features / 2; pair++) {
                double angle = position / Math.Pow(10000, 2.0 * pair / features);
                encoding[position, 2 * pair] = (float) Math.Sin(angle);
                encoding[position, 2 * pair + 1] = (float) Math.Cos(angle);
            }
        }
        return encoding;
    }

    /// <summary>Adds trainable position vectors to the input.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="positionTable">One trainable row per position.</param>
    /// <returns>The input with position vectors added.</returns>
    public static Tensor AddLearned(Tensor input, Tensor positionTable) => input + positionTable.Slice(0, 0, input.Size(1));

    /// <summary>Rotates each pair of features (one from each half) by an angle that grows with position. Apply to queries and keys, not values. input [batch, heads, time, headSize]. offset = positions already in the KV cache.</summary>
    /// <param name="input">Queries or keys.</param>
    /// <param name="theta">Base of the rotation frequencies.</param>
    /// <param name="offset">Positions already in the KV cache.</param>
    /// <param name="scaling">Slows the rotations down for longer texts, or null.</param>
    /// <param name="turned">Turn only this many features at the start of each head, as Phi-4 mini does, or null for all.</param>
    /// <returns>The rotated tensor.</returns>
    public static Tensor Rope(Tensor input, float theta = 10000f, int offset = 0, RotaryScaling? scaling = null, int? turned = null) {
        if (turned < input.Size(-1)) {
            return Tensor.Cat(-1, Rope(input.Slice(-1, 0, turned.Value), theta, offset, scaling), input.Slice(-1, turned.Value, input.Size(-1)));
        }
        int time = input.Size(-2), headSize = input.Size(-1), half = headSize / 2;
        Tensor inverseFrequency = (Tensor.Arange(half) * (-2f / headSize * MathF.Log(theta))).Exp();
        if (scaling is not null) {
            inverseFrequency = inverseFrequency * Tensor.FromArray(scaling.Factors(headSize, theta, offset + time), half);
        }
        Tensor positions = (Tensor.Arange(time) + offset).Unsqueeze(1);              // [time, 1]
        Tensor angles = positions * inverseFrequency.Unsqueeze(0);                   // [time, half]
        Tensor cosines = Tensor.Cat(-1, angles.Cos(), angles.Cos());
        Tensor sines = Tensor.Cat(-1, angles.Sin(), angles.Sin());
        Tensor firstHalf = input.Slice(-1, 0, half);
        Tensor secondHalf = input.Slice(-1, half, headSize);
        Tensor result = input * cosines + Tensor.Cat(-1, -secondHalf, firstHalf) * sines;
        return scaling is null or { SizeFactor: 1 } ? result : result * scaling.SizeFactor;
    }

    /// <summary>Sorts the distances between positions into groups, as T5 and MPNet do. Short distances have a group of their own, longer ones share one, and each direction has half of the groups.</summary>
    /// <param name="time">Number of positions.</param>
    /// <param name="groups">Number of groups. Must divide by 4.</param>
    /// <param name="farthest">Distance from which on everything is in the last group.</param>
    /// <returns>Group numbers shaped [query, key].</returns>
    public static Tensor DistanceGroups(int time, int groups = 32, int farthest = 128) {
        int perSide = groups / 2, exact = perSide / 2;
        float[] result = new float[time * time];
        for (int query = 0; query < time; query++) {
            for (int key = 0; key < time; key++) {
                int distance = Math.Abs(query - key);
                int group = distance < exact ? distance : Math.Min(perSide - 1, exact + (int) (Math.Log((double) distance / exact) / Math.Log((double) farthest / exact) * (perSide - exact)));
                result[query * time + key] = key > query ? group + perSide : group;
            }
        }
        return Tensor.FromArray(result, time, time);
    }

    /// <summary>Sorts the distances between positions into groups, as DeBERTa does. Up to a quarter of the number of groups, each distance has one of its own, and longer ones share one. The group in the middle is that of the distance 0.</summary>
    /// <param name="time">Number of positions.</param>
    /// <param name="groups">Number of groups for both directions together. Must divide by 4.</param>
    /// <param name="farthest">Distance at which the last group starts.</param>
    /// <returns>Group numbers shaped [query, key].</returns>
    public static Tensor CenteredDistanceGroups(int time, int groups = 512, int farthest = 512) {
        int perSide = groups / 2, exact = perSide / 2;
        float[] result = new float[time * time];
        for (int query = 0; query < time; query++) {
            for (int key = 0; key < time; key++) {
                int distance = Math.Abs(query - key);
                int group = distance <= exact ? distance : exact + (int) Math.Ceiling(Math.Log((double) distance / exact) / Math.Log((farthest - 1.0) / exact) * (exact - 1));
                result[query * time + key] = Math.Clamp(perSide + (query > key ? group : -group), 0, groups - 1);
            }
        }
        return Tensor.FromArray(result, time, time);
    }

    /// <summary>[heads, time, time]; add to scores before the causal mask. The slopes are for a power-of-two head count.</summary>
    /// <param name="heads">Number of attention heads.</param>
    /// <param name="time">Number of positions.</param>
    /// <returns>A bias to add to the attention scores.</returns>
    public static Tensor AlibiBias(int heads, int time) {
        float[] slopes = new float[heads];
        for (int head = 0; head < heads; head++) {
            slopes[head] = MathF.Pow(2, -8f * (head + 1) / heads);
        }
        Tensor distance = (Tensor.Arange(time).Unsqueeze(1) - Tensor.Arange(time).Unsqueeze(0)).Unsqueeze(0);
        return -Tensor.FromArray(slopes, heads, 1, 1) * distance;
    }
}
