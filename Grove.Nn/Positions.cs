using Grove.Core;

namespace Grove.Nn;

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
    /// <returns>The rotated tensor.</returns>
    public static Tensor Rope(Tensor input, float theta = 10000f, int offset = 0) {
        int time = input.Size(-2), headSize = input.Size(-1), half = headSize / 2;
        Tensor inverseFrequency = (Tensor.Arange(half) * (-2f / headSize * MathF.Log(theta))).Exp();
        Tensor positions = (Tensor.Arange(time) + offset).Unsqueeze(1);              // [time, 1]
        Tensor angles = positions * inverseFrequency.Unsqueeze(0);                   // [time, half]
        Tensor cosines = Tensor.Cat(-1, angles.Cos(), angles.Cos());
        Tensor sines = Tensor.Cat(-1, angles.Sin(), angles.Sin());
        Tensor firstHalf = input.Slice(-1, 0, half);
        Tensor secondHalf = input.Slice(-1, half, headSize);
        return input * cosines + Tensor.Cat(-1, -secondHalf, firstHalf) * sines;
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
