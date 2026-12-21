namespace Grove.Data;

public static class AudioTransforms {
    /// <summary>Linear resampling, the simple reference. Quality resampling uses a windowed sinc filter.</summary>
    public static float[] ResampleLinear(float[] samples, int inputRate, int outputRate) {
        int outputLength = (int) ((long) samples.Length * outputRate / inputRate);
        var output = new float[outputLength];
        for (int i = 0; i < outputLength; i++) {
            double sourcePosition = (double) i * inputRate / outputRate;
            int before = (int) sourcePosition, after = Math.Min(before + 1, samples.Length - 1);
            float fraction = (float) (sourcePosition - before);
            output[i] = (1 - fraction) * samples[before] + fraction * samples[after];
        }
        return output;
    }
}
