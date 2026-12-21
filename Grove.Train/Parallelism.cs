using Grove.Core;

namespace Grove.Train;

/// <summary>Multi-GPU references. These can move to a distributed library later.</summary>
public static class Parallelism {
    /// <summary>replicas[gpu][i] is parameter i on that GPU.</summary>
    public static void AverageGradients(Parameter[][] replicas) {
        int gpuCount = replicas.Length;
        for (int i = 0; i < replicas[0].Length; i++) {
            var sum = replicas[0][i].Grad;
            for (int gpu = 1; gpu < gpuCount; gpu++) sum = sum + replicas[gpu][i].Grad;
            for (int gpu = 0; gpu < gpuCount; gpu++) replicas[gpu][i].Grad = sum / gpuCount;
        }
    }

    public static Tensor ColumnParallel(Tensor input, Tensor[] weightColumns)
        => Tensor.Cat(-1, weightColumns.Select(weights => input.MatMul(weights)).ToArray());

    public static Tensor RowParallel(Tensor[] inputParts, Tensor[] weightRows) {
        var output = inputParts[0].MatMul(weightRows[0]);
        for (int part = 1; part < inputParts.Length; part++) output = output + inputParts[part].MatMul(weightRows[part]);
        return output;
    }

    /// <summary>Idle share of a pipeline with the given stages and micro-batches.</summary>
    public static double Bubble(int stages, int microBatches) => (stages - 1.0) / (microBatches + stages - 1);

    /// <summary>Sharded optimizer memory for mixed-precision Adam.</summary>
    public static double ZeroBytesPerGpu(long parameterCount, int gpuCount, int stage) => stage switch {
        1 => 4.0 * parameterCount + 12.0 * parameterCount / gpuCount,
        2 => 2.0 * parameterCount + 14.0 * parameterCount / gpuCount,
        _ => 16.0 * parameterCount / gpuCount,
    };
}
