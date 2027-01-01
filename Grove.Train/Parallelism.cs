using Grove.Core;

namespace Grove.Train;

/// <summary>Multi-GPU references. These can move to a distributed library later.</summary>
public static class Parallelism {
    /// <summary>Gives every GPU the average of all gradients. A copy without a gradient for a weight counts as 0.</summary>
    /// <param name="replicas">One copy of the parameters per GPU.</param>
    public static void AverageGradients(Parameter[][] replicas) {
        int gpuCount = replicas.Length;
        for (int i = 0; i < replicas[0].Length; i++) {
            Tensor? sum = null;
            for (int gpu = 0; gpu < gpuCount; gpu++) {
                sum = replicas[gpu][i].Grad is not Tensor own ? sum : sum is null ? own : sum + own;
            }
            if (sum is null) {
                continue;
            }
            for (int gpu = 0; gpu < gpuCount; gpu++) {
                replicas[gpu][i].Grad = sum / gpuCount;
            }
        }
    }

    /// <summary>Matrix multiply with the weights split by column.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="weightColumns">The column blocks of the weights.</param>
    /// <returns>The joined output.</returns>
    public static Tensor ColumnParallel(Tensor input, Tensor[] weightColumns)
        => Tensor.Cat(-1, weightColumns.Select(weights => input.MatMul(weights)).ToArray());

    /// <summary>Matrix multiply with the weights split by row.</summary>
    /// <param name="inputParts">Matching column blocks of the input.</param>
    /// <param name="weightRows">The row blocks of the weights.</param>
    /// <returns>The summed output.</returns>
    public static Tensor RowParallel(Tensor[] inputParts, Tensor[] weightRows) {
        Tensor output = inputParts[0].MatMul(weightRows[0]);
        for (int part = 1; part < inputParts.Length; part++) {
            output = output + inputParts[part].MatMul(weightRows[part]);
        }
        return output;
    }

    /// <summary>Idle share of a pipeline with the given stages and micro-batches.</summary>
    /// <param name="stages">Number of pipeline stages.</param>
    /// <param name="microBatches">Micro-batches per batch.</param>
    /// <returns>Fraction of time the pipeline sits idle.</returns>
    public static double Bubble(int stages, int microBatches) => (stages - 1.0) / (microBatches + stages - 1);

    /// <summary>Sharded optimizer memory for mixed-precision Adam.</summary>
    /// <param name="parameterCount">Number of model parameters.</param>
    /// <param name="gpuCount">Number of GPUs.</param>
    /// <param name="stage">Sharding stage: 1, 2 or 3.</param>
    /// <returns>Memory needed on each GPU, in bytes.</returns>
    public static double ZeroBytesPerGpu(long parameterCount, int gpuCount, int stage) => stage switch {
        1 => 4.0 * parameterCount + 12.0 * parameterCount / gpuCount,
        2 => 2.0 * parameterCount + 14.0 * parameterCount / gpuCount,
        _ => 16.0 * parameterCount / gpuCount,
    };
}
