namespace Grove.Core;

/// <summary>Turns gradient recording on and off.</summary>
/// <remarks>Use <c>NoGrad</c> when you only want answers from a model. It saves memory and time. <c>Predict</c> does this by itself.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Autograd" /></example>
public static class Autograd {
    [ThreadStatic] private static int pauseDepth;

    /// <summary>True while operations on this thread record how to compute their gradients.</summary>
    public static bool IsRecording => pauseDepth is 0;

    /// <summary>Stops recording on this thread until the returned object is disposed. Saves memory during evaluation.</summary>
    /// <returns>Dispose it to go back to recording.</returns>
    public static IDisposable NoGrad() {
        pauseDepth++;
        return new Pause();
    }

    /// <summary>Ends one pause when disposed.</summary>
    private sealed class Pause : IDisposable {
        private bool ended;

        /// <inheritdoc/>
        public void Dispose() {
            if (!ended) {
                ended = true;
                pauseDepth--;
            }
        }
    }
}

/// <summary>Link from a result to one of its inputs. Exactly one of the two functions is set.</summary>
/// <param name="Parent">The input.</param>
/// <param name="Compute">Turns the gradient of the result into the gradient of the input.</param>
/// <param name="Accumulate">Adds straight into the gradient of the input. Cheaper when few elements were used.</param>
/// <param name="AccumulateOnDevice">The same as <paramref name="Accumulate"/> for a sum on a device, if there is a way.</param>
/// <param name="Name">The operation, for reports. Only needed with <paramref name="Accumulate"/>, because the other function consists of operations with names.</param>
readonly record struct Edge(Tensor Parent, Func<Tensor, Tensor>? Compute, Action<Tensor, float[]>? Accumulate = null, string Name = "", Action<Tensor, Device, DeviceArray>? AccumulateOnDevice = null);

/// <summary>A gradient that is still being added up.</summary>
sealed class PartialGradient {
    private readonly int[] shape;
    private Tensor? shared;
    private float[]? total;
    private DeviceArray? remote;

    /// <summary>Starts with nothing.</summary>
    /// <param name="shape">Shape of the gradient.</param>
    public PartialGradient(int[] shape) => this.shape = shape;

    /// <summary>The sum so far.</summary>
    public Tensor Total => remote is not null ? new Tensor(new Storage(remote, Kernels.Count(shape)), shape) : shared ?? new Tensor(total ?? new float[Kernels.Count(shape)], shape);

    /// <summary>Adds a contribution.</summary>
    /// <param name="gradient">Gradient from one use of the tensor.</param>
    public void Add(Tensor gradient) {
        gradient = gradient.Viewed(shape);
        if (remote is not null) {
            shared = Total;                  // from here on a tensor like any other
            remote = null;
        }
        if (total is null && shared is null) {
            shared = gradient;            // not copied until a second contribution arrives
            return;
        }
        using OperationStep? step = OperationMeter.Step("Add", Kernels.Count(shape));
        if (shared is not null && Tensor.AddOnDevice(shared, gradient) is Tensor sum) {
            shared = sum;
        } else {
            Kernels.AddInto(Writable(), gradient.Data);
        }
    }

    /// <summary>The sum so far as an array that may be changed.</summary>
    /// <returns>The array.</returns>
    public float[] Writable() {
        total ??= remote is not null ? Total.ToArray() : shared is null ? new float[Kernels.Count(shape)] : shared.ToArray();
        remote = null;
        shared = null;
        return total;
    }

    /// <summary>Whether the sum is only on a device.</summary>
    public bool IsOnDevice => remote is not null || shared?.Numbers.IsOnlyOnDevice is true;

    /// <summary>The sum so far as an array on a device that may be changed, or null if the sum is on the processor.</summary>
    /// <param name="device">The device.</param>
    /// <returns>The array.</returns>
    public DeviceArray? WritableOn(Device device) {
        if (total is not null) {
            return null;
        }
        int count = Kernels.Count(shape);
        remote ??= shared is null ? device.Zeros(count) : device.CopyBlocks(shared.Numbers, 0, count, null, count, 0, count, 1, count);
        shared = null;
        return remote;
    }
}
