namespace Grove.Core;

/// <summary>Operations on pairs of numbers that a device can do. The square root ignores the second number.</summary>
enum PairOperation { Add, Subtract, Multiply, Divide, Left, Root, Maximum, Minimum, Greater, GreaterOrEqual, Equal, Exponential, Sigmoid, HyperbolicTangent, ErrorFunction }

/// <summary>A processor for large tensor operations, such as a graphics chip. Whatever it cannot do runs on the CPU, and tensors move between the two by themselves.</summary>
/// <remarks>Everything inside the block uses the device, training and prediction alike. Worth it for CNNs with larger images. Small networks gain nothing. More in the <see href="https://sect19n.github.io/Grove/guides/graphics-chip.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Device" /></example>
public abstract class Device {
    [ThreadStatic] private static Device? current;

    private protected Device() { }

    /// <summary>The device that this thread uses, or null for the CPU alone.</summary>
    public static Device? Current => current;

    /// <summary>Name of the hardware.</summary>
    public abstract string Name { get; }

    /// <summary>Lets this thread use a device until the returned object is disposed. Results stay readable afterwards.</summary>
    /// <param name="device">The device, or null for the CPU alone.</param>
    /// <returns>Dispose it to go back to what was used before.</returns>
    public static IDisposable Use(Device? device) {
        Selection selection = new(current);
        current = device;
        return selection;
    }

    /// <summary>Measures the work of this device for a report from now on. Earlier work is finished first.</summary>
    internal abstract void Join(OperationMeter meter);

    /// <summary>Copies numbers to the device.</summary>
    internal abstract DeviceArray Upload(float[] values);

    // Each of these returns null if the device cannot do it. The CPU then takes over.
    internal abstract DeviceArray? Convolve(Storage images, Storage weights, int batch, WindowShape shape);
    internal abstract DeviceArray? ConvolveInputGradient(Storage gradient, Storage weights, int batch, WindowShape shape);
    internal abstract DeviceArray? ConvolveWeightGradient(Storage images, Storage gradient, int batch, WindowShape shape);
    internal abstract DeviceArray? MatMul(Storage left, Storage right, int rows, int inner, int columns);
    internal abstract DeviceArray? Pair(PairOperation operation, Storage a, Storage b, int[] sizes, int[] aStrides, int[] bStrides);
    internal abstract DeviceArray? Clamp(Storage values, float low, float high);
    internal abstract DeviceArray? KeepInside(Storage gradient, Storage values, float low, float high);

    /// <summary>Copies blocks of neighbouring numbers: block i starts at sourceStart + i * sourceStep and goes to targetStart + i * targetStep. The target is new if it is null.</summary>
    internal abstract DeviceArray CopyBlocks(Storage source, int sourceStart, int sourceStep, DeviceArray? target, int targetLength, int targetStart, int targetStep, int blocks, int length);

    /// <summary>One step of Adam: new weights and new averages.</summary>
    internal abstract (DeviceArray Weights, DeviceArray First, DeviceArray Second) AdamStep(Storage weights, Storage gradient, Storage? first, Storage? second, float scale1, float scale2, float rate, float beta1, float beta2, float epsilon, float decay);

    internal abstract DeviceArray? SumMiddle(Storage values, int outer, int size, int inner);
    internal abstract (DeviceArray Values, DeviceArray Positions)? MaxPool(Storage images, int planes, WindowShape shape);
    internal abstract DeviceArray? MaxPoolGradient(Storage gradient, DeviceArray positions, int planes, WindowShape shape);

    /// <summary>For parts of each channel, two sums. Without a gradient: the mean and the squared distances from it. With one: the sum of the gradient, and of the gradient times the values minus the center.</summary>
    /// <returns>Pairs shaped [batch, channels, parts, 2], and the length of a part. The last part of a channel may be shorter.</returns>
    internal abstract (float[] Sums, int PartLength) ChannelSums(Storage values, Storage? gradient, float[] centers, int batch, int channels, int run);

    /// <summary>For each channel: (values - center) * factor + offset, or with a gradient (gradient + offset - (values - center) * slope) * factor.</summary>
    internal abstract DeviceArray Rescale(Storage values, Storage? gradient, float[] centers, float[] factors, float[] offsets, float[] slopes, int batch, int channels, int run);

    private sealed class Selection(Device? previous) : IDisposable {
        private bool ended;

        public void Dispose() {
            if (!ended) {
                ended = true;
                current = previous;
            }
        }
    }
}

/// <summary>Numbers in the memory of a device.</summary>
abstract class DeviceArray {
    /// <summary>Copies the numbers back.</summary>
    /// <param name="length">How many numbers.</param>
    public abstract float[] Read(int length);
}

/// <summary>The numbers of a tensor, on the CPU, on a device or on both. They never change, so copies stay valid.</summary>
sealed class Storage {
    private float[]? host;
    private DeviceArray? remote;

    /// <summary>Numbers on the CPU.</summary>
    /// <param name="values">The numbers.</param>
    public Storage(float[] values) {
        host = values;
        Length = values.Length;
    }

    /// <summary>Numbers on a device.</summary>
    /// <param name="values">The numbers.</param>
    /// <param name="length">How many there are.</param>
    public Storage(DeviceArray values, int length) {
        remote = values;
        Length = length;
    }

    /// <summary>Number of elements.</summary>
    public int Length { get; }

    /// <summary>True if the CPU has no copy yet.</summary>
    public bool IsOnlyOnDevice => host is null;

    /// <summary>The numbers for the CPU. The first call waits for the device.</summary>
    public float[] Values => host ?? Fetch();

    /// <summary>The numbers for a device. The first call copies them.</summary>
    public DeviceArray On(Device device) {
        lock (this) {
            return remote ??= device.Upload(host!);
        }
    }

    private float[] Fetch() {
        lock (this) {
            return host ??= remote!.Read(Length);
        }
    }
}
