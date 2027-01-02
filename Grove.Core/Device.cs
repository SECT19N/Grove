namespace Grove.Core;

/// <summary>Operations on pairs of numbers that a device can do. Those of one number ignore the second.</summary>
enum PairOperation {
    Add, Subtract, Multiply, Divide, Left, Root, Maximum, Minimum, Greater, GreaterOrEqual, Equal, Exponential, Sigmoid, HyperbolicTangent, ErrorFunction,
    Logarithm, Absolute, Sign, Sine, Cosine, Tangent, Power, PowerSlope, RootSlope, Angle, Floor, Ceiling, Round, IsNotANumber, LogarithmOfOnePlus, ExponentialMinusOne, Softplus
}

/// <summary>Weight updates that keep one running value for each weight.</summary>
enum UpdateKind { Momentum, Nesterov, Adagrad, RmsProp, Lion }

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

    /// <summary>Copies packed numbers to the device.</summary>
    internal abstract DeviceArray Upload(byte[] values);

    // Each of these returns null if the device cannot do it. The CPU then takes over.
    internal abstract DeviceArray? Convolve(Storage images, Storage weights, int batch, WindowShape shape);
    internal abstract DeviceArray? ConvolveInputGradient(Storage gradient, Storage weights, int batch, WindowShape shape);
    internal abstract DeviceArray? ConvolveWeightGradient(Storage images, Storage gradient, int batch, WindowShape shape);

    /// <summary>Products of matrices. Each side holds one matrix per product, or a single one for all. A turned side is stored with its rows and columns swapped.</summary>
    internal abstract DeviceArray? MatMul(Storage left, bool isLeftTurned, Storage right, bool isRightTurned, int batch, int rows, int inner, int columns);

    /// <summary>Product with packed weights shaped [inputs, outputs], or the way back from the outputs to the inputs.</summary>
    internal abstract DeviceArray? MultiplyPacked(Storage values, PackedCodes weights, int rows, bool isBack);

    internal abstract DeviceArray? Pair(PairOperation operation, Storage a, Storage b, int[] sizes, int[] aStrides, int[] bStrides);

    /// <summary>Picks from a where the condition is not 0, else from b.</summary>
    internal abstract DeviceArray? Choose(Storage condition, Storage a, Storage b, int[] sizes, int[] conditionStrides, int[] aStrides, int[] bStrides);

    internal abstract DeviceArray? Clamp(Storage values, float low, float high);
    internal abstract DeviceArray? KeepInside(Storage gradient, Storage values, float low, float high);

    /// <summary>Copies blocks of neighbouring numbers: block i starts at sourceStart + i * sourceStep and goes to targetStart + i * targetStep. The target is new if it is null.</summary>
    internal abstract DeviceArray CopyBlocks(Storage source, int sourceStart, int sourceStep, DeviceArray? target, int targetLength, int targetStart, int targetStep, int blocks, int length);

    /// <summary>An array of zeros that may be changed with the functions that take a target.</summary>
    internal abstract DeviceArray Zeros(int length);

    /// <summary>Adds neighbouring blocks to the target: block i goes to targetStart + i * targetStep.</summary>
    internal abstract void AddBlocks(Storage source, DeviceArray target, int targetStart, int targetStep, int blocks, int length);

    /// <summary>Takes entries of the middle dimension of [outer, size, inner].</summary>
    internal abstract DeviceArray Pick(Storage source, int[] index, int outer, int size, int inner);

    /// <summary>The way back of <see cref="Pick"/>: adds each entry to the place it came from.</summary>
    internal abstract void AddPicked(Storage gradient, DeviceArray target, int[] index, int outer, int size, int inner);

    /// <summary>One step of Adam: new weights and new averages.</summary>
    internal abstract (DeviceArray Weights, DeviceArray First, DeviceArray Second) AdamStep(Storage weights, Storage gradient, Storage? first, Storage? second, float scale1, float scale2, float rate, float beta1, float beta2, float epsilon, float decay);

    /// <summary>One step of another optimizer: new weights and the new running value. What the three numbers mean depends on the kind.</summary>
    internal abstract (DeviceArray Weights, DeviceArray State) Update(UpdateKind kind, Storage weights, Storage gradient, Storage? state, float rate, float first, float second, float third);

    /// <summary>Brings each row to mean 0 and deviation 1, or only divides it by its root mean square.</summary>
    /// <returns>The rows, and two numbers for each that the gradient needs.</returns>
    internal abstract (DeviceArray Values, DeviceArray Factors) NormalizeRows(Storage values, int rows, int size, bool isCentered, float epsilon);

    /// <summary>The way back of <see cref="NormalizeRows"/>, from its two results.</summary>
    internal abstract DeviceArray NormalizeRowsGradient(Storage gradient, Storage output, DeviceArray factors, int rows, int size, bool isCentered);

    /// <summary>Probabilities of each row, or their logarithms.</summary>
    internal abstract DeviceArray Softmax(Storage values, int rows, int size, bool isLogarithm);

    /// <summary>The way back of <see cref="Softmax"/>, from its result.</summary>
    internal abstract DeviceArray SoftmaxGradient(Storage gradient, Storage output, int rows, int size, bool isLogarithm);

    /// <summary>Largest or smallest value along the middle dimension, and where it was.</summary>
    internal abstract (DeviceArray Values, DeviceArray Positions)? Extreme(Storage values, int outer, int size, int inner, bool isLargest);
    internal abstract DeviceArray ExtremeGradient(Storage gradient, DeviceArray positions, int outer, int size, int inner);

    internal abstract DeviceArray? SumMiddle(Storage values, int outer, int size, int inner);
    internal abstract (DeviceArray Values, DeviceArray Positions)? MaxPool(Storage images, int planes, WindowShape shape);
    internal abstract DeviceArray? MaxPoolGradient(Storage gradient, DeviceArray positions, int planes, WindowShape shape);

    /// <summary>Batch norm with the statistics of the batch itself.</summary>
    /// <returns>The result, the mean and the variance of each channel, and two numbers for each that the gradient needs.</returns>
    internal abstract (DeviceArray Values, DeviceArray Means, DeviceArray Variances, DeviceArray Factors) NormalizeChannels(Storage values, Storage scale, Storage shift, float epsilon, int batch, int channels, int run);

    /// <summary>The way back of <see cref="NormalizeChannels"/> to the scale and the shift.</summary>
    internal abstract (DeviceArray Scale, DeviceArray Shift) NormalizeChannelsProducts(Storage values, Storage gradient, DeviceArray factors, int batch, int channels, int run);

    /// <summary>The way back of <see cref="NormalizeChannels"/> to the input, from the other two gradients.</summary>
    internal abstract DeviceArray NormalizeChannelsGradient(Storage values, Storage gradient, Storage scale, DeviceArray factors, DeviceArray scaleGradient, DeviceArray shiftGradient, int batch, int channels, int run);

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

/// <summary>Packed weights as a device reads them: 16 outputs side by side, and four inputs of each together.</summary>
/// <param name="bits">8 or 4 bits for each code.</param>
/// <param name="inputs">Weights per output.</param>
/// <param name="outputs">Number of outputs.</param>
/// <param name="codes">The codes. Those of 4 bits hold outputs 0 to 7 in the lower halves and 8 to 15 in the upper ones.</param>
/// <param name="scales">Scales shaped [groups of 16 outputs, blocks, 16].</param>
/// <param name="block">Inputs with a common scale.</param>
/// <param name="table">What each code of 4 bits stands for.</param>
sealed class PackedCodes(int bits, int inputs, int outputs, byte[] codes, float[] scales, int block, float[] table) {
    private DeviceArray? remoteCodes;

    public int Bits => bits;
    public int Inputs => inputs;
    public int Outputs => outputs;
    public int Block => block;
    public Storage Scales { get; } = new(scales);
    public Storage Table { get; } = new(table);

    /// <summary>The codes on a device. The first call copies them.</summary>
    public DeviceArray On(Device device) {
        lock (this) {
            return remoteCodes ??= device.Upload(codes);
        }
    }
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

    /// <summary>The numbers for the CPU if it has a copy, otherwise null.</summary>
    public float[]? Present => host;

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
