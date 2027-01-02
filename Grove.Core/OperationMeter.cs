using System.Diagnostics;

namespace Grove.Core;

/// <summary>What the processor does for a device, apart from calculating.</summary>
enum DeviceWork { Start, Compile, Wait, Copy }

/// <summary>Collects the numbers for an <see cref="OperationReport"/> on one thread. Without a report there is none, and every function here only checks for that.</summary>
sealed class OperationMeter {
    /// <summary>Why the processor did an operation although a device was in use.</summary>
    public const string TooSmall = "too small", NoKernel = "no kernel", NotOnChip = "numbers not on the chip";

    /// <summary>Name for copies that no operation asked for, such as reading a result.</summary>
    public const string Outside = "Outside of operations";

    [ThreadStatic] private static OperationMeter? current;

    private readonly Dictionary<(string Name, bool IsGradient), OperationCosts> operations = [];
    private readonly List<(Device Device, Action End)> devices = [];
    private OperationStep? open;

    /// <summary>The meter of the report that runs on this thread, or null.</summary>
    public static OperationMeter? Current => current;

    /// <summary>What was used by each operation.</summary>
    public IReadOnlyDictionary<(string Name, bool IsGradient), OperationCosts> Operations => operations;

    /// <summary>Time of each kernel on the devices.</summary>
    public Dictionary<string, (int Count, TimeSpan Time)> Kernels { get; } = [];

    /// <summary>Time of each kind of <see cref="DeviceWork"/>.</summary>
    public TimeSpan[] Work { get; } = new TimeSpan[Enum.GetValues<DeviceWork>().Length];

    /// <summary>Time from start to end, including the work that devices still had to finish.</summary>
    public TimeSpan Total { get; private set; }

    /// <summary>Names of the devices that were used.</summary>
    public IEnumerable<string> Devices => devices.Select(entry => entry.Device.Name);

    /// <summary>True during a backward pass.</summary>
    public bool IsGradient { get; private set; }

    /// <summary>Counts everything as part of the backward pass until the returned object is disposed.</summary>
    /// <returns>Dispose it at the end of the backward pass.</returns>
    public IDisposable Backward() {
        BackwardPass pass = new(this, IsGradient);
        IsGradient = true;
        return pass;
    }

    /// <summary>Runs something and measures it.</summary>
    /// <param name="run">What to run.</param>
    /// <returns>The numbers.</returns>
    public static OperationMeter Of(Action run) {
        if (current is not null) {
            throw new InvalidOperationException("A report is already running on this thread. Measure either the whole or the part.");
        }
        OperationMeter own = new();
        Device.Current?.Join(own);                       // waits for earlier work, which does not belong to this report
        current = own;
        long start = Stopwatch.GetTimestamp();
        try {
            run();
        } finally {
            try {
                own.devices.ForEach(entry => entry.End());
            } finally {
                own.Total = Stopwatch.GetElapsedTime(start);
                current = null;
            }
        }
        return own;
    }

    /// <summary>Starts an operation. Dispose the result at its end.</summary>
    /// <param name="name">Its name, as in <see cref="OperationTrace"/>.</param>
    /// <param name="size">How many numbers it goes through. Few of them explain why it is not on a device.</param>
    /// <returns>The step, or null without a report.</returns>
    public static OperationStep? Step(string name, long size) => current?.Begin(name, null, size);

    /// <summary>Starts work for a device. Dispose the result at its end.</summary>
    /// <param name="work">Kind of work.</param>
    /// <returns>The step, or null without a report.</returns>
    public static OperationStep? StepFor(DeviceWork work) => current?.Begin("", work, 0);

    /// <summary>Notes that a device does the current operation.</summary>
    public static void RanOnDevice() {
        if (current?.open is OperationStep step) {
            step.IsOnDevice = true;
        }
    }

    /// <summary>Notes why the processor does the current operation, unless a device does it after all.</summary>
    /// <param name="reason">One of the reasons above.</param>
    public static void Because(string reason) {
        if (current?.open is OperationStep step) {
            step.Reason = reason;
        }
    }

    /// <summary>Adds a device once.</summary>
    /// <param name="device">The device.</param>
    /// <param name="end">Finishes its work and hands over the remaining times. Runs at the end of the report.</param>
    public void Add(Device device, Action end) => devices.Add((device, end));

    /// <summary>True if the device was added.</summary>
    public bool Has(Device device) => devices.Exists(entry => ReferenceEquals(entry.Device, device));

    /// <summary>The numbers of the operation that is running now.</summary>
    public OperationCosts CurrentCosts() {
        OperationStep? step = open;
        while (step is { Work: not null }) {
            step = step.Parent;
        }
        return CostsOf(step is null ? (Outside, false) : (step.Name, IsGradient));
    }

    /// <summary>Adds the time that a device needed for a kernel.</summary>
    /// <param name="kernel">Name of the kernel.</param>
    /// <param name="costs">The operation that started it.</param>
    /// <param name="time">The time.</param>
    public void AddKernel(string kernel, OperationCosts costs, TimeSpan time) {
        (int count, TimeSpan sum) = Kernels.GetValueOrDefault(kernel);
        Kernels[kernel] = (count + 1, sum + time);
        costs.DeviceTime += time;
    }

    private OperationStep Begin(string name, DeviceWork? work, long size)
        => open = new OperationStep(this, open, name, work, size < Tensor.SmallestDeviceTensor ? TooSmall : NoKernel);

    /// <summary>Ends the innermost step.</summary>
    internal void End(OperationStep step, TimeSpan all, long bytes) {
        TimeSpan own = all - step.Inner;
        open = step.Parent;
        if (step.Parent is not null) {
            step.Parent.Inner += all;
            step.Parent.InnerBytes += step.Work is null ? bytes : step.InnerBytes;      // what a copy from a device creates belongs to the operation
        }
        if (step.Work is DeviceWork work) {
            Work[(int) work] += own;
            if (work is DeviceWork.Wait or DeviceWork.Copy) {
                CurrentCosts().Waiting += own;
            }
            return;
        }
        OperationCosts costs = CostsOf((step.Name, IsGradient));
        costs.ProcessorTime += own;
        costs.BytesCreated += bytes - step.InnerBytes;
        if (step.IsOnDevice) {
            costs.DeviceCount++;
        } else {
            string reason = Device.Current is null ? "" : step.Reason;
            (int count, TimeSpan time) = costs.Reasons.GetValueOrDefault(reason);
            costs.Reasons[reason] = (count + 1, time + own);
        }
    }

    private OperationCosts CostsOf((string, bool) key) {
        if (!operations.TryGetValue(key, out OperationCosts? costs)) {
            operations[key] = costs = new OperationCosts();
        }
        return costs;
    }

    private sealed class BackwardPass(OperationMeter meter, bool before) : IDisposable {
        public void Dispose() => meter.IsGradient = before;
    }
}

/// <summary>What one kind of operation used so far.</summary>
sealed class OperationCosts {
    public int DeviceCount;
    public TimeSpan DeviceTime, ProcessorTime, Waiting;
    public long BytesCreated, BytesToDevice, BytesFromDevice;

    /// <summary>Runs on the processor for each reason. The reason is empty without a device.</summary>
    public Dictionary<string, (int Count, TimeSpan Time)> Reasons { get; } = [];
}

/// <summary>A piece of time inside a report. Steps inside it are not counted twice.</summary>
sealed class OperationStep(OperationMeter meter, OperationStep? parent, string name, DeviceWork? work, string reason) : IDisposable {
    private readonly long start = Stopwatch.GetTimestamp(), startBytes = GC.GetAllocatedBytesForCurrentThread();

    public OperationStep? Parent => parent;
    public string Name => name;
    public DeviceWork? Work => work;
    public string Reason { get; set; } = reason;
    public bool IsOnDevice { get; set; }

    /// <summary>Time of the steps inside this one.</summary>
    public TimeSpan Inner { get; set; }

    /// <summary>Bytes that the steps inside this one created.</summary>
    public long InnerBytes { get; set; }

    /// <summary>Ends the step.</summary>
    public void Dispose() => meter.End(this, Stopwatch.GetElapsedTime(start), GC.GetAllocatedBytesForCurrentThread() - startBytes);
}
