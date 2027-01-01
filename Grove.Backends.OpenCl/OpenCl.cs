using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Grove.Core;

namespace Grove.Backends.OpenCl;

/// <summary>Runs large tensor operations on a graphics chip through OpenCL, which is part of the graphics driver. Tested with Intel Iris Xe.</summary>
/// <remarks>Use it for CNNs and transformers on a computer with integrated graphics. No extra software is needed. More in the <see href="https://sect19n.github.io/Grove/guides/graphics-chip.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Device" /></example>
public sealed unsafe class OpenCl : Device {
    const ulong GraphicsDevice = 4;
    const uint DeviceNameInfo = 0x102B, ExtensionsInfo = 0x1030, SubgroupSizesInfo = 0x4108, LargestBufferInfo = 0x1010, LargestGroupInfo = 0x1004;

    /// <summary>Values that one work item adds up.</summary>
    const int PartLength = 1024;

    /// <summary>Tasks that keep the whole chip busy.</summary>
    const int EnoughTasks = 640;

    static readonly Lazy<(OpenCl? Device, string Problem)> found = new(Find);

    private readonly nint context;
    private readonly nint device;
    private readonly nint plainQueue;
    private readonly nint uploads;
    private readonly bool hasSubgroups;
    private readonly long largestBuffer;
    private readonly string source;
    private readonly Dictionary<string, nint> programs = [];
    private readonly Dictionary<(string, string), nint> kernels = [];
    private readonly ConcurrentDictionary<long, Pool> free = new();
    private readonly Lock gate = new();
    private readonly Queue<(nint Event, string Kernel, OperationCosts Costs, OperationMeter Meter)> measured = new();
    private nint queue;
    private Block? zero;
    private int reports;
    private long inUse;
    private long started;
    private long finished;
    private long collectAt = 1L << 30;

    private OpenCl(nint device) {
        this.device = device;
        int error;
        nint own = device;
        context = Native.clCreateContext(null, 1, &own, 0, 0, &error);
        Check(error, "create a context");
        queue = plainQueue = Native.clCreateCommandQueue(context, device, 0, &error);
        Check(error, "create a queue");
        uploads = Native.clCreateCommandQueue(context, device, 0, &error);
        Check(error, "create a queue for uploads");
        Name = Text(device, DeviceNameInfo);
        string extensions = Text(device, ExtensionsInfo);
        nuint* sizes = stackalloc nuint[16];
        nuint used = 0;
        hasSubgroups = extensions.Contains("cl_intel_subgroups") && extensions.Contains("cl_intel_required_subgroup_size")
            && Native.clGetDeviceInfo(device, SubgroupSizesInfo, 16 * (nuint) sizeof(nuint), sizes, &used) is 0 && new Span<nuint>(sizes, (int) used / sizeof(nuint)).Contains(16u);
        long largest = 0;
        Check(Native.clGetDeviceInfo(device, LargestBufferInfo, 8, &largest, null), "ask for the memory size");
        largestBuffer = largest;
        using Stream stream = typeof(OpenCl).Assembly.GetManifestResourceStream("kernels.cl")!;
        using StreamReader reader = new(stream);
        source = reader.ReadToEnd();
    }

    /// <summary>True if this computer has a graphics chip with an OpenCL driver.</summary>
    public static bool IsAvailable => found.Value.Device is not null;

    /// <summary>The first graphics chip. Use it with <see cref="Device.Use"/>.</summary>
    public static OpenCl Default => found.Value.Device ?? throw new PlatformNotSupportedException($"No graphics chip can be used through OpenCL: {found.Value.Problem}");

    /// <inheritdoc/>
    public override string Name { get; }

    /// <summary>Waits until all work so far is done. Only needed to measure time.</summary>
    public void Finish() {
        lock (gate) {
            WaitForAll();
        }
    }

    /// <summary>Waits for all kernels. Call it with the gate locked.</summary>
    private void WaitForAll() {
        Check(Native.clFinish(queue), "finish");
        Volatile.Write(ref finished, started);
    }

    // Reports

    /// <summary>Lets the driver measure each kernel. That needs a queue of its own, so that nothing is slower without a report.</summary>
    internal override void Join(OperationMeter meter) {
        if (meter.Has(this)) {
            return;
        }
        lock (gate) {
            if (reports is 0) {
                const ulong MeasureTime = 2;
                int error;
                nint own = Native.clCreateCommandQueue(context, device, MeasureTime, &error);
                Check(error, "create a queue that measures time");
                if (Native.clFinish(queue) is int problem and not 0) {
                    _ = Native.clReleaseCommandQueue(own);
                    Check(problem, "finish");
                }
                queue = own;
            }
            reports++;
        }
        meter.Add(this, Leave);
    }

    /// <summary>Waits for the work of a report and goes back to the queue that does not measure.</summary>
    private void Leave() {
        using OperationStep? step = OperationMeter.StepFor(DeviceWork.Wait);
        lock (gate) {
            int error = Native.clFinish(queue);
            try {
                CollectTimes();
            } finally {
                if (--reports is 0) {
                    _ = Native.clReleaseCommandQueue(queue);
                    queue = plainQueue;
                }
            }
            Check(error, "finish");
        }
    }

    /// <summary>Takes the times of all kernels that are done. They finish in the order in which they were started.</summary>
    private void CollectTimes() {
        const uint Status = 0x11D3, Start = 0x1282, End = 0x1283;
        while (measured.TryPeek(out (nint Event, string Kernel, OperationCosts Costs, OperationMeter Meter) next)) {
            int status = 0;
            Check(Native.clGetEventInfo(next.Event, Status, 4, &status, null), "tell whether a kernel is done");
            if (status > 0) {
                return;                                          // still waiting or running. Below 0 it failed
            }
            measured.Dequeue();
            ulong start = 0, end = 0;
            if (status is 0) {
                Check(Native.clGetEventProfilingInfo(next.Event, Start, 8, &start, null), "measure a kernel");
                Check(Native.clGetEventProfilingInfo(next.Event, End, 8, &end, null), "measure a kernel");
                next.Meter.AddKernel(next.Kernel, next.Costs, TimeSpan.FromMicroseconds((end - start) / 1000.0));
            }
            _ = Native.clReleaseEvent(next.Event);
        }
    }

    static (OpenCl?, string) Find() {
        try {
            uint count = 0;
            if (Native.clGetPlatformIDs(0, null, &count) is not 0 || count is 0) {
                return (null, "there is no driver.");
            }
            nint[] platforms = new nint[count];
            fixed (nint* target = platforms) {
                Check(Native.clGetPlatformIDs(count, target, null), "list the drivers");
            }
            foreach (nint platform in platforms) {
                nint device;
                if (Native.clGetDeviceIDs(platform, GraphicsDevice, 1, &device, null) is 0) {
                    return (new OpenCl(device), "");
                }
            }
            return (null, "the drivers list no graphics chip.");
        } catch (Exception error) when (error is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException) {
            return (null, error.Message);
        }
    }

    static string Text(nint device, uint what) {
        nuint length = 0;
        Check(Native.clGetDeviceInfo(device, what, 0, null, &length), "ask for a name");
        byte[] bytes = new byte[length];
        fixed (byte* target = bytes) {
            Check(Native.clGetDeviceInfo(device, what, length, target, null), "ask for a name");
        }
        return Encoding.UTF8.GetString(bytes).TrimEnd('\0');
    }

    static void Check(int error, string action) {
        if (error is not 0) {
            throw new InvalidOperationException($"The graphics driver could not {action} (OpenCL error {error}).{(error is -4 or -5 or -61 ? " There may be too little memory. Try a smaller batch." : "")}");
        }
    }

    // Memory

    /// <summary>Memory of one size that is free. Kernels run in order, so they can take any of it. An upload does not wait for kernels, so it needs memory that none of them still uses.</summary>
    private sealed class Pool {
        private readonly LinkedList<(nint Handle, long LastUse)> blocks = new();

        public void Add(nint handle, long lastUse) {
            lock (blocks) {
                blocks.AddLast((handle, lastUse));
            }
        }

        /// <summary>Takes what was used last, which is the most likely to be in the cache.</summary>
        public bool TryTake(out nint handle) {
            lock (blocks) {
                handle = blocks.Last?.Value.Handle ?? 0;
                if (handle is not 0) {
                    blocks.RemoveLast();
                }
                return handle is not 0;
            }
        }

        /// <summary>Takes memory whose last kernel is done.</summary>
        /// <param name="finished">Number of kernels that are done.</param>
        /// <param name="handle">The memory.</param>
        /// <param name="waiting">How many blocks are free but may still be in use.</param>
        public bool TryTakeIdle(long finished, out nint handle, out int waiting) {
            lock (blocks) {
                handle = 0;
                waiting = blocks.Count;
                if (blocks.First is not { } oldest || oldest.Value.LastUse > finished) {
                    return false;
                }
                handle = oldest.Value.Handle;
                blocks.RemoveFirst();
                return true;
            }
        }
    }

    /// <summary>A piece of device memory. It goes back to the pool once nothing refers to it.</summary>
    private sealed class Block(OpenCl owner, nint handle, long size) : DeviceArray {
        public nint Handle => handle;

        ~Block() => owner.Return(handle, size);

        public override float[] Read(int length) {
            float[] values = new float[length];
            owner.Download(this, values);
            return values;
        }
    }

    private Block Rent(long numbers) {
        using OperationStep? starting = OperationMeter.StepFor(DeviceWork.Start);
        long size = SizeFor(4 * numbers);
        if (free.TryGetValue(size, out Pool? pool) && pool.TryTake(out nint known)) {
            Interlocked.Add(ref inUse, size);
            return new Block(this, known, size);
        }
        return Reserve(size);
    }

    /// <summary>Memory that no kernel uses any more.</summary>
    private Block RentIdle(long bytes) {
        using OperationStep? starting = OperationMeter.StepFor(DeviceWork.Start);
        const int ManyWaiting = 256;
        long size = SizeFor(bytes);
        if (free.TryGetValue(size, out Pool? pool)) {
            bool found = pool.TryTakeIdle(Volatile.Read(ref finished), out nint known, out int waiting);
            if (!found && waiting >= ManyWaiting) {
                // Rather wait once than reserve more and more.
                lock (gate) {
                    WaitForAll();
                }
                found = pool.TryTakeIdle(Volatile.Read(ref finished), out known, out _);
            }
            if (found) {
                Interlocked.Add(ref inUse, size);
                return new Block(this, known, size);
            }
        }
        return Reserve(size, isForUpload: true);
    }

    private static long SizeFor(long bytes) {
        long size = Math.Max(4096, bytes + 64);                          // sub-groups read up to 16 numbers at once
        long step = Math.Max(4096, 1L << (60 - (int) long.LeadingZeroCount(size)));
        return (size + step - 1) / step * step;                          // few different sizes, so blocks can be used again
    }

    private Block Reserve(long size, bool isForUpload = false) {
        if (Interlocked.Read(ref inUse) + size > collectAt) {
            // The garbage collector does not see device memory, so it needs a hint.
            GC.Collect();
            GC.WaitForPendingFinalizers();
            collectAt = Math.Max(1L << 30, 2 * Interlocked.Read(ref inUse));
            if (free.TryGetValue(size, out Pool? pool) && (isForUpload ? pool.TryTakeIdle(Volatile.Read(ref finished), out nint known, out _) : pool.TryTake(out known))) {
                Interlocked.Add(ref inUse, size);
                return new Block(this, known, size);
            }
        }
        const ulong ReadWrite = 1, HostMemory = 16;
        int error;
        nint handle = Native.clCreateBuffer(context, ReadWrite | HostMemory, (nuint) size, null, &error);
        if (error is not 0) {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            ReleaseFree();
            handle = Native.clCreateBuffer(context, ReadWrite | HostMemory, (nuint) size, null, &error);
        }
        Check(error, $"reserve {size / 1048576} MB");
        Interlocked.Add(ref inUse, size);
        return new Block(this, handle, size);
    }

    private void Return(nint handle, long size) {
        Interlocked.Add(ref inUse, -size);
        free.GetOrAdd(size, _ => new Pool()).Add(handle, Volatile.Read(ref started));       // whoever used it has been started by now
    }

    private void ReleaseFree() {
        foreach (Pool pool in free.Values) {
            while (pool.TryTake(out nint handle)) {
                _ = Native.clReleaseMemObject(handle);
            }
        }
    }

    internal override DeviceArray Upload(float[] values) => Upload(MemoryMarshal.AsBytes<float>(values));

    internal override DeviceArray Upload(byte[] values) => Upload((ReadOnlySpan<byte>) values);

    private Block Upload(int[] values) => Upload(MemoryMarshal.AsBytes<int>(values));

    /// <summary>Copies to memory that no kernel uses, through a queue of its own. So nothing has to wait for the kernels that are still running.</summary>
    private Block Upload(ReadOnlySpan<byte> values) {
        Block block = RentIdle(values.Length + 256L);                    // kernels for packed weights read a little past the end
        if (values.Length is 0) {
            return block;
        }
        if (OperationMeter.Current is OperationMeter meter) {
            meter.CurrentCosts().BytesToDevice += values.Length;
        }
        using OperationStep? copying = OperationMeter.StepFor(DeviceWork.Copy);
        fixed (byte* source = values) {
            Copy(uploads, block, (nint) source, values.Length, isUpload: true);
        }
        Check(Native.clFinish(uploads), "copy numbers");
        GC.KeepAlive(block);
        return block;
    }

    private void Download(Block block, float[] values) {
        if (values.Length is 0) {
            return;
        }
        lock (gate) {
            if (OperationMeter.Current is OperationMeter meter) {
                // The copy would wait for all earlier work anyway. Waiting before it only separates the two times.
                using OperationStep? waiting = OperationMeter.StepFor(DeviceWork.Wait);
                WaitForAll();
                meter.CurrentCosts().BytesFromDevice += 4L * values.Length;
            }
            using OperationStep? copying = OperationMeter.StepFor(DeviceWork.Copy);
            fixed (float* target = values) {
                Copy(queue, block, (nint) target, 4L * values.Length, isUpload: false);
            }
            Volatile.Write(ref finished, started);                       // the copy came after all of them
        }
        GC.KeepAlive(block);
    }

    private static void Copy(nint queue, Block block, nint host, long bytes, bool isUpload) {
        const ulong ForReading = 1, ForWriting = 4;
        const int Piece = 4096;
        int error;
        void* mapped = Native.clEnqueueMapBuffer(queue, block.Handle, 1, isUpload ? ForWriting : ForReading, 0, (nuint) bytes, 0, null, null, &error);
        Check(error, "copy numbers");
        nint address = (nint) mapped;
        Kernels.Split((int) ((bytes + Piece - 1) / Piece), bytes / 16, (start, end) => {
            long first = (long) start * Piece, count = Math.Min((long) end * Piece, bytes) - first;
            byte* remote = (byte*) address + first, own = (byte*) host + first;
            System.Buffer.MemoryCopy(isUpload ? own : remote, isUpload ? remote : own, count, count);
        });
        Check(Native.clEnqueueUnmapMemObject(queue, block.Handle, mapped, 0, null, null), "copy numbers");
    }

    private Block On(Storage storage) => (Block) storage.On(this);

    // Kernels

    private nint Kernel(string name, string options) {
        if (kernels.TryGetValue((name, options), out nint kernel)) {
            return kernel;
        }
        int error;
        using OperationStep? step = OperationMeter.StepFor(DeviceWork.Compile);
        if (!programs.TryGetValue(options, out nint program)) {
            byte[] text = Encoding.UTF8.GetBytes(source);
            fixed (byte* start = text) {
                byte* first = start;
                nuint length = (nuint) text.Length;
                program = Native.clCreateProgramWithSource(context, 1, &first, &length, &error);
            }
            Check(error, "read the kernels");
            nint own = device;
            string all = $"-cl-mad-enable {(hasSubgroups ? "-DSUBGROUPS" : "")} {options}";
            byte[] arguments = [.. Encoding.UTF8.GetBytes(all), 0];
            fixed (byte* start = arguments) {
                error = Native.clBuildProgram(program, 1, &own, start, 0, 0);
            }
            if (error is not 0) {
                const uint Log = 0x1183;
                nuint length = 0;
                _ = Native.clGetProgramBuildInfo(program, device, Log, 0, null, &length);
                byte[] log = new byte[length];
                fixed (byte* target = log) {
                    _ = Native.clGetProgramBuildInfo(program, device, Log, length, target, null);
                }
                throw new InvalidOperationException($"The graphics driver could not compile the kernels ({all}):\n{Encoding.UTF8.GetString(log)}");
            }
            programs[options] = program;
        }
        byte[] ending = [.. Encoding.UTF8.GetBytes(name), 0];
        fixed (byte* start = ending) {
            kernel = Native.clCreateKernel(program, start, &error);
        }
        Check(error, $"find the kernel {name}");
        return kernels[(name, options)] = kernel;
    }

    /// <summary>Starts a kernel. The numbers of the size are work items, fastest first.</summary>
    private void Run(string name, string options, (long, long, long) size, bool grouped, params ReadOnlySpan<object> arguments) => Run(name, options, size, grouped ? (16, 1, 1) : default((int, int, int)?), arguments);

    /// <summary>The same with a size for the groups of work items that run together, or null to let the driver choose. Its choice can be bad for kernels that read across rows.</summary>
    private void Run(string name, string options, (long, long, long) size, (int, int, int)? group, params ReadOnlySpan<object> arguments) {
        OperationMeter? meter = OperationMeter.Current;
        using OperationStep? step = OperationMeter.StepFor(DeviceWork.Start);
        if (meter is not null) {
            Join(meter);
        }
        lock (gate) {
            nint kernel = Kernel(name, options);
            for (int i = 0; i < arguments.Length; i++) {
                int error;
                switch (arguments[i]) {
                    case Block block: {
                        nint handle = block.Handle;
                        error = Native.clSetKernelArg(kernel, (uint) i, (nuint) sizeof(nint), &handle);
                        break;
                    }
                    case float number:
                        error = Native.clSetKernelArg(kernel, (uint) i, 4, &number);
                        break;
                    default: {
                        int number = (int) arguments[i];
                        error = Native.clSetKernelArg(kernel, (uint) i, 4, &number);
                        break;
                    }
                }
                Check(error, $"pass values to {name}");
            }
            nuint* global = stackalloc nuint[] { (nuint) size.Item1, (nuint) size.Item2, (nuint) size.Item3 }, local = stackalloc nuint[] { (nuint) (group?.Item1 ?? 1), (nuint) (group?.Item2 ?? 1), (nuint) (group?.Item3 ?? 1) };
            nint done = 0;
            Volatile.Write(ref started, started + 1);
            Check(Native.clEnqueueNDRangeKernel(queue, kernel, 3, null, global, group is null ? null : local, 0, null, meter is null ? null : &done), $"run {name}");
            _ = Native.clFlush(queue);
            if (meter is not null) {
                measured.Enqueue((done, name, meter.CurrentCosts(), meter));
                CollectTimes();                                  // a long training would pile them up otherwise
            }
        }
        foreach (object argument in arguments) {
            GC.KeepAlive(argument);                              // the driver keeps the memory until the kernel is done, and later kernels run after it
        }
    }

    private bool Fits(params ReadOnlySpan<long> numbers) {
        foreach (long count in numbers) {
            if (count is 0 || count > int.MaxValue / 2 || 4 * count + 4096 > largestBuffer) {
                return false;
            }
        }
        return true;
    }

    // Convolution

    /// <summary>How a convolution is cut into work for sub-groups, or null if 16 neighbouring inputs are too few for the kernel.</summary>
    private readonly record struct Plan(WindowShape Shape, int Positions, int ChannelsTogether, int FrameHeight, int FrameWidth, string Options) {
        public int Wide => (Shape.OutputWidth + Positions - 1) / Positions * Positions;
        public int Blocks => (Shape.Filters + 15) / 16;

        public static Plan? Of(WindowShape shape) {
            int stride = shape.Stride.Width, dilation = shape.Dilation.Width, span = dilation * (shape.KernelWidth - 1);
            int positions = span > 15 ? 0 : Math.Min(8, (15 - span) / stride + 1), together = Math.Clamp(12 / shape.KernelWidth, 1, 8);
            if (!shape.IsEven || positions is 0 || shape.Groups is not 1 || shape.OutputHeight is 0 || shape.OutputWidth is 0 || shape.Terms is 0) {
                return null;
            }
            int groups = (shape.OutputWidth + positions - 1) / positions;
            return new Plan(shape, positions, together, (shape.OutputHeight - 1) * stride + dilation * (shape.KernelHeight - 1) + 1, (groups - 1) * positions * stride + 16,
                            $"-DKH={shape.KernelHeight} -DKW={shape.KernelWidth} -DSTRIDE={stride} -DDILATION={dilation} -DPOSITIONS={positions} -DCHANNELS={together}");
        }
    }

    private Block Framed(Storage images, int batch, Plan plan) {
        WindowShape shape = plan.Shape;
        Block framed = Rent((long) batch * shape.Channels * plan.FrameHeight * plan.FrameWidth);
        Run("frame", "", (plan.FrameWidth, plan.FrameHeight, batch * shape.Channels), false, On(images), framed, shape.Height, shape.Width, shape.Top, shape.Left, shape.Spacing.Width);
        return framed;
    }

    /// <summary>One filter per channel, forwards or for one of the two gradients.</summary>
    private Block? ConvolveChannels(string kernel, Storage first, Storage second, int batch, WindowShape shape, long outputLength, (long, long, long) size) {
        if (shape.Groups != shape.Channels || shape.Channels != shape.Filters || !shape.IsEven || shape.Spacing != 1 || !Fits(outputLength)) {
            return null;
        }
        if (hasSubgroups && shape.Stride.Width <= 2 && shape.Dilation.Width * (shape.KernelWidth - 1) < 16 && shape.KernelHeight * shape.KernelWidth <= 25
            && ConvolveChannelsTogether(kernel, first, second, batch, shape, outputLength) is Block together) {
            return together;
        }
        Block output = Rent(outputLength);
        Run(kernel, $"-DKH={shape.KernelHeight} -DKW={shape.KernelWidth} -DSTRIDE={shape.Stride.Width} -DDILATION={shape.Dilation.Width} -DPOSITIONS=1 -DCHANNELS=1", size, false,
            On(first), On(second), output, shape.Channels, shape.Height, shape.Width, shape.OutputHeight, shape.OutputWidth, shape.Top, shape.Left, batch);
        return output;
    }

    /// <summary>The same for 16 neighbours at once.</summary>
    private Block? ConvolveChannelsTogether(string kernel, Storage first, Storage second, int batch, WindowShape shape, long outputLength) {
        int planes = batch * shape.Channels;
        bool isWeightGradient = kernel is "channel_weight_gradient", isInputGradient = kernel is "channel_input_gradient";
        if (isInputGradient) {
            // A convolution with mirrored filters over the gradient, with zeros between its values if the stride is above 1.
            shape = shape with {
                Height = shape.OutputHeight, Width = shape.OutputWidth, OutputHeight = shape.Height, OutputWidth = shape.Width,
                Top = shape.Dilation.Height * (shape.KernelHeight - 1) - shape.Top, Left = shape.Dilation.Width * (shape.KernelWidth - 1) - shape.Left, Stride = 1, Spacing = shape.Stride
            };
        }
        int stride = shape.Stride.Width, dilation = shape.Dilation.Width, wide = (shape.OutputWidth + 15) / 16 * 16;
        int frameHeight = (shape.OutputHeight - 1) * stride + dilation * (shape.KernelHeight - 1) + 1, frameWidth = wide * stride + 16;
        if (shape.OutputHeight is 0 || shape.OutputWidth is 0 || !Fits((long) planes * frameHeight * frameWidth, (long) planes * shape.OutputHeight * wide)) {
            return null;
        }
        string options = $"-DKH={shape.KernelHeight} -DKW={shape.KernelWidth} -DSTRIDE={stride} -DDILATION={dilation} -DPOSITIONS=1 -DCHANNELS=1{(isInputGradient ? " -DMIRRORED" : "")}";
        Block framed = Rent((long) planes * frameHeight * frameWidth);
        Run("frame", "", (frameWidth, frameHeight, planes), false, On(first), framed, shape.Height, shape.Width, shape.Top, shape.Left, shape.Spacing.Width);
        if (!isWeightGradient) {
            Block output = Rent(outputLength);
            Run("channel_convolve_wide", options, (wide, shape.OutputHeight, planes), true, framed, On(second), output, shape.Channels, frameHeight, frameWidth, shape.OutputHeight, shape.OutputWidth);
            return output;
        }
        int terms = shape.KernelHeight * shape.KernelWidth, parts = Math.Clamp((EnoughTasks + planes - 1) / planes, 1, Math.Min(shape.OutputHeight, 8));
        Block gradient = Framed(second, false, planes, shape.OutputHeight, shape.OutputWidth, shape.OutputHeight, wide), sums = Rent((long) parts * planes * terms);
        Run("channel_weight_gradient_wide", options, (16, planes, parts), true, framed, gradient, sums, frameHeight, frameWidth, shape.OutputHeight, wide);
        if (parts is 1) {
            return sums;
        }
        Block total = Rent(outputLength);
        Run("sum_middle", "", (outputLength, 1, 1), false, sums, total, parts, (int) outputLength);
        return total;
    }

    /// <summary>A group of channels lies in memory like an image of its own, so a convolution in groups is one of more and smaller images.</summary>
    private static (int Batch, WindowShape Shape) ByGroup(int batch, WindowShape shape)
        => (batch * shape.Groups, shape with { Channels = shape.Channels / shape.Groups, Filters = shape.Filters / shape.Groups, Groups = 1 });

    private static bool HasOneFilterPerChannel(WindowShape shape) => shape.Groups > 1 && shape.Groups == shape.Channels && shape.Channels == shape.Filters;

    private DeviceArray? Convolve(Storage images, Storage weights, int batch, WindowShape shape, bool mirrored) {
        int groups = shape.Groups;
        (batch, shape) = ByGroup(batch, shape);
        if (!hasSubgroups || Plan.Of(shape) is not Plan plan || !Fits((long) batch * shape.Channels * plan.FrameHeight * plan.FrameWidth, (long) batch * shape.Filters * shape.OutputHeight * shape.OutputWidth)) {
            return null;
        }
        int terms = shape.KernelHeight * shape.KernelWidth;
        Block framed = Framed(images, batch, plan), arranged = Rent((long) groups * plan.Blocks * 16 * shape.Channels * terms), output = Rent((long) batch * shape.Filters * shape.OutputHeight * shape.OutputWidth);
        Run("arrange", "", (16, terms, (long) groups * plan.Blocks * shape.Channels), false, On(weights), arranged, shape.Filters, shape.Channels, terms, mirrored ? 1 : 0);
        Run("convolve", plan.Options, (16 * plan.Blocks, plan.Wide / plan.Positions, batch * shape.OutputHeight), true,
            framed, arranged, output, shape.Channels, plan.FrameHeight, plan.FrameWidth, shape.Filters, shape.OutputHeight, shape.OutputWidth, groups);
        return output;
    }

    internal override DeviceArray? Convolve(Storage images, Storage weights, int batch, WindowShape shape) => HasOneFilterPerChannel(shape)
        ? ConvolveChannels("channel_convolve", images, weights, batch, shape, (long) batch * shape.Filters * shape.OutputHeight * shape.OutputWidth, (shape.OutputWidth, shape.OutputHeight, batch * shape.Channels))
        : Convolve(images, weights, batch, shape, mirrored: false);

    internal override DeviceArray? ConvolveInputGradient(Storage gradient, Storage weights, int batch, WindowShape shape)
        => HasOneFilterPerChannel(shape)
        ? ConvolveChannels("channel_input_gradient", gradient, weights, batch, shape, (long) batch * shape.Channels * shape.Height * shape.Width, (shape.Width, shape.Height, batch * shape.Channels))
        // Uneven windows stay on the processor.
        : shape.Spacing != 1 || !shape.IsEven ? null : Convolve(gradient, weights, batch, shape with {
            Channels = shape.Filters, Height = shape.OutputHeight, Width = shape.OutputWidth, Filters = shape.Channels, OutputHeight = shape.Height, OutputWidth = shape.Width,
            Top = shape.Dilation.Height * (shape.KernelHeight - 1) - shape.Top, Left = shape.Dilation.Width * (shape.KernelWidth - 1) - shape.Left, Stride = 1, Spacing = shape.Stride
        }, mirrored: true);

    internal override DeviceArray? ConvolveWeightGradient(Storage images, Storage gradient, int batch, WindowShape shape) {
        if (HasOneFilterPerChannel(shape)) {
            int terms = shape.KernelHeight * shape.KernelWidth, count = shape.Channels * terms;
            // One sum per image first, which gives every thread of the chip something to do.
            if (ConvolveChannels("channel_weight_gradient", images, gradient, batch, shape, (long) batch * count, (terms, shape.Channels, batch)) is not Block each) {
                return null;
            }
            Block all = Rent(count);
            Run("sum_middle", "", (count, 1, 1), false, each, all, batch, count);
            return all;
        }
        int groups = shape.Groups, photos = batch;
        (batch, shape) = ByGroup(batch, shape);
        if (!hasSubgroups || shape.Spacing != 1 || Plan.Of(shape) is not Plan plan || !Fits((long) batch * shape.Channels * plan.FrameHeight * plan.FrameWidth, (long) batch * plan.Blocks * 16 * shape.OutputHeight * plan.Wide)) {
            return null;
        }
        // Small layers have few sums to compute, so the images are shared between several tasks.
        int columns = (shape.Channels + plan.ChannelsTogether - 1) / plan.ChannelsTogether * shape.KernelHeight, tasks = plan.Blocks * columns, parts = groups > 1 ? batch : Math.Clamp((EnoughTasks + tasks - 1) / tasks, 1, batch);
        int weights = plan.Blocks * 16 * shape.Channels * shape.KernelHeight * shape.KernelWidth;
        if (!Fits((long) parts * weights)) {
            return null;
        }
        Block framed = Framed(images, batch, plan), interleaved = Rent((long) batch * plan.Blocks * 16 * shape.OutputHeight * plan.Wide), sums = Rent((long) parts * weights);
        Run("interleave", "", (16, plan.Wide, (long) batch * plan.Blocks * shape.OutputHeight), false, On(gradient), interleaved, shape.Filters, shape.OutputHeight, shape.OutputWidth);
        Run("compare", plan.Options, (16 * plan.Blocks, columns, parts), true, framed, interleaved, sums, shape.Channels, plan.FrameHeight, plan.FrameWidth, plan.Blocks, shape.OutputHeight, plan.Wide, batch);
        if (parts is 1) {
            return sums;                                         // unused filters of the last block lie behind the real ones
        }
        Block total = Rent((long) groups * weights);
        Run("sum_middle", "", ((long) groups * weights, 1, 1), false, sums, total, parts / groups, groups * weights);
        if (groups is 1 || shape.Filters % 16 is 0) {
            return total;
        }
        int used = shape.Filters * shape.Terms;
        Block close = Rent((long) groups * used);
        Run("copy_blocks", "", (used, groups, 1), false, total, close, 0, weights, 0, used);
        return close;
    }

    internal override DeviceArray? MatMul(Storage left, bool isLeftTurned, Storage right, bool isRightTurned, int batch, int rows, int inner, int columns) {
        if (batch is 1 && rows is 1 && isRightTurned && columns > 16) {
            // With a single row it is the same to multiply the other way round, and the large matrix is used as it is stored. Writing text does this for every token.
            (left, isLeftTurned, right, isRightTurned, rows, columns) = (right, false, left, !isLeftTurned, columns, 1);
        }
        int wideInner = (inner + 15) / 16 * 16, wideColumns = (columns + 15) / 16 * 16, tallRows = (rows + 7) / 8 * 8;
        int lefts = left.Length == (long) rows * inner ? 1 : batch, rights = right.Length == (long) inner * columns ? 1 : batch;
        if (batch > 1 && lefts is 1 && rights is 1) {
            throw new ArgumentException("All of these products would be the same.", nameof(batch));
        }
        if (!hasSubgroups || left.Length != (long) lefts * rows * inner || right.Length != (long) rights * inner * columns
            || !Fits((long) lefts * tallRows * wideInner, (long) rights * wideInner * wideColumns, (long) batch * rows * columns)) {
            return null;
        }
        Block first = Framed(left, isLeftTurned, lefts, rows, inner, tallRows, wideInner), second = Framed(right, isRightTurned, rights, inner, columns, wideInner, wideColumns), output = Rent((long) batch * rows * columns);
        Run("multiply", "", (wideColumns, tallRows / 8, batch), true, first, second, output, wideInner, wideColumns, rows, columns, lefts > 1 ? 1 : 0, rights > 1 ? 1 : 0);
        return output;
    }

    /// <summary>Matrices with zeros at the ends, so that their sizes divide evenly.</summary>
    private Block Framed(Storage matrices, bool isTurned, int count, int height, int width, int tall, int wide) {
        if (!isTurned && height == tall && width == wide) {
            return On(matrices);
        }
        Block framed = Rent((long) count * tall * wide);
        if (isTurned) {
            Run("frame_turned", "", (wide, tall, count), (16, 8, 1), On(matrices), framed, height, width);
        } else {
            Run("frame", "", (wide, tall, count), false, On(matrices), framed, height, width, 0, 0, 1);
        }
        return framed;
    }

    internal override DeviceArray? MultiplyPacked(Storage values, PackedCodes weights, int rows, bool isBack) {
        int from = isBack ? weights.Outputs : weights.Inputs, to = isBack ? weights.Inputs : weights.Outputs;
        int wide = (from + 15) / 16 * 16, tall = (rows + 7) / 8 * 8, steps = (weights.Inputs + 3) / 4, scaleSteps = weights.Block / 4, scaleBlocks = (weights.Inputs + weights.Block - 1) / weights.Block;
        if (!hasSubgroups || !Fits((long) tall * wide, (long) rows * to)) {
            return null;
        }
        Block framed = Framed(values, false, 1, rows, from, tall, wide), output = Rent((long) rows * to);
        Run(isBack ? "multiply_packed_back" : "multiply_packed", $"-DBITS={weights.Bits}", (isBack ? 16L * steps : (to + 15) / 16 * 16, tall / 8, 1), true,
            framed, (Block) weights.On(this), On(weights.Scales), On(weights.Table), output, wide, steps, rows, to, scaleSteps, scaleBlocks);
        return output;
    }

    // Element-wise work

    /// <summary>The formula of an operation in OpenCL C, without spaces.</summary>
    private static string Formula(PairOperation operation) => operation switch {
        PairOperation.Add => "a+b", PairOperation.Subtract => "a-b", PairOperation.Multiply => "a*b", PairOperation.Divide => "a/b", PairOperation.Left => "a", PairOperation.Maximum => "(a>=b?a:b)",
        PairOperation.Minimum => "(a<=b?a:b)", PairOperation.Greater => "(a>b?1.0f:0.0f)", PairOperation.GreaterOrEqual => "(a>=b?1.0f:0.0f)", PairOperation.Equal => "(a==b?1.0f:0.0f)",
        PairOperation.Root => "sqrt(a)", PairOperation.RootSlope => "(a==0?0.0f:0.5f/a)", PairOperation.Exponential => "exp(a)", PairOperation.ExponentialMinusOne => "expm1(a)", PairOperation.Logarithm => "log(a)",
        PairOperation.LogarithmOfOnePlus => "log1p(a)", PairOperation.Sigmoid => "(1.0f/(1.0f+exp(-a)))", PairOperation.Softplus => "(fmax(a,0.0f)+log1p(exp(-fabs(a))))", PairOperation.HyperbolicTangent => "tanh(a)",
        PairOperation.ErrorFunction => "erf(a)", PairOperation.Absolute => "fabs(a)", PairOperation.Sign => "(a>0?1.0f:a<0?-1.0f:0.0f)", PairOperation.Sine => "sin(a)", PairOperation.Cosine => "cos(a)",
        PairOperation.Tangent => "tan(a)", PairOperation.Angle => "atan2(a,b)", PairOperation.Power => "pow(a,b)", PairOperation.PowerSlope => "((a==0&&b<1)?0.0f:b*pow(a,b-1))",
        PairOperation.Floor => "floor(a)", PairOperation.Ceiling => "ceil(a)", PairOperation.Round => "rint(a)", PairOperation.IsNotANumber => "(isnan(a)?1.0f:0.0f)",
        _ => throw new ArgumentOutOfRangeException(nameof(operation), operation, "There is no formula for this operation.")
    };

    internal override DeviceArray? Pair(PairOperation operation, Storage a, Storage b, int[] sizes, int[] aStrides, int[] bStrides) {
        const int Most = 6;
        if (sizes.Length > Most) {
            return null;
        }
        int dimensions = sizes.Length > 4 ? Most : 4, missing = dimensions - sizes.Length;
        int[] size = [.. Enumerable.Repeat(1, missing), .. sizes], first = [.. new int[missing], .. aStrides], second = [.. new int[missing], .. bStrides];
        // A single number goes along with the kernel, which saves an upload.
        bool isSecondNumber = b is { Length: 1, IsOnlyOnDevice: false }, isFirstNumber = !isSecondNumber && a is { Length: 1, IsOnlyOnDevice: false };
        string options = $"-DPAIR={Formula(operation)}{(isFirstNumber ? " -DFIRST_NUMBER" : "")}{(isSecondNumber ? " -DSECOND_NUMBER" : "")}";
        Block output = Rent(sizes.Aggregate(1L, (product, length) => product * length));
        List<object> arguments = [isFirstNumber ? a.Values[0] : On(a), isSecondNumber ? b.Values[0] : On(b), output, .. first.Cast<object>(), .. second.Cast<object>(), .. size[1..^2].Cast<object>()];
        if (dimensions is 4) {
            Run("pair", options, (size[3], size[2], (long) size[1] * size[0]), false, CollectionsMarshal.AsSpan(arguments));
        } else {
            Run("pair_deep", options, (size[5], size[4], (long) size[0] * size[1] * size[2] * size[3]), false, CollectionsMarshal.AsSpan(arguments));
        }
        return output;
    }

    internal override DeviceArray? Choose(Storage condition, Storage a, Storage b, int[] sizes, int[] conditionStrides, int[] aStrides, int[] bStrides) {
        if (sizes.Length > 4) {
            return null;
        }
        int missing = 4 - sizes.Length;
        int[] size = [.. Enumerable.Repeat(1, missing), .. sizes];
        Block output = Rent(sizes.Aggregate(1L, (product, length) => product * length));
        List<object> arguments = [On(condition), On(a), On(b), output];
        foreach (int[] strides in (int[][]) [conditionStrides, aStrides, bStrides]) {
            arguments.AddRange([.. Enumerable.Repeat<object>(0, missing), .. strides.Cast<object>()]);
        }
        arguments.Add(size[1]);
        Run("choose", "", (size[3], size[2], (long) size[1] * size[0]), false, CollectionsMarshal.AsSpan(arguments));
        return output;
    }

    internal override DeviceArray? Clamp(Storage values, float low, float high) {
        Block output = Rent(values.Length);
        Run("limit", "", (values.Length, 1, 1), false, On(values), output, low, high);
        return output;
    }

    internal override DeviceArray? KeepInside(Storage gradient, Storage values, float low, float high) {
        Block output = Rent(values.Length);
        Run("keep_inside", "", (values.Length, 1, 1), false, On(gradient), On(values), output, low, high);
        return output;
    }

    /// <inheritdoc/>
    internal override DeviceArray CopyBlocks(Storage source, int sourceStart, int sourceStep, DeviceArray? target, int targetLength, int targetStart, int targetStep, int blocks, int length) {
        Block output = (Block?) target ?? Rent(targetLength);
        Run("copy_blocks", "", (length, blocks, 1), false, On(source), output, sourceStart, sourceStep, targetStart, targetStep);
        return output;
    }

    /// <inheritdoc/>
    internal override (DeviceArray Weights, DeviceArray First, DeviceArray Second) AdamStep(Storage weights, Storage gradient, Storage? first, Storage? second, float scale1, float scale2, float rate, float beta1, float beta2, float epsilon, float decay) {
        // Without old averages, a factor of 0 makes the kernel ignore whatever it reads.
        Block own = On(weights), newWeights = Rent(weights.Length), newFirst = Rent(weights.Length), newSecond = Rent(weights.Length);
        Run("adam", "", (weights.Length, 1, 1), false, own, On(gradient), first is null ? own : On(first), second is null ? own : On(second), newWeights, newFirst, newSecond,
            first is null ? 0f : beta1, second is null ? 0f : beta2, 1 - beta1, 1 - beta2, scale1, scale2, rate, epsilon, decay);
        return (newWeights, newFirst, newSecond);
    }

    internal override (DeviceArray Weights, DeviceArray State) Update(UpdateKind kind, Storage weights, Storage gradient, Storage? state, float rate, float first, float second, float third) {
        Block own = On(weights), newWeights = Rent(weights.Length), newState = Rent(weights.Length);
        Run("update", "", (weights.Length, 1, 1), false, own, On(gradient), state is null ? own : On(state), newWeights, newState, (int) kind, state is null ? 1 : 0, rate, first, second, third);
        return (newWeights, newState);
    }

    internal override DeviceArray Zeros(int length) {
        Block target = Rent(length);
        Run("clear", "", (length, 1, 1), false, target);
        return target;
    }

    internal override void AddBlocks(Storage source, DeviceArray target, int targetStart, int targetStep, int blocks, int length)
        => Run("add_blocks", "", (length, blocks, 1), false, On(source), (Block) target, targetStart, targetStep);

    internal override DeviceArray Pick(Storage source, int[] index, int outer, int size, int inner) {
        Block output = Rent((long) outer * index.Length * inner);
        Run("pick", "", (inner, index.Length, outer), false, On(source), Upload(index), output, size);
        return output;
    }

    internal override void AddPicked(Storage gradient, DeviceArray target, int[] index, int outer, int size, int inner) {
        int[] places = [.. index], sources = [.. Enumerable.Range(0, index.Length)];
        Array.Sort(places, sources);
        List<int> starts = [], unique = [];
        for (int i = 0; i < places.Length; i++) {
            if (i is 0 || places[i] != places[i - 1]) {
                starts.Add(i);
                unique.Add(places[i]);
            }
        }
        starts.Add(places.Length);
        Run("add_picked", "", (inner, unique.Count, outer), false, On(gradient), (Block) target, Upload([.. unique]), Upload([.. starts]), Upload(sources), size, index.Length);
    }

    internal override (DeviceArray Values, DeviceArray Positions)? Extreme(Storage values, int outer, int size, int inner, bool isLargest) {
        if ((long) outer * inner < EnoughTasks) {
            return null;                                         // a few long searches are faster on the CPU
        }
        Block output = Rent((long) outer * inner), positions = Rent((long) outer * inner);
        Run("extreme", "", (inner, outer, 1), false, On(values), output, positions, size, isLargest ? 1 : 0);
        return (output, positions);
    }

    internal override DeviceArray ExtremeGradient(Storage gradient, DeviceArray positions, int outer, int size, int inner) {
        Block output = Rent((long) outer * size * inner);
        Run("extreme_gradient", "", (inner, size, outer), false, On(gradient), (Block) positions, output);
        return output;
    }

    internal override DeviceArray? SumMiddle(Storage values, int outer, int size, int inner) {
        if ((long) outer * inner < EnoughTasks && size > 64) {
            // Few long sums are added up in parts first, so that there is work for all threads of the chip.
            int length = Math.Max(16, (int) Math.Sqrt(size)), count = (size + length - 1) / length;
            Block parts = Rent((long) outer * count * inner), total = Rent((long) outer * inner);
            Run("sum_parts", "", (inner, count, outer), false, On(values), parts, size, inner, length);
            Run("sum_middle", "", (inner, outer, 1), false, parts, total, count, inner);
            return total;
        }
        Block output = Rent((long) outer * inner);
        Run("sum_middle", "", (inner, outer, 1), false, On(values), output, size, inner);
        return output;
    }

    // Norms and softmax: sums over parts of each row, then over the parts, and then the new numbers

    /// <summary>Starts a kernel that adds up parts of rows. For long rows, 16 work items share each part.</summary>
    private void RunParts(string name, int run, int rows, params ReadOnlySpan<object> arguments) {
        int parts = (run + PartLength - 1) / PartLength;
        bool isWide = hasSubgroups && run >= 128;
        Run(name, isWide ? "-DROWS -DWIDE" : "-DROWS", (isWide ? 16L * parts : parts, rows, 1), isWide, arguments);
    }

    private enum RowNumbers { Deviation, RootMeanSquare, Scores, LogarithmOfScores, Sums }

    /// <summary>Two numbers for each row.</summary>
    private Block JoinParts(Block parts, int rows, int size, RowNumbers kind, float extra = 0) {
        Block joined = Rent(2L * rows);
        Run("join_parts", "", (rows, 1, 1), false, parts, joined, (size + PartLength - 1) / PartLength, size, PartLength, (int) kind, extra);
        return joined;
    }

    private Block PartsOf(string kernel, Storage values, int rows, int size) {
        Block parts = Rent(2L * rows * ((size + PartLength - 1) / PartLength));
        RunParts(kernel, size, rows, On(values), parts, size, PartLength);
        return parts;
    }

    /// <summary>For each row, the sum of the gradient and the sum of its products with other numbers.</summary>
    private Block Products(Storage gradient, Storage others, int rows, int size, float factor) {
        Block parts = Rent(2L * rows * ((size + PartLength - 1) / PartLength));
        RunParts("channel_products", size, rows, On(others), On(gradient), Zero, parts, 1, size, PartLength);
        return JoinParts(parts, rows, size, RowNumbers.Sums, factor);
    }

    private Block Apply(string formula, Block first, Block second, Block table, Block others, int rows, int size) {
        Block output = Rent((long) rows * size);
        Run("apply_rows", $"-DAPPLY={formula}", (size, rows, 1), false, first, second, table, others, output);
        return output;
    }

    private Block Zero => zero ??= Upload(new int[1]);

    internal override (DeviceArray Values, DeviceArray Factors) NormalizeRows(Storage values, int rows, int size, bool isCentered, float epsilon) {
        Block own = On(values), factors = JoinParts(PartsOf("channel_parts", values, rows, size), rows, size, isCentered ? RowNumbers.Deviation : RowNumbers.RootMeanSquare, epsilon);
        return (Apply("(a-own.x)*own.y", own, own, factors, factors, rows, size), factors);
    }

    internal override DeviceArray NormalizeRowsGradient(Storage gradient, Storage output, DeviceArray factors, int rows, int size, bool isCentered) {
        Block means = Products(gradient, output, rows, size, 1f / size);
        return Apply(isCentered ? "(a-own.x-b*own.y)*other.y" : "(a-b*own.y)*other.y", On(gradient), On(output), means, (Block) factors, rows, size);
    }

    internal override DeviceArray Softmax(Storage values, int rows, int size, bool isLogarithm) {
        Block own = On(values), sums = JoinParts(PartsOf("score_parts", values, rows, size), rows, size, isLogarithm ? RowNumbers.LogarithmOfScores : RowNumbers.Scores);
        return Apply(isLogarithm ? "a-own.x-own.y" : "exp(a-own.x)*own.y", own, own, sums, sums, rows, size);
    }

    internal override DeviceArray SoftmaxGradient(Storage gradient, Storage output, int rows, int size, bool isLogarithm) {
        Block sums = Products(gradient, output, rows, size, 1);
        return Apply(isLogarithm ? "a-exp(b)*own.x" : "b*(a-own.y)", On(gradient), On(output), sums, sums, rows, size);
    }

    internal override (DeviceArray Values, DeviceArray Positions)? MaxPool(Storage images, int planes, WindowShape shape) {
        if (!shape.IsEven || shape.Dilation != 1 || shape.OutputHeight is 0 || shape.OutputWidth is 0) {
            return null;
        }
        long count = (long) planes * shape.OutputHeight * shape.OutputWidth;
        Block values = Rent(count), positions = Rent(count);
        Run("max_pool", "", (shape.OutputWidth, shape.OutputHeight, planes), false, On(images), values, positions, shape.Height, shape.Width, shape.Top, shape.Left, shape.Stride.Width, shape.KernelHeight, shape.KernelWidth);
        return (values, positions);
    }

    internal override DeviceArray? MaxPoolGradient(Storage gradient, DeviceArray positions, int planes, WindowShape shape) {
        Block output = Rent((long) planes * shape.Height * shape.Width);
        Run("max_pool_gradient", "", (shape.Width, shape.Height, planes), false, On(gradient), (Block) positions, output, shape.OutputHeight, shape.OutputWidth, shape.Top, shape.Left, shape.Stride.Width, shape.KernelHeight, shape.KernelWidth);
        return output;
    }

    internal override (DeviceArray Values, DeviceArray Means, DeviceArray Variances, DeviceArray Factors) NormalizeChannels(Storage values, Storage scale, Storage shift, float epsilon, int batch, int channels, int run) {
        Block own = On(values), factors = Rent(2L * channels), means = Rent(channels), variances = Rent(channels), output = Rent(values.Length);
        Run("join_channels", "", (channels, 1, 1), false, PartsOf("channel_parts", values, batch * channels, run), factors, means, variances, batch, channels, (run + PartLength - 1) / PartLength, run, PartLength, epsilon);
        Run("normalize_channels", "", (run, batch * channels, 1), false, own, factors, On(scale), On(shift), output, channels);
        return (output, means, variances, factors);
    }

    internal override (DeviceArray Scale, DeviceArray Shift) NormalizeChannelsProducts(Storage values, Storage gradient, DeviceArray factors, int batch, int channels, int run) {
        int count = (run + PartLength - 1) / PartLength;
        Block parts = Rent(2L * batch * channels * count), scale = Rent(channels), shift = Rent(channels);
        RunParts("channel_products", run, batch * channels, On(values), On(gradient), (Block) factors, parts, channels, run, PartLength);
        Run("join_channel_products", "", (channels, 1, 1), false, parts, (Block) factors, scale, shift, batch, channels, count);
        return (scale, shift);
    }

    internal override DeviceArray NormalizeChannelsGradient(Storage values, Storage gradient, Storage scale, DeviceArray factors, DeviceArray scaleGradient, DeviceArray shiftGradient, int batch, int channels, int run) {
        Block output = Rent(values.Length);
        Run("normalize_channels_gradient", "", (run, batch * channels, 1), false, On(values), On(gradient), (Block) factors, On(scale), (Block) scaleGradient, (Block) shiftGradient, output, channels, batch * run);
        return output;
    }
}

/// <summary>The functions of the OpenCL driver.</summary>
static unsafe class Native {
    const string Library = "OpenCL";

    [DllImport(Library)] public static extern int clGetPlatformIDs(uint count, nint* platforms, uint* found);
    [DllImport(Library)] public static extern int clGetDeviceIDs(nint platform, ulong type, uint count, nint* devices, uint* found);
    [DllImport(Library)] public static extern int clGetDeviceInfo(nint device, uint what, nuint size, void* value, nuint* used);
    [DllImport(Library)] public static extern nint clCreateContext(nint* properties, uint count, nint* devices, nint callback, nint user, int* error);
    [DllImport(Library)] public static extern nint clCreateCommandQueue(nint context, nint device, ulong properties, int* error);
    [DllImport(Library)] public static extern nint clCreateProgramWithSource(nint context, uint count, byte** texts, nuint* lengths, int* error);
    [DllImport(Library)] public static extern int clBuildProgram(nint program, uint count, nint* devices, byte* options, nint callback, nint user);
    [DllImport(Library)] public static extern int clGetProgramBuildInfo(nint program, nint device, uint what, nuint size, void* value, nuint* used);
    [DllImport(Library)] public static extern nint clCreateKernel(nint program, byte* name, int* error);
    [DllImport(Library)] public static extern nint clCreateBuffer(nint context, ulong flags, nuint size, void* host, int* error);
    [DllImport(Library)] public static extern void* clEnqueueMapBuffer(nint queue, nint buffer, uint blocking, ulong flags, nuint offset, nuint size, uint count, nint* waitFor, nint* done, int* error);
    [DllImport(Library)] public static extern int clEnqueueUnmapMemObject(nint queue, nint buffer, void* mapped, uint count, nint* waitFor, nint* done);
    [DllImport(Library)] public static extern int clSetKernelArg(nint kernel, uint index, nuint size, void* value);
    [DllImport(Library)] public static extern int clEnqueueNDRangeKernel(nint queue, nint kernel, uint dimensions, nuint* offset, nuint* global, nuint* local, uint count, nint* waitFor, nint* done);
    [DllImport(Library)] public static extern int clReleaseCommandQueue(nint queue);
    [DllImport(Library)] public static extern int clGetEventInfo(nint done, uint what, nuint size, void* value, nuint* used);
    [DllImport(Library)] public static extern int clGetEventProfilingInfo(nint done, uint what, nuint size, void* value, nuint* used);
    [DllImport(Library)] public static extern int clReleaseEvent(nint done);
    [DllImport(Library)] public static extern int clFinish(nint queue);
    [DllImport(Library)] public static extern int clFlush(nint queue);
    [DllImport(Library)] public static extern int clReleaseMemObject(nint buffer);
}
