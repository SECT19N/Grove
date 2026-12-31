using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Grove.Core;

namespace Grove.Backends.OpenCl;

/// <summary>Runs large tensor operations on a graphics chip through OpenCL, which is part of the graphics driver. Tested with Intel Iris Xe.</summary>
/// <remarks>Use it for CNNs on a computer with integrated graphics. No extra software is needed. More in the <see href="https://sect19n.github.io/Grove/guides/graphics-chip.html">guide</see>.</remarks>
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
    private readonly bool hasSubgroups;
    private readonly long largestBuffer;
    private readonly string source;
    private readonly Dictionary<string, nint> programs = [];
    private readonly Dictionary<(string, string), nint> kernels = [];
    private readonly ConcurrentDictionary<long, ConcurrentBag<nint>> free = new();
    private readonly Lock gate = new();
    private readonly Queue<(nint Event, string Kernel, OperationCosts Costs, OperationMeter Meter)> measured = new();
    private nint queue;
    private int reports;
    private long inUse;
    private long collectAt = 1L << 30;

    private OpenCl(nint device) {
        this.device = device;
        int error;
        nint own = device;
        context = Native.clCreateContext(null, 1, &own, 0, 0, &error);
        Check(error, "create a context");
        queue = plainQueue = Native.clCreateCommandQueue(context, device, 0, &error);
        Check(error, "create a queue");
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
            Check(Native.clFinish(queue), "finish");
        }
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

    /// <summary>A piece of device memory. It goes back to the pool once nothing refers to it.</summary>
    private sealed class Block(OpenCl owner, nint handle, long size) : DeviceArray {
        public nint Handle => handle;

        ~Block() => owner.Return(handle, size);

        public override float[] Read(int length) {
            float[] values = new float[length];
            owner.Transfer(this, values, write: false);
            return values;
        }
    }

    private Block Rent(long numbers) {
        using OperationStep? starting = OperationMeter.StepFor(DeviceWork.Start);
        long size = Math.Max(4096, 4 * numbers + 64);                    // sub-groups read up to 16 numbers at once
        long step = Math.Max(4096, 1L << (60 - (int) long.LeadingZeroCount(size)));
        size = (size + step - 1) / step * step;                          // few different sizes, so blocks can be used again
        if (free.TryGetValue(size, out ConcurrentBag<nint>? bag) && bag.TryTake(out nint known)) {
            Interlocked.Add(ref inUse, size);
            return new Block(this, known, size);
        }
        if (Interlocked.Read(ref inUse) + size > collectAt) {
            // The garbage collector does not see device memory, so it needs a hint.
            GC.Collect();
            GC.WaitForPendingFinalizers();
            collectAt = Math.Max(1L << 30, 2 * Interlocked.Read(ref inUse));
            if (free.TryGetValue(size, out bag) && bag.TryTake(out known)) {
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
        free.GetOrAdd(size, _ => []).Add(handle);
    }

    private void ReleaseFree() {
        foreach (ConcurrentBag<nint> bag in free.Values) {
            while (bag.TryTake(out nint handle)) {
                _ = Native.clReleaseMemObject(handle);
            }
        }
    }

    internal override DeviceArray Upload(float[] values) {
        Block block = Rent(values.Length);
        Transfer(block, values, write: true);
        return block;
    }

    private void Transfer(Block block, float[] values, bool write) {
        if (values.Length is 0) {
            return;
        }
        const ulong ForReading = 1, ForWriting = 4;
        OperationMeter? meter = OperationMeter.Current;
        lock (gate) {
            int error;
            nuint bytes = 4 * (nuint) values.Length;
            if (meter is not null) {
                // The copy would wait for all earlier work anyway. Waiting before it only separates the two times.
                using OperationStep? waiting = OperationMeter.StepFor(DeviceWork.Wait);
                Check(Native.clFinish(queue), "finish");
                OperationCosts costs = meter.CurrentCosts();
                (write ? ref costs.BytesToDevice : ref costs.BytesFromDevice) += (long) bytes;
            }
            using OperationStep? copying = OperationMeter.StepFor(DeviceWork.Copy);
            void* mapped = Native.clEnqueueMapBuffer(queue, block.Handle, 1, write ? ForWriting : ForReading, 0, bytes, 0, null, null, &error);
            Check(error, "copy numbers");
            nint address = (nint) mapped;
            Kernels.Split(values.Length, values.Length / 4, (start, end) => {
                Span<float> remote = new((float*) address + start, end - start);
                if (write) {
                    values.AsSpan(start, end - start).CopyTo(remote);
                } else {
                    remote.CopyTo(values.AsSpan(start));
                }
            });
            Check(Native.clEnqueueUnmapMemObject(queue, block.Handle, mapped, 0, null, null), "copy numbers");
        }
        GC.KeepAlive(block);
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
    private void Run(string name, string options, (long, long, long) size, bool grouped, params ReadOnlySpan<object> arguments) {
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
            nuint* global = stackalloc nuint[] { (nuint) size.Item1, (nuint) size.Item2, (nuint) size.Item3 }, local = stackalloc nuint[] { 16, 1, 1 };
            nint done = 0;
            Check(Native.clEnqueueNDRangeKernel(queue, kernel, 3, null, global, grouped ? local : null, 0, null, meter is null ? null : &done), $"run {name}");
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
        Block output = Rent(outputLength);
        Run(kernel, $"-DKH={shape.KernelHeight} -DKW={shape.KernelWidth} -DSTRIDE={shape.Stride.Width} -DDILATION={shape.Dilation.Width} -DPOSITIONS=1 -DCHANNELS=1", size, false,
            On(first), On(second), output, shape.Channels, shape.Height, shape.Width, shape.OutputHeight, shape.OutputWidth, shape.Top, shape.Left, batch);
        return output;
    }

    private DeviceArray? Convolve(Storage images, Storage weights, int batch, WindowShape shape, bool mirrored) {
        if (!hasSubgroups || Plan.Of(shape) is not Plan plan || !Fits((long) batch * shape.Channels * plan.FrameHeight * plan.FrameWidth, (long) batch * shape.Filters * shape.OutputHeight * shape.OutputWidth)) {
            return null;
        }
        int terms = shape.KernelHeight * shape.KernelWidth;
        Block framed = Framed(images, batch, plan), arranged = Rent((long) plan.Blocks * 16 * shape.Channels * terms), output = Rent((long) batch * shape.Filters * shape.OutputHeight * shape.OutputWidth);
        Run("arrange", "", (16, terms, plan.Blocks * shape.Channels), false, On(weights), arranged, shape.Filters, shape.Channels, terms, mirrored ? 1 : 0);
        Run("convolve", plan.Options, (16 * plan.Blocks, plan.Wide / plan.Positions, batch * shape.OutputHeight), true,
            framed, arranged, output, shape.Channels, plan.FrameHeight, plan.FrameWidth, shape.Filters, shape.OutputHeight, shape.OutputWidth);
        return output;
    }

    internal override DeviceArray? Convolve(Storage images, Storage weights, int batch, WindowShape shape) => shape.Groups > 1
        ? ConvolveChannels("channel_convolve", images, weights, batch, shape, (long) batch * shape.Filters * shape.OutputHeight * shape.OutputWidth, (shape.OutputWidth, shape.OutputHeight, batch * shape.Channels))
        : Convolve(images, weights, batch, shape, mirrored: false);

    internal override DeviceArray? ConvolveInputGradient(Storage gradient, Storage weights, int batch, WindowShape shape)
        => shape.Groups > 1
        ? ConvolveChannels("channel_input_gradient", gradient, weights, batch, shape, (long) batch * shape.Channels * shape.Height * shape.Width, (shape.Width, shape.Height, batch * shape.Channels))
        // Uneven windows stay on the processor.
        : shape.Spacing != 1 || !shape.IsEven ? null : Convolve(gradient, weights, batch, shape with {
            Channels = shape.Filters, Height = shape.OutputHeight, Width = shape.OutputWidth, Filters = shape.Channels, OutputHeight = shape.Height, OutputWidth = shape.Width,
            Top = shape.Dilation.Height * (shape.KernelHeight - 1) - shape.Top, Left = shape.Dilation.Width * (shape.KernelWidth - 1) - shape.Left, Stride = 1, Spacing = shape.Stride
        }, mirrored: true);

    internal override DeviceArray? ConvolveWeightGradient(Storage images, Storage gradient, int batch, WindowShape shape) {
        if (shape.Groups > 1) {
            int terms = shape.KernelHeight * shape.KernelWidth, count = shape.Channels * terms;
            // One sum per image first, which gives every thread of the chip something to do.
            if (ConvolveChannels("channel_weight_gradient", images, gradient, batch, shape, (long) batch * count, (terms, shape.Channels, batch)) is not Block each) {
                return null;
            }
            Block all = Rent(count);
            Run("sum_middle", "", (count, 1, 1), false, each, all, batch, count);
            return all;
        }
        if (!hasSubgroups || shape.Spacing != 1 || Plan.Of(shape) is not Plan plan || !Fits((long) batch * shape.Channels * plan.FrameHeight * plan.FrameWidth, (long) batch * plan.Blocks * 16 * shape.OutputHeight * plan.Wide)) {
            return null;
        }
        // Small layers have few sums to compute, so the images are shared between several tasks.
        int columns = (shape.Channels + plan.ChannelsTogether - 1) / plan.ChannelsTogether * shape.KernelHeight, tasks = plan.Blocks * columns, parts = Math.Clamp((EnoughTasks + tasks - 1) / tasks, 1, batch);
        int weights = plan.Blocks * 16 * shape.Channels * shape.KernelHeight * shape.KernelWidth;
        Block framed = Framed(images, batch, plan), interleaved = Rent((long) batch * plan.Blocks * 16 * shape.OutputHeight * plan.Wide), sums = Rent((long) parts * weights);
        Run("interleave", "", (16, plan.Wide, (long) batch * plan.Blocks * shape.OutputHeight), false, On(gradient), interleaved, shape.Filters, shape.OutputHeight, shape.OutputWidth);
        Run("compare", plan.Options, (16 * plan.Blocks, columns, parts), true, framed, interleaved, sums, shape.Channels, plan.FrameHeight, plan.FrameWidth, plan.Blocks, shape.OutputHeight, plan.Wide, batch);
        if (parts is 1) {
            return sums;                                         // unused filters of the last block lie behind the real ones
        }
        Block total = Rent(weights);
        Run("sum_middle", "", (weights, 1, 1), false, sums, total, parts, weights);
        return total;
    }

    internal override DeviceArray? MatMul(Storage left, Storage right, int rows, int inner, int columns) {
        int wideInner = (inner + 15) / 16 * 16, wideColumns = (columns + 15) / 16 * 16, tallRows = (rows + 7) / 8 * 8;
        if (!hasSubgroups || !Fits((long) tallRows * wideInner, (long) wideInner * wideColumns, (long) rows * columns)) {
            return null;
        }
        Block first = Framed(left, rows, inner, tallRows, wideInner), second = Framed(right, inner, columns, wideInner, wideColumns), output = Rent((long) rows * columns);
        Run("multiply", "", (wideColumns, tallRows / 8, 1), true, first, second, output, wideInner, wideColumns, rows, columns);
        return output;

        Block Framed(Storage matrix, int height, int width, int tall, int wide) {
            if (height == tall && width == wide) {
                return On(matrix);
            }
            Block framed = Rent((long) tall * wide);
            Run("frame", "", (wide, tall, 1), false, On(matrix), framed, height, width, 0, 0, 1);
            return framed;
        }
    }

    // Element-wise work

    internal override DeviceArray? Pair(PairOperation operation, Storage a, Storage b, int[] sizes, int[] aStrides, int[] bStrides) {
        if (sizes.Length > 4) {
            return null;
        }
        int missing = 4 - sizes.Length;
        int[] size = [.. Enumerable.Repeat(1, missing), .. sizes], first = [.. new int[missing], .. aStrides], second = [.. new int[missing], .. bStrides];
        string formula = operation switch {
            PairOperation.Add => "a+b", PairOperation.Subtract => "a-b", PairOperation.Multiply => "a*b", PairOperation.Divide => "a/b", PairOperation.Left => "a", PairOperation.Root => "sqrt(a)", PairOperation.Maximum => "(a>=b?a:b)",
            PairOperation.Minimum => "(a<=b?a:b)", PairOperation.Greater => "(a>b?1.0f:0.0f)", PairOperation.GreaterOrEqual => "(a>=b?1.0f:0.0f)", PairOperation.Exponential => "exp(a)",
            PairOperation.Sigmoid => "(1.0f/(1.0f+exp(-a)))", PairOperation.HyperbolicTangent => "tanh(a)", PairOperation.ErrorFunction => "erf(a)", _ => "(a==b?1.0f:0.0f)"
        };
        Block output = Rent(sizes.Aggregate(1L, (product, length) => product * length));
        Run("pair", $"-DPAIR={formula}", (size[3], size[2], (long) size[1] * size[0]), false, On(a), On(b), output, first[0], first[1], first[2], first[3], second[0], second[1], second[2], second[3], size[1]);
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

    internal override DeviceArray? SumMiddle(Storage values, int outer, int size, int inner) {
        if ((long) outer * inner < EnoughTasks) {
            // Few long sums are added up in parts first, so that there is work for all threads of the chip.
            const int Parts = 16;
            if (size % Parts is 0 && size > Parts * Parts && (long) outer * inner * Parts >= EnoughTasks) {
                Block parts = Rent((long) outer * Parts * inner), total = Rent((long) outer * inner);
                Run("sum_middle", "", (inner, outer * Parts, 1), false, On(values), parts, size / Parts, inner);
                Run("sum_middle", "", (inner, outer, 1), false, parts, total, Parts, inner);
                return total;
            }
            return null;                                         // a few long sums are faster and more exact on the CPU
        }
        Block output = Rent((long) outer * inner);
        Run("sum_middle", "", (inner, outer, 1), false, On(values), output, size, inner);
        return output;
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

    internal override (float[] Sums, int PartLength) ChannelSums(Storage values, Storage? gradient, float[] centers, int batch, int channels, int run) {
        int parts = (run + PartLength - 1) / PartLength, length = 2 * batch * channels * parts;
        Block output = Rent(length);
        if (gradient is null) {
            Run("channel_parts", "", (parts, batch * channels, 1), false, On(values), output, run, PartLength);
        } else {
            Run("channel_products", "", (parts, batch * channels, 1), false, On(values), On(gradient), Upload(centers), output, channels, run, PartLength);
        }
        return (output.Read(length), PartLength);
    }

    internal override DeviceArray Rescale(Storage values, Storage? gradient, float[] centers, float[] factors, float[] offsets, float[] slopes, int batch, int channels, int run) {
        float[] table = new float[4 * channels];
        for (int channel = 0; channel < channels; channel++) {
            table[4 * channel] = centers[channel];
            table[4 * channel + 1] = factors[channel];
            table[4 * channel + 2] = offsets[channel];
            table[4 * channel + 3] = slopes[channel];
        }
        Block output = Rent(values.Length);
        if (gradient is null) {
            Run("rescale", "", (run, batch * channels, 1), false, On(values), Upload(table), output, channels);
        } else {
            Run("rescale_gradient", "", (run, batch * channels, 1), false, On(values), On(gradient), Upload(table), output, channels);
        }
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
