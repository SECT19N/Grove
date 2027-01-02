using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Grove.Core;

/// <summary>A number for the height and one for the width.</summary>
/// <param name="Height">Number for the height.</param>
/// <param name="Width">Number for the width.</param>
readonly record struct PerSide(int Height, int Width) {
    /// <summary>The same number for both.</summary>
    public static implicit operator PerSide(int both) => new(both, both);

    /// <summary>A number for each.</summary>
    public static implicit operator PerSide((int Height, int Width) sides) => new(sides.Height, sides.Width);

    /// <summary>Whether both are the same.</summary>
    public bool IsEven => Height == Width;
}

/// <summary>Sizes of a two-dimensional sliding window computation.</summary>
/// <param name="Channels">Input channels.</param>
/// <param name="Height">Input height.</param>
/// <param name="Width">Input width.</param>
/// <param name="Filters">Output channels.</param>
/// <param name="OutputHeight">Output height.</param>
/// <param name="OutputWidth">Output width.</param>
/// <param name="KernelHeight">Rows of the kernel.</param>
/// <param name="KernelWidth">Columns of the kernel.</param>
/// <param name="Top">Zero rows above the input. Negative values cut rows off.</param>
/// <param name="Left">Zero columns left of the input. Negative values cut columns off.</param>
/// <param name="Stride">How far the window moves each step.</param>
/// <param name="Dilation">Distance between kernel elements.</param>
/// <param name="Spacing">Distance between input elements. Above 1 there are zeros in between, as in a transposed convolution.</param>
/// <param name="Groups">Number of channel groups that do not see each other.</param>
readonly record struct WindowShape(int Channels, int Height, int Width, int Filters, int OutputHeight, int OutputWidth, int KernelHeight, int KernelWidth,
                                   int Top, int Left, PerSide Stride, PerSide Dilation, PerSide Spacing, int Groups) {
    /// <summary>Whether the window moves alike in both directions.</summary>
    public bool IsEven => Stride.IsEven && Dilation.IsEven && Spacing.IsEven;

    /// <summary>Weights per filter.</summary>
    public int Terms => Channels / Groups * KernelHeight * KernelWidth;

    /// <summary>Rough number of vector steps for one image.</summary>
    public long Work => (long) Filters * OutputHeight * OutputWidth * Terms / 4;
}

/// <summary>Two-dimensional convolution loops. Results stay in registers while whole filters are added up, which is what makes them fast.</summary>
static class ConvolutionKernels {
    /// <summary>Weights handled before moving on, so the input rows stay in the cache.</summary>
    const int TermBlock = 256;

    /// <summary>Filters computed together.</summary>
    const int FilterBlock = 4;

    static int VectorSize => Vector<float>.Count;

    /// <summary>Slides filters over images.</summary>
    /// <param name="images">Values shaped [batch, channels, height, width].</param>
    /// <param name="weights">Values shaped [filters, channels / groups, kernel height, kernel width].</param>
    /// <param name="batch">Number of images.</param>
    /// <param name="shape">All other sizes.</param>
    /// <returns>Values shaped [batch, filters, output height, output width].</returns>
    public static float[] Forward(float[] images, float[] weights, int batch, WindowShape shape) {
        int imageSize = shape.Filters * shape.OutputHeight * shape.OutputWidth;
        float[] output = Arrays.Zeros(checked(batch * imageSize));
        if (output.Length is not 0 && shape.Terms is not 0) {
            Run(images, batch, shape, (image, _, layout, rows, block) => FilterRows(rows, layout, weights, shape, block, output, image * imageSize));
        }
        return output;
    }

    /// <summary>Gradient for the input of <see cref="Forward"/>, which is itself a convolution with mirrored filters. Also the forward pass of a transposed convolution.</summary>
    /// <param name="gradient">Values shaped like the output of the convolution.</param>
    /// <param name="weights">Weights of the convolution.</param>
    /// <param name="batch">Number of images.</param>
    /// <param name="shape">Sizes of the convolution.</param>
    /// <returns>Values shaped like the input of the convolution.</returns>
    public static float[] InputGradient(float[] gradient, float[] weights, int batch, WindowShape shape) {
        int filtersPerGroup = shape.Filters / shape.Groups, channelsPerGroup = shape.Channels / shape.Groups, kernelSize = shape.KernelHeight * shape.KernelWidth;
        float[] mirrored = new float[weights.Length];
        for (int filter = 0; filter < shape.Filters; filter++) {
            int group = filter / filtersPerGroup;
            for (int channel = 0; channel < channelsPerGroup; channel++) {
                int source = (filter * channelsPerGroup + channel) * kernelSize;
                int target = ((group * channelsPerGroup + channel) * filtersPerGroup + filter % filtersPerGroup) * kernelSize;
                for (int i = 0; i < kernelSize; i++) {
                    mirrored[target + kernelSize - 1 - i] = weights[source + i];
                }
            }
        }
        return Forward(gradient, mirrored, batch, shape with {
            Channels = shape.Filters, Height = shape.OutputHeight, Width = shape.OutputWidth,
            Filters = shape.Channels, OutputHeight = shape.Height, OutputWidth = shape.Width,
            Top = shape.Dilation.Height * (shape.KernelHeight - 1) - shape.Top, Left = shape.Dilation.Width * (shape.KernelWidth - 1) - shape.Left,
            Stride = 1, Spacing = shape.Stride
        });
    }

    /// <summary>Gradient for the weights of <see cref="Forward"/>.</summary>
    /// <param name="images">Input of the convolution.</param>
    /// <param name="gradient">Values shaped like its output.</param>
    /// <param name="batch">Number of images.</param>
    /// <param name="shape">Sizes of the convolution.</param>
    /// <returns>Values shaped like the weights.</returns>
    public static float[] WeightGradient(float[] images, float[] gradient, int batch, WindowShape shape) {
        int imageSize = shape.Filters * shape.OutputHeight * shape.OutputWidth, weightCount = shape.Filters * shape.Terms;
        float[] total = new float[weightCount];
        if (batch * imageSize is 0 || weightCount is 0) {
            return total;
        }
        // One sum per part, added up in a fixed order, so that the result never depends on thread timing.
        float[]?[] sums = new float[batch][];
        Run(images, batch, shape, (image, part, layout, rows, block) => {
            float[] sum = sums[part] ?? Interlocked.CompareExchange(ref sums[part], new float[weightCount], null) ?? sums[part]!;
            CompareRows(rows, layout, gradient, image * imageSize, shape, block, sum);
        });
        foreach (float[]? sum in sums) {
            if (sum is not null) {
                Kernels.AddInto(total, sum);
            }
        }
        return total;
    }

    /// <summary>Largest value in each window.</summary>
    /// <param name="images">Values shaped [batch * channels, height, width].</param>
    /// <param name="planes">Batch size times channels.</param>
    /// <param name="shape">Sizes of the windows. Channels and filters are not used.</param>
    /// <returns>The largest values, and where in the input each one was.</returns>
    public static (float[] Values, int[] Positions) MaxPool(float[] images, int planes, WindowShape shape) {
        int planeSize = shape.Height * shape.Width, outputSize = shape.OutputHeight * shape.OutputWidth, down = shape.Dilation.Height, right = shape.Dilation.Width;
        float[] values = new float[checked(planes * outputSize)];
        int[] positions = new int[values.Length];
        Kernels.Split(planes, (long) values.Length * shape.KernelHeight * shape.KernelWidth, (start, end) => {
            for (int plane = start; plane < end; plane++) {
                for (int y = 0; y < shape.OutputHeight; y++) {
                    int top = y * shape.Stride.Height - shape.Top, firstRow = Inside(top, down), lastRow = Math.Min(top + down * (shape.KernelHeight - 1) + 1, shape.Height);
                    for (int x = 0; x < shape.OutputWidth; x++) {
                        int left = x * shape.Stride.Width - shape.Left, firstColumn = Inside(left, right), lastColumn = Math.Min(left + right * (shape.KernelWidth - 1) + 1, shape.Width);
                        float best = float.NegativeInfinity;
                        int bestPosition = plane * planeSize + Math.Min(firstRow, shape.Height - 1) * shape.Width + Math.Min(firstColumn, shape.Width - 1);
                        for (int row = firstRow; row < lastRow; row += down) {
                            int rowStart = plane * planeSize + row * shape.Width;
                            for (int position = rowStart + firstColumn; position < rowStart + lastColumn; position += right) {
                                float value = images[position];
                                if (value > best || float.IsNaN(value)) {
                                    best = value;
                                    bestPosition = position;
                                }
                            }
                        }
                        values[plane * outputSize + y * shape.OutputWidth + x] = best;
                        positions[plane * outputSize + y * shape.OutputWidth + x] = bestPosition;
                    }
                }
            }
        });
        return (values, positions);

        // First place of a window that is not in front of the image.
        static int Inside(int start, int step) => start >= 0 ? start : start + (step - 1 - start) / step * step;
    }

    /// <summary>A few neighbouring filters of one group.</summary>
    readonly record struct Block(int Group, int First, int Count);

    /// <summary>Handles one block of filters on one image.</summary>
    delegate void BlockAction(int image, int part, Layout layout, float[] rows, Block block);

    /// <summary>Copies each image into rows that are easy to read, and runs all filter blocks on several threads.</summary>
    static void Run(float[] images, int batch, WindowShape shape, BlockAction action) {
        if (shape.Groups > 1 && shape.Groups == shape.Channels) {
            RunChannels(images, batch, shape, action);
            return;
        }
        Layout layout = new(shape);
        List<Block> blocks = [];
        int perGroup = shape.Filters / shape.Groups;
        for (int group = 0; group < shape.Groups; group++) {
            for (int first = 0; first < perGroup; first += FilterBlock) {
                blocks.Add(new Block(group, group * perGroup + first, Math.Min(FilterBlock, perGroup - first)));
            }
        }
        int threads = batch * shape.Work < 1 << 14 ? 1 : Environment.ProcessorCount;
        if (threads is 1 || batch >= threads) {
            int parts = Math.Min(threads, batch);
            Repeat(parts, part => {
                float[] rows = ArrayPool<float>.Shared.Rent(layout.Size);
                for (int image = (int) ((long) batch * part / parts); image < (int) ((long) batch * (part + 1) / parts); image++) {
                    layout.Fill(images, image, rows);
                    foreach (Block block in blocks) {
                        action(image, part, layout, rows, block);
                    }
                }
                ArrayPool<float>.Shared.Return(rows);
            });
            return;
        }
        // Few images: share the filters of each one between the threads.
        float[][] prepared = new float[batch][];
        Repeat(batch, image => {
            prepared[image] = ArrayPool<float>.Shared.Rent(layout.Size);
            layout.Fill(images, image, prepared[image]);
        });
        int shares = Math.Min(blocks.Count, (threads + batch - 1) / batch);
        Repeat(batch * shares, task => {
            int image = task / shares, share = task % shares;
            for (int i = blocks.Count * share / shares; i < blocks.Count * (share + 1) / shares; i++) {
                action(image, image, layout, prepared[image], blocks[i]);
            }
        });
        foreach (float[] rows in prepared) {
            ArrayPool<float>.Shared.Return(rows);
        }
    }

    /// <summary>The same for filters that see only one channel. Each channel is copied and used on its own, so it stays in the cache.</summary>
    static void RunChannels(float[] images, int batch, WindowShape shape, BlockAction action) {
        int perChannel = shape.Filters / shape.Channels, planes = batch * shape.Channels;
        Layout layout = new(shape with { Channels = 1, Groups = 1, Filters = perChannel });
        int parts = batch * shape.Work < 1 << 14 ? 1 : Math.Min(Environment.ProcessorCount, planes);
        Repeat(parts, part => {
            float[] rows = ArrayPool<float>.Shared.Rent(layout.Size);
            for (int plane = (int) ((long) planes * part / parts); plane < (int) ((long) planes * (part + 1) / parts); plane++) {
                layout.Fill(images, plane, rows);
                int image = plane / shape.Channels, channel = plane % shape.Channels;
                for (int first = 0; first < perChannel; first += FilterBlock) {
                    action(image, image, layout, rows, new Block(0, channel * perChannel + first, Math.Min(FilterBlock, perChannel - first)));
                }
            }
            ArrayPool<float>.Shared.Return(rows);
        });
    }

    static void Repeat(int count, Action<int> body) {
        if (count is 1) {
            body(0);
        } else {
            Parallel.For(0, count, body);
        }
    }

    /// <summary>Where the input value for each weight and output position is found. For one weight, the values for a whole output row are neighbours.</summary>
    /// <remarks>One padded copy of the image is enough, because moving to the next weight only shifts the start.
    /// With a stride of 2, each row holds first its even and then its odd columns, so that the values of a weight are neighbours again. Larger strides work the same way.</remarks>
    sealed class Layout {
        private readonly WindowShape shape;
        private readonly int partLength;
        private readonly int rowLength;
        private readonly int rowCount;
        private readonly int planeSize;

        /// <summary>Plans the memory.</summary>
        /// <param name="shape">All sizes.</param>
        public Layout(WindowShape shape) {
            this.shape = shape;
            OutputLength = (shape.OutputWidth + VectorSize - 1) / VectorSize * VectorSize;
            partLength = OutputLength + shape.Dilation.Width * (shape.KernelWidth - 1) / shape.Stride.Width;
            rowLength = shape.Stride.Width * partLength;
            rowCount = (shape.OutputHeight - 1) * shape.Stride.Height + shape.Dilation.Height * (shape.KernelHeight - 1) + 1;
            planeSize = rowLength * rowCount + 16;                      // the gap keeps planes from competing for the same cache lines
            Size = shape.Channels * planeSize;
            Offsets = new int[shape.Channels * shape.KernelHeight * shape.KernelWidth];
            for (int term = 0; term < Offsets.Length; term++) {
                int column = term % shape.KernelWidth * shape.Dilation.Width, row = term / shape.KernelWidth % shape.KernelHeight * shape.Dilation.Height, channel = term / (shape.KernelWidth * shape.KernelHeight);
                Offsets[term] = channel * planeSize + row * rowLength + column % shape.Stride.Width * partLength + column / shape.Stride.Width;
            }
        }

        /// <summary>Output width rounded up to whole vectors.</summary>
        public int OutputLength { get; }

        /// <summary>Elements needed for one image.</summary>
        public int Size { get; }

        /// <summary>Distance between two output rows.</summary>
        public int RowStep => shape.Stride.Height * rowLength;

        /// <summary>Start of the values of each weight, over all channels.</summary>
        public int[] Offsets { get; }

        /// <summary>Copies one image.</summary>
        /// <param name="images">All images.</param>
        /// <param name="image">Which one to copy.</param>
        /// <param name="rows">Where to put it.</param>
        public void Fill(float[] images, int image, float[] rows) {
            Array.Clear(rows, 0, Size);
            int start = image * shape.Channels * shape.Height * shape.Width;
            for (int channel = 0; channel < shape.Channels; channel++) {
                for (int y = 0; y < shape.Height; y++) {
                    int row = shape.Top + y * shape.Spacing.Height;
                    if (row >= 0 && row < rowCount) {
                        FillRow(images.AsSpan(start + (channel * shape.Height + y) * shape.Width, shape.Width), rows.AsSpan(channel * planeSize + row * rowLength, rowLength));
                    }
                }
            }
        }

        private void FillRow(ReadOnlySpan<float> source, Span<float> target) {
            int stride = shape.Stride.Width, spacing = shape.Spacing.Width;
            if (stride is 1) {
                int first = Math.Max(0, CeilingDivide(-shape.Left, spacing)), last = Math.Min(shape.Width, CeilingDivide(rowLength - shape.Left, spacing));
                if (spacing is 1) {
                    if (last > first) {
                        source[first..last].CopyTo(target[(shape.Left + first)..]);
                    }
                    return;
                }
                for (int x = first; x < last; x++) {
                    target[shape.Left + x * spacing] = source[x];
                }
                return;
            }
            for (int part = 0; part < stride; part++) {
                // Position i of this part is column part + i * stride of the padded row.
                Span<float> own = target.Slice(part * partLength, partLength);
                int shift = part - shape.Left, first = Math.Max(0, CeilingDivide(-shift, stride)), last = Math.Min(partLength, CeilingDivide(shape.Width - shift, stride));
                for (int i = first; i < last; i++) {
                    own[i] = source[i * stride + shift];
                }
            }
        }

        /// <summary>Division that rounds up, also for negative numbers.</summary>
        private static int CeilingDivide(int value, int divisor) => value >= 0 ? (value + divisor - 1) / divisor : -(-value / divisor);
    }

    /// <summary>Computes the output of a block of filters for one image.</summary>
    static void FilterRows(float[] rows, Layout layout, float[] weights, WindowShape shape, Block block, float[] output, int outputStart) {
        int terms = shape.Terms, length = layout.OutputLength, planeLength = length * shape.OutputHeight, width = VectorSize;
        ReadOnlySpan<int> offsets = layout.Offsets.AsSpan(block.Group * terms, terms);
        float[] sums = ArrayPool<float>.Shared.Rent(block.Count * planeLength);
        Array.Clear(sums, 0, block.Count * planeLength);
        for (int firstTerm = 0; firstTerm < terms; firstTerm += TermBlock) {
            ReadOnlySpan<int> part = offsets[firstTerm..Math.Min(terms, firstTerm + TermBlock)];
            for (int y = 0; y < shape.OutputHeight; y++) {
                ref float row = ref rows[y * layout.RowStep];
                int x = 0;
                if (block.Count is FilterBlock) {
                    ref float filters = ref weights[block.First * terms + firstTerm];
                    for (; x <= length - 2 * width; x += 2 * width) {
                        AddFourFilters(ref Unsafe.Add(ref row, x), part, ref filters, terms, ref sums[y * length + x], planeLength);
                    }
                    for (; x < length; x += width) {
                        AddFourFiltersNarrow(ref Unsafe.Add(ref row, x), part, ref filters, terms, ref sums[y * length + x], planeLength);
                    }
                }
                if (x < length) {
                    for (int i = 0; i < block.Count; i++) {
                        AddRow(ref row, x, length, part, ref weights[(block.First + i) * terms + firstTerm], ref sums[i * planeLength + y * length]);
                    }
                }
            }
        }
        for (int i = 0; i < block.Count; i++) {
            for (int y = 0; y < shape.OutputHeight; y++) {
                sums.AsSpan(i * planeLength + y * length, shape.OutputWidth)
                    .CopyTo(output.AsSpan(outputStart + ((block.First + i) * shape.OutputHeight + y) * shape.OutputWidth));
            }
        }
        ArrayPool<float>.Shared.Return(sums);
    }

    /// <summary>Four filters on two vectors of neighbouring output positions.</summary>
    static void AddFourFilters(ref float input, ReadOnlySpan<int> offsets, ref float weights, int terms, ref float sums, int planeLength) {
        nuint second = (nuint) VectorSize;
        ref float sums1 = ref Unsafe.Add(ref sums, planeLength);
        ref float sums2 = ref Unsafe.Add(ref sums1, planeLength);
        ref float sums3 = ref Unsafe.Add(ref sums2, planeLength);
        Vector<float> a0 = Vector.LoadUnsafe(ref sums), b0 = Vector.LoadUnsafe(ref sums, second), a1 = Vector.LoadUnsafe(ref sums1), b1 = Vector.LoadUnsafe(ref sums1, second);
        Vector<float> a2 = Vector.LoadUnsafe(ref sums2), b2 = Vector.LoadUnsafe(ref sums2, second), a3 = Vector.LoadUnsafe(ref sums3), b3 = Vector.LoadUnsafe(ref sums3, second);
        ref float weights1 = ref Unsafe.Add(ref weights, terms);
        ref float weights2 = ref Unsafe.Add(ref weights1, terms);
        ref float weights3 = ref Unsafe.Add(ref weights2, terms);
        for (int term = 0; term < offsets.Length; term++) {
            ref float values = ref Unsafe.Add(ref input, offsets[term]);
            Vector<float> a = Vector.LoadUnsafe(ref values), b = Vector.LoadUnsafe(ref values, second);
            Vector<float> weight = new(Unsafe.Add(ref weights, term));
            a0 = Vector.FusedMultiplyAdd(weight, a, a0);
            b0 = Vector.FusedMultiplyAdd(weight, b, b0);
            weight = new Vector<float>(Unsafe.Add(ref weights1, term));
            a1 = Vector.FusedMultiplyAdd(weight, a, a1);
            b1 = Vector.FusedMultiplyAdd(weight, b, b1);
            weight = new Vector<float>(Unsafe.Add(ref weights2, term));
            a2 = Vector.FusedMultiplyAdd(weight, a, a2);
            b2 = Vector.FusedMultiplyAdd(weight, b, b2);
            weight = new Vector<float>(Unsafe.Add(ref weights3, term));
            a3 = Vector.FusedMultiplyAdd(weight, a, a3);
            b3 = Vector.FusedMultiplyAdd(weight, b, b3);
        }
        a0.StoreUnsafe(ref sums);
        b0.StoreUnsafe(ref sums, second);
        a1.StoreUnsafe(ref sums1);
        b1.StoreUnsafe(ref sums1, second);
        a2.StoreUnsafe(ref sums2);
        b2.StoreUnsafe(ref sums2, second);
        a3.StoreUnsafe(ref sums3);
        b3.StoreUnsafe(ref sums3, second);
    }

    /// <summary>Four filters on one vector of neighbouring output positions, for the end of a row and for small images. Two sums per filter take turns, so that the processor need not wait for the last result.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void AddFourFiltersNarrow(ref float input, ReadOnlySpan<int> offsets, ref float weights, int terms, ref float sums, int planeLength) {
        ref float sums1 = ref Unsafe.Add(ref sums, planeLength);
        ref float sums2 = ref Unsafe.Add(ref sums1, planeLength);
        ref float sums3 = ref Unsafe.Add(ref sums2, planeLength);
        ref float weights1 = ref Unsafe.Add(ref weights, terms);
        ref float weights2 = ref Unsafe.Add(ref weights1, terms);
        ref float weights3 = ref Unsafe.Add(ref weights2, terms);
        Vector<float> a0 = Vector.LoadUnsafe(ref sums), a1 = Vector.LoadUnsafe(ref sums1), a2 = Vector.LoadUnsafe(ref sums2), a3 = Vector.LoadUnsafe(ref sums3), b0 = default, b1 = default, b2 = default, b3 = default;
        int term = 0;
        for (; term + 1 < offsets.Length; term += 2) {
            Vector<float> a = Vector.LoadUnsafe(ref Unsafe.Add(ref input, offsets[term])), b = Vector.LoadUnsafe(ref Unsafe.Add(ref input, offsets[term + 1]));
            a0 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights, term)), a, a0);
            b0 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights, term + 1)), b, b0);
            a1 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights1, term)), a, a1);
            b1 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights1, term + 1)), b, b1);
            a2 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights2, term)), a, a2);
            b2 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights2, term + 1)), b, b2);
            a3 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights3, term)), a, a3);
            b3 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights3, term + 1)), b, b3);
        }
        if (term < offsets.Length) {
            Vector<float> a = Vector.LoadUnsafe(ref Unsafe.Add(ref input, offsets[term]));
            a0 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights, term)), a, a0);
            a1 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights1, term)), a, a1);
            a2 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights2, term)), a, a2);
            a3 = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights3, term)), a, a3);
        }
        (a0 + b0).StoreUnsafe(ref sums);
        (a1 + b1).StoreUnsafe(ref sums1);
        (a2 + b2).StoreUnsafe(ref sums2);
        (a3 + b3).StoreUnsafe(ref sums3);
    }

    /// <summary>One filter on one vector of neighbouring output positions.</summary>
    static void AddOneFilter(ref float input, ReadOnlySpan<int> offsets, ref float weights, ref float sums) {
        Vector<float> sum = Vector.LoadUnsafe(ref sums);
        for (int term = 0; term < offsets.Length; term++) {
            sum = Vector.FusedMultiplyAdd(new Vector<float>(Unsafe.Add(ref weights, term)), Vector.LoadUnsafe(ref Unsafe.Add(ref input, offsets[term])), sum);
        }
        sum.StoreUnsafe(ref sums);
    }

    /// <summary>One filter on the rest of an output row. It is a method of its own to keep the loop for four filters small, which makes that loop faster.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void AddRow(ref float row, int start, int length, ReadOnlySpan<int> offsets, ref float weights, ref float sums) {
        int x = start;
        for (; x <= length - 4 * VectorSize; x += 4 * VectorSize) {
            AddOneFilterWide(ref Unsafe.Add(ref row, x), offsets, ref weights, ref Unsafe.Add(ref sums, x));
        }
        for (; x < length; x += VectorSize) {
            AddOneFilter(ref Unsafe.Add(ref row, x), offsets, ref weights, ref Unsafe.Add(ref sums, x));
        }
    }

    /// <summary>One filter on four vectors of neighbouring output positions.</summary>
    static void AddOneFilterWide(ref float input, ReadOnlySpan<int> offsets, ref float weights, ref float sums) {
        nuint width = (nuint) VectorSize;
        Vector<float> a = Vector.LoadUnsafe(ref sums), b = Vector.LoadUnsafe(ref sums, width), c = Vector.LoadUnsafe(ref sums, 2 * width), d = Vector.LoadUnsafe(ref sums, 3 * width);
        for (int term = 0; term < offsets.Length; term++) {
            ref float values = ref Unsafe.Add(ref input, offsets[term]);
            Vector<float> weight = new(Unsafe.Add(ref weights, term));
            a = Vector.FusedMultiplyAdd(weight, Vector.LoadUnsafe(ref values), a);
            b = Vector.FusedMultiplyAdd(weight, Vector.LoadUnsafe(ref values, width), b);
            c = Vector.FusedMultiplyAdd(weight, Vector.LoadUnsafe(ref values, 2 * width), c);
            d = Vector.FusedMultiplyAdd(weight, Vector.LoadUnsafe(ref values, 3 * width), d);
        }
        a.StoreUnsafe(ref sums);
        b.StoreUnsafe(ref sums, width);
        c.StoreUnsafe(ref sums, 2 * width);
        d.StoreUnsafe(ref sums, 3 * width);
    }

    /// <summary>Adds the weight gradient of a block of filters for one image.</summary>
    static void CompareRows(float[] rows, Layout layout, float[] gradient, int gradientStart, WindowShape shape, Block block, float[] sum) {
        int terms = shape.Terms, length = layout.OutputLength, planeLength = length * shape.OutputHeight;
        ReadOnlySpan<int> offsets = layout.Offsets.AsSpan(block.Group * terms, terms);
        // The same rows with zeros at the end, so whole vectors can be read.
        float[] wanted = ArrayPool<float>.Shared.Rent(block.Count * planeLength);
        Array.Clear(wanted, 0, block.Count * planeLength);
        for (int i = 0; i < block.Count; i++) {
            for (int y = 0; y < shape.OutputHeight; y++) {
                gradient.AsSpan(gradientStart + ((block.First + i) * shape.OutputHeight + y) * shape.OutputWidth, shape.OutputWidth)
                        .CopyTo(wanted.AsSpan(i * planeLength + y * length));
            }
        }
        int term = 0;
        if (block.Count is FilterBlock) {
            for (; term <= terms - 2; term += 2) {
                CompareFourFilters(ref rows[offsets[term]], ref rows[offsets[term + 1]], layout.RowStep, ref wanted[0], length, shape.OutputHeight, ref sum[block.First * terms + term], terms);
            }
        }
        for (; term <= terms - 4; term += 4) {
            for (int i = 0; i < block.Count; i++) {
                CompareFourWeights(ref rows[0], offsets.Slice(term, 4), layout.RowStep, ref wanted[i * planeLength], length, shape.OutputHeight, ref sum[(block.First + i) * terms + term]);
            }
        }
        for (; term < terms; term++) {
            for (int i = 0; i < block.Count; i++) {
                Vector<float> total = Vector<float>.Zero;
                for (int y = 0; y < shape.OutputHeight; y++) {
                    ref float input = ref rows[offsets[term] + y * layout.RowStep];
                    ref float target = ref wanted[i * planeLength + y * length];
                    for (int x = 0; x < length; x += VectorSize) {
                        total = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref input, (nuint) x), Vector.LoadUnsafe(ref target, (nuint) x), total);
                    }
                }
                sum[(block.First + i) * terms + term] += Vector.Sum(total);
            }
        }
        ArrayPool<float>.Shared.Return(wanted);
    }

    /// <summary>Four weights of one filter.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void CompareFourWeights(ref float input, ReadOnlySpan<int> offsets, int rowStep, ref float wanted, int length, int height, ref float sum) {
        Vector<float> a = default, b = default, c = default, d = default;
        for (int y = 0; y < height; y++) {
            ref float row = ref Unsafe.Add(ref input, y * rowStep);
            ref float rowA = ref Unsafe.Add(ref row, offsets[0]);
            ref float rowB = ref Unsafe.Add(ref row, offsets[1]);
            ref float rowC = ref Unsafe.Add(ref row, offsets[2]);
            ref float rowD = ref Unsafe.Add(ref row, offsets[3]);
            ref float targets = ref Unsafe.Add(ref wanted, y * length);
            for (int x = 0; x < length; x += VectorSize) {
                Vector<float> target = Vector.LoadUnsafe(ref targets, (nuint) x);
                a = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref rowA, (nuint) x), target, a);
                b = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref rowB, (nuint) x), target, b);
                c = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref rowC, (nuint) x), target, c);
                d = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref rowD, (nuint) x), target, d);
            }
        }
        sum += Vector.Sum(a);
        Unsafe.Add(ref sum, 1) += Vector.Sum(b);
        Unsafe.Add(ref sum, 2) += Vector.Sum(c);
        Unsafe.Add(ref sum, 3) += Vector.Sum(d);
    }

    /// <summary>Two weights of each of four filters.</summary>
    static void CompareFourFilters(ref float inputA, ref float inputB, int rowStep, ref float wanted, int length, int height, ref float sum, int terms) {
        Vector<float> a0 = default, a1 = default, a2 = default, a3 = default, b0 = default, b1 = default, b2 = default, b3 = default;
        int planeLength = length * height;
        for (int y = 0; y < height; y++) {
            ref float rowA = ref Unsafe.Add(ref inputA, y * rowStep);
            ref float rowB = ref Unsafe.Add(ref inputB, y * rowStep);
            ref float target0 = ref Unsafe.Add(ref wanted, y * length);
            ref float target1 = ref Unsafe.Add(ref target0, planeLength);
            ref float target2 = ref Unsafe.Add(ref target1, planeLength);
            ref float target3 = ref Unsafe.Add(ref target2, planeLength);
            for (int x = 0; x < length; x += VectorSize) {
                Vector<float> a = Vector.LoadUnsafe(ref rowA, (nuint) x), b = Vector.LoadUnsafe(ref rowB, (nuint) x);
                Vector<float> target = Vector.LoadUnsafe(ref target0, (nuint) x);
                a0 = Vector.FusedMultiplyAdd(a, target, a0);
                b0 = Vector.FusedMultiplyAdd(b, target, b0);
                target = Vector.LoadUnsafe(ref target1, (nuint) x);
                a1 = Vector.FusedMultiplyAdd(a, target, a1);
                b1 = Vector.FusedMultiplyAdd(b, target, b1);
                target = Vector.LoadUnsafe(ref target2, (nuint) x);
                a2 = Vector.FusedMultiplyAdd(a, target, a2);
                b2 = Vector.FusedMultiplyAdd(b, target, b2);
                target = Vector.LoadUnsafe(ref target3, (nuint) x);
                a3 = Vector.FusedMultiplyAdd(a, target, a3);
                b3 = Vector.FusedMultiplyAdd(b, target, b3);
            }
        }
        sum += Vector.Sum(a0);
        Unsafe.Add(ref sum, 1) += Vector.Sum(b0);
        Unsafe.Add(ref sum, terms) += Vector.Sum(a1);
        Unsafe.Add(ref sum, terms + 1) += Vector.Sum(b1);
        Unsafe.Add(ref sum, 2 * terms) += Vector.Sum(a2);
        Unsafe.Add(ref sum, 2 * terms + 1) += Vector.Sum(b2);
        Unsafe.Add(ref sum, 3 * terms) += Vector.Sum(a3);
        Unsafe.Add(ref sum, 3 * terms + 1) += Vector.Sum(b3);
    }
}
