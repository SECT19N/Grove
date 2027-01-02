namespace Grove.Core;

public sealed partial class Tensor {
    [ThreadStatic] private static Random? random;

    /// <summary>Restarts the random numbers behind <see cref="Rand"/> and <see cref="Randn"/> on this thread, so a run can be repeated.</summary>
    /// <param name="seed">Any number. The same number gives the same values.</param>
    public static void Seed(int seed) => random = new Random(seed);

    private static Tensor FromRandom(int[] shape, Func<Random, float> next) {
        using OperationStep? step = OperationMeter.Step("Random", Kernels.Count(shape));
        random ??= new Random();
        float[] values = new float[Kernels.Count(shape)];
        for (int i = 0; i < values.Length; i++) {
            values[i] = next(random);
        }
        return new Tensor(values, [.. shape]);
    }

    /// <summary>Wraps a number so it can broadcast against any tensor.</summary>
    private static Tensor Scalar(float value) => new([value], []);

    private static Tensor Filled(float value, int[] shape) {
        float[] values = new float[Kernels.Count(shape)];
        if (value is not 0) {
            Array.Fill(values, value);
        }
        return new Tensor(values, [.. shape]);
    }

    /// <summary>Turns a dimension that counts from the end into one that counts from the start.</summary>
    private int Resolve(int dim) => Resolve(dim, shape.Length);

    private static int Resolve(int dim, int rank) {
        int resolved = dim < 0 ? dim + rank : dim;
        return resolved >= 0 && resolved < rank ? resolved
            : throw new ArgumentOutOfRangeException(nameof(dim), dim, $"The tensor has {rank} dimensions.");
    }

    /// <summary>Views the tensor as [outer, size, inner] around one dimension.</summary>
    private (int Outer, int Size, int Inner) Around(int dim)
        => (Kernels.Count(shape.AsSpan(0, dim)), shape[dim], Kernels.Count(shape.AsSpan(dim + 1)));

    private int[] ShapeWith(int dim, int size) {
        int[] result = [.. shape];
        result[dim] = size;
        return result;
    }

    private int[] ReducedShape(int dim, bool keepDim) => keepDim ? ShapeWith(dim, 1) : [.. shape[..dim], .. shape[(dim + 1)..]];

    /// <summary>Applies an operation to two tensors without recording it.</summary>
    private static Tensor Combine<TOperation>(string name, Tensor a, Tensor b) where TOperation : struct, IBinaryOperation {
        int[] result = a.shape.AsSpan().SequenceEqual(b.shape) ? a.shape : Broadcasting.Shape(a.shape, b.shape);
        using OperationStep? step = OperationMeter.Step(name, Math.Max(a.storage.Length, b.storage.Length));
        return CombineOnDevice<TOperation>(a, b, result) ?? new Tensor(Kernels.Binary<TOperation>(a.data, a.shape, b.data, b.shape, result), result);
    }

    /// <summary>Applies a function to every element and records its slope.</summary>
    private Tensor Map(string name, PairOperation operation, Func<float, float> function, Func<Tensor, Tensor> backward) {
        using OperationStep? step = OperationMeter.Step(name, storage.Length);
        return OperationTrace.Add(name, Record(OnDevice(operation) ?? new Tensor(Kernels.Map(data, function), shape), backward), this);
    }

    /// <summary>Applies a function whose slope is zero everywhere.</summary>
    private Tensor MapFlat(PairOperation operation, Func<float, float> function, string name = "", float second = 0) {
        using OperationStep? step = OperationMeter.Step(name is "" ? "Map" : name, storage.Length);
        return OperationTrace.Add(name, OnDevice(operation, second) ?? new Tensor(Kernels.Map(data, function), shape), this);
    }

    private static Tensor Add(Tensor a, Tensor b) => OperationTrace.Add("Add", Record(Combine<AddOperation>("Add", a, b),
        new Edge(a, gradient => Broadcasting.SumToShape(gradient, a.shape)),
        new Edge(b, gradient => Broadcasting.SumToShape(gradient, b.shape))), a, b);

    private static Tensor Subtract(Tensor a, Tensor b) => OperationTrace.Add("Sub", Record(Combine<SubtractOperation>("Sub", a, b),
        new Edge(a, gradient => Broadcasting.SumToShape(gradient, a.shape)),
        new Edge(b, gradient => -Broadcasting.SumToShape(gradient, b.shape))), a, b);

    private static Tensor Multiply(Tensor a, Tensor b) => OperationTrace.Add("Mul", Record(Combine<MultiplyOperation>("Mul", a, b),
        new Edge(a, gradient => Broadcasting.SumToShape(gradient * b, a.shape)),
        new Edge(b, gradient => Broadcasting.SumToShape(gradient * a, b.shape))), a, b);

    private static Tensor Divide(Tensor a, Tensor b) {
        Tensor result = Combine<DivideOperation>("Div", a, b);
        return OperationTrace.Add("Div", Record(result, new Edge(a, gradient => Broadcasting.SumToShape(gradient / b, a.shape)),
                              new Edge(b, gradient => Broadcasting.SumToShape(-(gradient * result) / b, b.shape))), a, b);
    }

    private static Tensor Larger(Tensor a, Tensor b) => OperationTrace.Add("Max", Record(Combine<MaximumOperation>("Max", a, b),
        new Edge(a, gradient => Broadcasting.SumToShape(gradient * a.Ge(b), a.shape)),
        new Edge(b, gradient => Broadcasting.SumToShape(gradient * b.Gt(a), b.shape))), a, b);

    private static Tensor Smaller(Tensor a, Tensor b) => OperationTrace.Add("Min", Record(Combine<MinimumOperation>("Min", a, b),
        new Edge(a, gradient => Broadcasting.SumToShape(gradient * a.Le(b), a.shape)),
        new Edge(b, gradient => Broadcasting.SumToShape(gradient * b.Lt(a), b.shape))), a, b);

    private Tensor ExpOf() {
        using OperationStep? step = OperationMeter.Step("Exp", storage.Length);
        Tensor result = OnDevice(PairOperation.Exponential) ?? new Tensor(Kernels.Unary<ExpOperation>(data), shape);
        return OperationTrace.Add("Exp", Record(result, gradient => gradient * result), this);
    }

    private Tensor LogOf() {
        using OperationStep? step = OperationMeter.Step("Log", storage.Length);
        return OperationTrace.Add("Log", Record(OnDevice(PairOperation.Logarithm) ?? new Tensor(Kernels.Unary<LogOperation>(data), shape), gradient => gradient / this), this);
    }

    // The slope of a root is infinite at 0. Using 0 there keeps norms of zero vectors trainable.
    private Tensor SqrtOf() {
        using OperationStep? step = OperationMeter.Step("Sqrt", storage.Length);
        Tensor result = OnDevice(PairOperation.Root) ?? new Tensor(Kernels.Unary<SqrtOperation>(data), shape);
        return OperationTrace.Add("Sqrt", Record(result, gradient => gradient * result.MapFlat(PairOperation.RootSlope, root => root is 0 ? 0 : 0.5f / root)), this);
    }

    private Tensor PowOf(float power) {
        using OperationStep? step = OperationMeter.Step("Pow", storage.Length);
        return OperationTrace.Add("Pow", Record(OnDevice(PairOperation.Power, power) ?? new Tensor(Kernels.Map(data, value => MathF.Pow(value, power)), shape),
            gradient => gradient * MapFlat(PairOperation.PowerSlope, value => value is 0 && power < 1 ? 0 : power * MathF.Pow(value, power - 1), second: power)), this, Scalar(power));
    }

    private Tensor TanhOf() {
        using OperationStep? step = OperationMeter.Step("Tanh", storage.Length);
        Tensor result = OnDevice(PairOperation.HyperbolicTangent) ?? new Tensor(Kernels.Map(data, MathF.Tanh), shape);
        return OperationTrace.Add("Tanh", Record(result, gradient => gradient * (1f - result * result)), this);
    }

    private Tensor SigmoidOf() {
        using OperationStep? step = OperationMeter.Step("Sigmoid", storage.Length);
        Tensor result = OnDevice(PairOperation.Sigmoid) ?? new Tensor(Kernels.Unary<SigmoidOperation>(data), shape);
        return OperationTrace.Add("Sigmoid", Record(result, gradient => gradient * result * (1f - result)), this);
    }

    /// <summary>Error function, by the Abramowitz and Stegun formula 7.1.26 (error below 2e-7).</summary>
    private static float Erf(float value) {
        double x = Math.Abs(value), t = 1 / (1 + 0.3275911 * x);
        double tail = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        return (float) (Math.Sign(value) * (1 - tail * Math.Exp(-x * x)));
    }

    private Tensor ErfOf(Func<Tensor, Tensor> backward) {
        using OperationStep? step = OperationMeter.Step("Erf", storage.Length);
        return OperationTrace.Add("Erf", Record(OnDevice(PairOperation.ErrorFunction) ?? new Tensor(Kernels.Map(data, Erf), shape), backward), this);
    }

    private Tensor ClampTo(float min, float max) {
        using OperationStep? step = OperationMeter.Step("Clip", storage.Length);
        return OperationTrace.Add("Clip", Record(On(DeviceWith(this)?.Clamp(storage, min, max), shape) ?? new Tensor(Kernels.Clamp(data, min, max), shape),
            new Edge(this, gradient => {
                using OperationStep? step = OperationMeter.Step("Clip", storage.Length);
                return On(DeviceWith(this, gradient)?.KeepInside(gradient.storage, storage, min, max), shape)
                    ?? new Tensor(Kernels.KeepInside(gradient.data, data, min, max), shape);
            })), [this, Scalar(min), Scalar(max)]);
    }

    private static Tensor Choose(Tensor condition, Tensor a, Tensor b) {
        int[] result = Broadcasting.Shape(condition.shape, Broadcasting.Shape(a.shape, b.shape));
        using OperationStep? step = OperationMeter.Step("Where", Kernels.Count(result));
        return OperationTrace.Add("Where", Record(ChooseOnDevice(condition, a, b, result) ?? OnProcessor(),
            new Edge(a, gradient => Broadcasting.SumToShape(Choose(condition, gradient, Scalar(0)), a.shape)),
            new Edge(b, gradient => Broadcasting.SumToShape(Choose(condition, Scalar(0), gradient), b.shape))), [condition, a, b]);

        Tensor OnProcessor() {
            float[] picks = condition.StretchTo(result).data, left = a.StretchTo(result).data, right = b.StretchTo(result).data, output = Arrays.Unfilled(picks.Length);
            Kernels.Split(output.Length, output.Length, (start, end) => {
                for (int i = start; i < end; i++) {
                    output[i] = picks[i] is not 0 ? left[i] : right[i];
                }
            });
            return new Tensor(output, result);
        }
    }

    /// <summary>Copies the tensor out to a larger broadcast shape without recording it.</summary>
    private Tensor StretchTo(int[] target) {
        if (target.AsSpan().SequenceEqual(shape)) {
            return this;
        }
        using OperationStep? step = OperationMeter.Step("Expand", Kernels.Count(target));
        return CombineOnDevice<LeftOperation>(this, Scalar(0), target) ?? new Tensor(Kernels.Binary<LeftOperation>(data, shape, [0], [], target), target);
    }

    private Tensor SumAlong(int dim, bool keepDim) {
        dim = Resolve(dim);
        (int outer, int size, int inner) = Around(dim);
        int[] kept = ShapeWith(dim, 1);
        using OperationStep? step = OperationMeter.Step("ReduceSum", storage.Length);
        return OperationTrace.Add("ReduceSum", Record(On(DeviceWith(this)?.SumMiddle(storage, outer, size, inner), ReducedShape(dim, keepDim)) ?? new Tensor(Kernels.SumMiddle(data, outer, size, inner), ReducedShape(dim, keepDim)),
                      gradient => gradient.Reshape(kept).StretchTo(shape)), this, dim, keepDim ? 1 : 0);
    }

    private Tensor SumAll() {
        using OperationStep? step = OperationMeter.Step("SumAll", storage.Length);
        return OperationTrace.Add("SumAll", Record(On(storage.Length > 0 ? DeviceWith(this)?.SumMiddle(storage, 1, storage.Length, 1) : null, []) ?? Scalar((float) Kernels.Sum(data)), gradient => gradient.StretchTo(shape)), this);
    }

    /// <summary>Largest or smallest value along a dimension. The gradient goes to the element that was picked.</summary>
    private Tensor Extreme(int dim, bool keepDim, bool largest) {
        dim = Resolve(dim);
        string name = largest ? "ReduceMax" : "ReduceMin";
        if (Device.Current is not null && ExtremeOnDevice(dim, largest, name) is (Tensor values, _, DeviceArray positions)) {
            (int outer, int size, int inner) = Around(dim);
            return OperationTrace.Add(name, Record(new Tensor(values.storage, ReducedShape(dim, keepDim)), gradient => {
                using OperationStep? step = OperationMeter.Step(name, storage.Length);
                if (Device.Current is Device device) {
                    return On(device.ExtremeGradient(gradient.storage, positions, outer, size, inner), shape)!;
                }
                // Without the device, the CPU puts each gradient back.
                float[] places = positions.Read(outer * inner), own = gradient.data, total = new float[storage.Length];
                for (int line = 0; line < places.Length; line++) {
                    total[(line / inner * size + (int) places[line]) * inner + line % inner] = own[line];
                }
                return new Tensor(total, shape);
            }), this, dim, keepDim ? 1 : 0);
        }
        Tensor result = OperationTrace.Hidden(() => {
            Tensor picked = Gather(dim, ExtremeIndex(dim, true, largest));
            return keepDim ? picked : picked.Squeeze(dim);
        });
        return OperationTrace.Add(name, result, this, dim, keepDim ? 1 : 0);
    }

    /// <summary>Largest or smallest values of each line and where they were, both on the device, or null.</summary>
    private (Tensor Values, Tensor Places, DeviceArray Positions)? ExtremeOnDevice(int dim, bool largest, string name) {
        (int outer, int size, int inner) = Around(dim);
        if (size is 0 || DeviceWith(this) is not Device device) {
            return null;
        }
        using OperationStep? step = OperationMeter.Step(name, storage.Length);
        if (device.Extreme(storage, outer, size, inner, largest) is not (DeviceArray values, DeviceArray positions)) {
            return null;
        }
        int[] kept = ReducedShape(dim, false);
        return (On(values, kept)!, On(positions, kept)!, positions);
    }

    private Tensor ExtremeIndex(int dim, bool keepDim, bool largest) {
        dim = Resolve(dim);
        (int outer, int size, int inner) = Around(dim);
        if (size is 0) {
            throw new InvalidOperationException("An empty dimension has no largest or smallest element.");
        }
        string name = largest ? "ArgMax" : "ArgMin";
        if (Device.Current is not null && ExtremeOnDevice(dim, largest, name) is (_, Tensor places, _)) {
            return OperationTrace.Add(name, new Tensor(places.storage, ReducedShape(dim, keepDim)), this, dim, keepDim ? 1 : 0);
        }
        using OperationStep? step = OperationMeter.Step(name, storage.Length);
        float[] data = this.data;
        float[] indices = new float[outer * inner];
        Kernels.Split(outer, data.Length, (start, end) => {
            for (int block = start; block < end; block++) {
                for (int column = 0; column < inner; column++) {
                    int offset = block * size * inner + column, best = 0;
                    float bestValue = data[offset];
                    for (int i = 1; i < size && !float.IsNaN(bestValue); i++) {
                        float value = data[offset + i * inner];
                        if ((largest ? value > bestValue : value < bestValue) || float.IsNaN(value)) {
                            best = i;
                            bestValue = value;
                        }
                    }
                    indices[block * inner + column] = best;
                }
            }
        });
        return OperationTrace.Add(name, new Tensor(indices, ReducedShape(dim, keepDim)), this, dim, keepDim ? 1 : 0);
    }

    /// <summary>Order that sorts each line along a dimension. Equal values keep their order.</summary>
    private Tensor SortOrder(int dim, bool descending) {
        dim = Resolve(dim);
        (int outer, int size, int inner) = Around(dim);
        using OperationStep? step = OperationMeter.Step("Sort", storage.Length);
        float[] data = this.data;
        float[] order = new float[data.Length];
        Kernels.Split(outer, data.Length * 16L, (start, end) => {
            int[] line = new int[size];
            for (int block = start; block < end; block++) {
                for (int column = 0; column < inner; column++) {
                    int offset = block * size * inner + column;
                    for (int i = 0; i < size; i++) {
                        line[i] = i;
                    }
                    Array.Sort(line, (first, second) => {
                        int comparison = data[offset + first * inner].CompareTo(data[offset + second * inner]);
                        return comparison is 0 ? first - second : descending ? -comparison : comparison;
                    });
                    for (int i = 0; i < size; i++) {
                        order[offset + i * inner] = line[i];
                    }
                }
            }
        });
        return OperationTrace.Add("SortOrder", new Tensor(order, shape), this, dim, descending ? 1 : 0);
    }

    private (Tensor Values, Tensor Indices) Largest(int count, int dim) {
        Tensor indices = SortOrder(dim, descending: true).Slice(dim, 0, count);
        return (Gather(dim, indices), indices);
    }

    private (Tensor Values, Tensor Indices) Sorted(int dim, bool descending) {
        Tensor indices = SortOrder(dim, descending);
        return (Gather(dim, indices), indices);
    }

    private Tensor ReshapeTo(int[] sizes) {
        int[] result = [.. sizes];
        int unknown = Array.IndexOf(result, -1);
        if (unknown >= 0) {
            result[unknown] = 1;
            int known = Kernels.Count(result);
            result[unknown] = known is 0 ? 0 : storage.Length / known;
        }
        if (Kernels.Count(result) != storage.Length) {
            throw new ArgumentException($"Cannot reshape [{string.Join(", ", shape)}] to [{string.Join(", ", sizes)}].");
        }
        return OperationTrace.Add("Reshape", Record(new Tensor(storage, result), gradient => gradient.Reshape(shape)), this, result);
    }

    private Tensor Reorder(int[] dims) {
        int[] order = Array.ConvertAll(dims, Resolve);
        if (order.Length != shape.Length || order.Distinct().Count() != order.Length) {
            throw new ArgumentException("Every dimension must appear exactly once.", nameof(dims));
        }
        int[] inverse = new int[order.Length];
        for (int position = 0; position < order.Length; position++) {
            inverse[order[position]] = position;
        }
        using OperationStep? step = OperationMeter.Step("Transpose", storage.Length);
        int[] result = Array.ConvertAll(order, dim => shape[dim]);
        return OperationTrace.Add("Transpose", Record(ReorderOnDevice(order, result) ?? new Tensor(Kernels.Permute(data, shape, order), result),
                      gradient => gradient.Permute(inverse)), this, order);
    }

    private Tensor Swap(int first, int second) {
        int[] order = [.. Enumerable.Range(0, shape.Length)];
        first = Resolve(first);
        second = Resolve(second);
        (order[first], order[second]) = (order[second], order[first]);
        return Reorder(order);
    }

    private Tensor AddDimension(int dim) {
        dim = Resolve(dim, shape.Length + 1);
        return ReshapeTo([.. shape[..dim], 1, .. shape[dim..]]);
    }

    private Tensor RemoveDimension(int dim) {
        dim = Resolve(dim);
        return shape[dim] is 1 ? ReshapeTo([.. shape[..dim], .. shape[(dim + 1)..]])
            : throw new ArgumentException($"Dimension {dim} has size {shape[dim]}, not 1.", nameof(dim));
    }

    private Tensor Range(int dim, int start, int end) {
        dim = Resolve(dim);
        (int outer, int size, int inner) = Around(dim);
        if (start < 0 || end > size || start > end) {
            throw new ArgumentOutOfRangeException(nameof(start), $"Range {start}..{end} does not fit a dimension of size {size}.");
        }
        int run = (end - start) * inner;
        using OperationStep? step = OperationMeter.Step("Slice", outer * run);
        if (outer * run is 0 || On(DeviceWith(this)?.CopyBlocks(storage, start * inner, size * inner, null, outer * run, 0, run, outer, run), ShapeWith(dim, end - start)) is not Tensor part) {
            float[] output = Arrays.Unfilled(outer * run);
            for (int block = 0; block < outer; block++) {
                data.AsSpan((block * size + start) * inner, run).CopyTo(output.AsSpan(block * run));
            }
            part = new Tensor(output, ShapeWith(dim, end - start));
        }
        return OperationTrace.Add("Slice", Record(part, new Edge(this, null, (gradient, target) => {
            for (int block = 0; block < outer; block++) {
                Kernels.AddInto(target.AsSpan((block * size + start) * inner, run), gradient.data.AsSpan(block * run, run));
            }
        }, "Slice", (gradient, device, target) => device.AddBlocks(gradient.storage, target, start * inner, size * inner, outer, run))), this, dim, start, end);
    }

    private Tensor PickElements(int dim, Tensor index) {
        dim = Resolve(dim);
        if (index.shape.Length != shape.Length) {
            throw new ArgumentException("The index needs as many dimensions as the tensor.", nameof(index));
        }
        int[] strides = Strides.Contiguous(shape), indexShape = index.shape;
        for (int axis = 0; axis < shape.Length; axis++) {
            if (axis != dim && indexShape[axis] > shape[axis]) {
                throw new ArgumentException("The index is larger than the tensor.", nameof(index));
            }
        }
        using OperationStep? step = OperationMeter.Step("GatherElements", index.storage.Length);
        float[] positions = index.data;
        int[] sources = new int[positions.Length];
        Kernels.Split(sources.Length, sources.Length * 4L, (start, end) => {
            for (int i = start; i < end; i++) {
                int offset = CheckedIndex(positions[i], shape[dim]) * strides[dim];
                for (int axis = shape.Length - 1, rest = i; axis >= 0; axis--) {
                    if (axis != dim) {
                        offset += rest % indexShape[axis] * strides[axis];
                    }
                    rest /= indexShape[axis];
                }
                sources[i] = offset;
            }
        });
        // Even a few numbers are picked where they are. Otherwise all of them would be copied for that.
        Tensor chosen = (sources.Length > 0 ? On(DeviceWith(this)?.Pick(storage, sources, 1, storage.Length, 1), indexShape) : null) ?? new Tensor(Pick(data, sources), indexShape);
        return OperationTrace.Add("GatherElements", Record(chosen, new Edge(this, null, (gradient, target) => {
            float[] own = gradient.data;
            for (int i = 0; i < sources.Length; i++) {
                target[sources[i]] += own[i];
            }
        }, "GatherElements", (gradient, device, target) => device.AddPicked(gradient.storage, target, sources, 1, storage.Length, 1))), this, index, dim);

        static float[] Pick(float[] data, int[] sources) => Array.ConvertAll(sources, source => data[source]);
    }

    private Tensor PickSlices(int dim, int[] index, Tensor? picked = null) {
        dim = Resolve(dim);
        (int outer, int size, int inner) = Around(dim);
        int count = index.Length;
        using OperationStep? step = OperationMeter.Step("Gather", (long) outer * count * inner);
        Tensor chosen = (outer * count * inner > 0 ? On(DeviceWith(this)?.Pick(storage, index, outer, size, inner), ShapeWith(dim, count)) : null) ?? new Tensor(OnProcessor(data), ShapeWith(dim, count));
        return OperationTrace.Add("Gather", Record(chosen, new Edge(this, null, (gradient, target) => {
            float[] own = gradient.data;
            Kernels.Split(outer, own.Length, (start, end) => {
                for (int block = start; block < end; block++) {
                    int from = block * size * inner, to = block * count * inner;
                    for (int i = 0; i < count; i++) {
                        if (inner is 1) {
                            target[from + index[i]] += own[to + i];
                        } else {
                            Kernels.AddInto(target.AsSpan(from + index[i] * inner, inner), own.AsSpan(to + i * inner, inner));
                        }
                    }
                }
            });
        }, "Gather", (gradient, device, target) => device.AddPicked(gradient.storage, target, index, outer, size, inner))), this, picked ?? new Tensor([.. index.Select(value => (float) value)], [index.Length]), dim);

        float[] OnProcessor(float[] data) {
            float[] output = Arrays.Unfilled(checked(outer * count * inner));
            Kernels.Split(outer, output.Length, (start, end) => {
                for (int block = start; block < end; block++) {
                    int from = block * size * inner, to = block * count * inner;
                    if (inner is 1) {
                        for (int i = 0; i < count; i++) {
                            output[to + i] = data[from + index[i]];
                        }
                    } else {
                        for (int i = 0; i < count; i++) {
                            data.AsSpan(from + index[i] * inner, inner).CopyTo(output.AsSpan(to + i * inner));
                        }
                    }
                }
            });
            return output;
        }
    }

    private static int CheckedIndex(float value, int size) {
        int index = (int) value;
        return index >= 0 && index < size && index == value ? index
            : throw new ArgumentOutOfRangeException(nameof(value), value, $"Index does not fit a dimension of size {size}.");
    }

    private int[] AsIndices(int size) => Array.ConvertAll(data, value => CheckedIndex(value, size));

    private Tensor RepeatEach(int repeats, int dim) {
        if (repeats is 1) {
            return this;
        }
        dim = Resolve(dim);
        if (DeviceWith(this) is not null) {
            // Repeating is a broadcast over a new dimension, which the device can do both ways.
            (int outer, int size, int inner) = Around(dim);
            Tensor repeated = OperationTrace.Hidden(() => Reshape(outer * size, 1, inner).Expand(outer * size, repeats, inner).Reshape(ShapeWith(dim, size * repeats)));
            return OperationTrace.Add("Gather", repeated, this, new Tensor([.. Enumerable.Range(0, size * repeats).Select(i => (float) (i / repeats))], [size * repeats]), dim);
        }
        int[] index = new int[shape[dim] * repeats];
        for (int i = 0; i < index.Length; i++) {
            index[i] = i / repeats;
        }
        return PickSlices(dim, index);
    }

    private static Tensor Join(int dim, Tensor[] parts) {
        if (parts.Length is 0) {
            throw new ArgumentException("Nothing to join.", nameof(parts));
        }
        dim = parts[0].Resolve(dim);
        int[] result = [.. parts[0].shape];
        result[dim] = 0;
        foreach (Tensor part in parts) {
            bool fits = part.shape.Length == result.Length;
            for (int axis = 0; fits && axis < result.Length; axis++) {
                fits = axis == dim || part.shape[axis] == result[axis];
            }
            if (!fits) {
                throw new ArgumentException("Joined tensors may differ only in the joined dimension.", nameof(parts));
            }
            result[dim] += part.shape[dim];
        }
        using OperationStep? step = OperationMeter.Step("Concat", Kernels.Count(result));
        Device? device = DeviceWith(parts);
        DeviceArray? remote = null;
        float[] output = Arrays.Unfilled(device is null ? Kernels.Count(result) : 0);
        Edge[] inputs = new Edge[parts.Length];
        int outer = Kernels.Count(result.AsSpan(0, dim)), row = Kernels.Count(result.AsSpan(dim)), offset = 0, start = 0;
        for (int i = 0; i < parts.Length; i++) {
            int run = outer is 0 ? 0 : parts[i].storage.Length / outer;
            if (device is not null) {
                remote = run is 0 ? remote : device.CopyBlocks(parts[i].storage, 0, run, remote, outer * row, offset, row, outer, run);
            } else {
                float[] values = parts[i].data;
                for (int block = 0; block < outer; block++) {
                    values.AsSpan(block * run, run).CopyTo(output.AsSpan(block * row + offset));
                }
            }
            int from = start, to = start + parts[i].shape[dim];
            inputs[i] = new Edge(parts[i], gradient => gradient.Slice(dim, from, to));
            start = to;
            offset += run;
        }
        return OperationTrace.Add("Concat", Record(On(remote, result) ?? new Tensor(output, result), inputs), parts, dim);
    }

    private Tensor Product(Tensor other) {
        if (shape.Length is 0 || other.shape.Length is 0) {
            throw new ArgumentException("MatMul needs at least one dimension on both sides.", nameof(other));
        }
        if (shape.Length is 1) {
            return Unsqueeze(0).Product(other).Squeeze(other.shape.Length is 1 ? 0 : -2);
        }
        if (other.shape.Length is 1) {
            return Product(other.Unsqueeze(1)).Squeeze(-1);
        }
        int rows = shape[^2], inner = shape[^1], columns = other.shape[^1];
        if (other.shape[^2] != inner) {
            throw new ArgumentException($"Cannot multiply [{string.Join(", ", shape)}] by [{string.Join(", ", other.shape)}].", nameof(other));
        }
        if (other.shape.Length is 2 && shape.Length > 2) {
            return Reshape(-1, inner).Product(other).Reshape([.. shape[..^1], columns]);       // one large multiply is faster
        }
        int[] batchShape = Broadcasting.Shape(shape[..^2], other.shape[..^2]);
        int[] result = [.. batchShape, rows, columns];
        using OperationStep? step = OperationMeter.Step("MatMul", Math.Max(storage.Length, other.storage.Length));
        return OperationTrace.Add("MatMul", Record(MatMulOnDevice(this, false, other, false, rows, inner, columns, result)
                ?? new Tensor(Kernels.MatMul(data, MatrixOffsets(shape, batchShape), other.data, MatrixOffsets(other.shape, batchShape), rows, inner, columns), result),
            new Edge(this, gradient => Broadcasting.SumToShape(ProductOfTurned(gradient, false, other, true), shape)),
            new Edge(other, gradient => Broadcasting.SumToShape(ProductOfTurned(this, true, gradient, false), other.shape))), this, other);
    }

    /// <summary>Matrix product in which either side may be turned, without copying it and without recording it. Both need at least two dimensions.</summary>
    private static Tensor ProductOfTurned(Tensor a, bool turnA, Tensor b, bool turnB) {
        using OperationStep? step = OperationMeter.Step("MatMul", Math.Max(a.storage.Length, b.storage.Length));
        int[] batchShape = Broadcasting.Shape(a.shape[..^2], b.shape[..^2]);
        (int rows, int inner) = turnA ? (a.shape[^1], a.shape[^2]) : (a.shape[^2], a.shape[^1]);
        int columns = turnB ? b.shape[^2] : b.shape[^1];
        if (MatMulOnDevice(a, turnA, b, turnB, rows, inner, columns, [.. batchShape, rows, columns]) is Tensor onDevice) {
            return onDevice;
        }
        return new Tensor(MatrixKernels.Multiply(Views(a, turnA), Views(b, turnB), rows, inner, columns), [.. batchShape, rows, columns]);

        MatrixView[] Views(Tensor tensor, bool isTurned) => Array.ConvertAll(MatrixOffsets(tensor.shape, batchShape),
            offset => isTurned ? new MatrixView(tensor.data, offset, 1, tensor.shape[^1]) : new MatrixView(tensor.data, offset, tensor.shape[^1], 1));
    }

    /// <summary>Where the matrix for each batch entry starts, with batches of size 1 repeated.</summary>
    private static int[] MatrixOffsets(int[] shape, int[] batchShape) {
        int[] strides = Kernels.BroadcastStrides(shape[..^2], batchShape);
        int matrixSize = shape[^1] * shape[^2];
        int[] offsets = new int[Kernels.Count(batchShape)];
        for (int i = 0; i < offsets.Length; i++) {
            for (int dim = batchShape.Length - 1, rest = i; dim >= 0; dim--) {
                offsets[i] += rest % batchShape[dim] * strides[dim] * matrixSize;
                rest /= batchShape[dim];
            }
        }
        return offsets;
    }
}
