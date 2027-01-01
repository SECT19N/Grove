namespace Grove.Core;

/// <summary>What padding is filled with.</summary>
public enum PadMode {
    /// <summary>One fixed value.</summary>
    Constant,

    /// <summary>The values next to the edge, mirrored. The edge itself is not repeated.</summary>
    Reflect,

    /// <summary>The edge value, repeated.</summary>
    Replicate
}

public sealed partial class Tensor {
    /// <summary>Evenly spaced values.</summary>
    /// <param name="start">First value.</param>
    /// <param name="end">Last value.</param>
    /// <param name="count">Number of values.</param>
    /// <returns>A vector of the given length.</returns>
    public static Tensor Linspace(float start, float end, int count)
        => new([.. Enumerable.Range(0, count).Select(i => count is 1 ? start : (float) (start + (double) (end - start) * i / (count - 1)))], [count]);

    /// <summary>Joins tensors of equal shape along a new dimension.</summary>
    /// <param name="dim">Where to add the dimension.</param>
    /// <param name="ts">Tensors to join.</param>
    /// <returns>The joined tensor.</returns>
    public static Tensor Stack(int dim, params Tensor[] ts) => Cat(dim, Array.ConvertAll(ts, tensor => tensor.Unsqueeze(dim)));

    /// <summary>Cuts a dimension into parts of given sizes.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="sizes">Length of each part. They must add up to the whole dimension.</param>
    /// <returns>The parts in order.</returns>
    public Tensor[] Split(int dim, params int[] sizes) {
        if (sizes.Sum() != Size(dim)) {
            throw new ArgumentException($"The parts must add up to {Size(dim)}.", nameof(sizes));
        }
        int start = 0;
        return Array.ConvertAll(sizes, size => Slice(dim, start, start += size));
    }

    /// <summary>Cuts a dimension into equal parts. The last one is shorter if it does not divide.</summary>
    /// <param name="count">Largest number of parts.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>The parts in order.</returns>
    public Tensor[] Chunk(int count, int dim = 0) {
        int size = Size(dim), step = Math.Max(1, (size + count - 1) / count);
        List<Tensor> parts = [];
        for (int start = 0; start < size; start += step) {
            parts.Add(Slice(dim, start, Math.Min(start + step, size)));
        }
        return [.. parts];
    }

    /// <summary>Reverses a dimension.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>The reversed tensor.</returns>
    public Tensor Flip(int dim) {
        int size = Size(dim);
        return PickSlices(dim, [.. Enumerable.Range(0, size).Select(i => size - 1 - i)]);
    }

    /// <summary>Shifts elements along a dimension. What falls off the end comes back at the start.</summary>
    /// <param name="shift">Number of places to move. Negative values move toward the start.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>The shifted tensor.</returns>
    public Tensor Roll(int shift, int dim) {
        int size = Size(dim);
        return PickSlices(dim, [.. Enumerable.Range(0, size).Select(i => Wrap(i - shift, size))]);
    }

    /// <summary>Makes a dimension longer on both sides.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="before">Elements added at the start.</param>
    /// <param name="after">Elements added at the end.</param>
    /// <param name="mode">What to fill with.</param>
    /// <param name="value">Fill value of the constant mode.</param>
    /// <returns>The padded tensor.</returns>
    public Tensor Pad(int dim, int before, int after, PadMode mode = PadMode.Constant, float value = 0) {
        if (before < 0 || after < 0) {
            throw new ArgumentOutOfRangeException(nameof(before), "Padding cannot be negative.");
        }
        dim = Resolve(dim);
        int size = shape[dim];
        if (mode is PadMode.Constant) {
            return Cat(dim, Full(value, ShapeWith(dim, before)), this, Full(value, ShapeWith(dim, after)));
        }
        if (size is 0 || (mode is PadMode.Reflect && Math.Max(before, after) >= size)) {
            throw new ArgumentException($"Cannot take that much padding from a dimension of size {size}.");
        }
        int[] index = new int[before + size + after];
        for (int i = 0; i < index.Length; i++) {
            int source = i - before;
            index[i] = mode is PadMode.Replicate ? Math.Clamp(source, 0, size - 1)
                     : source < 0 ? -source
                     : source >= size ? 2 * (size - 1) - source : source;
        }
        return PickSlices(dim, index);
    }

    /// <summary>Repeats the whole tensor along each dimension.</summary>
    /// <param name="repeats">Copies per dimension.</param>
    /// <returns>The repeated tensor.</returns>
    public Tensor Tile(params int[] repeats) {
        if (repeats.Length != shape.Length) {
            throw new ArgumentException("Give one repeat count per dimension.", nameof(repeats));
        }
        Tensor result = this;
        for (int dim = 0; dim < repeats.Length; dim++) {
            int size = shape[dim];
            if (repeats[dim] is not 1) {
                result = result.PickSlices(dim, [.. Enumerable.Range(0, size * repeats[dim]).Select(i => i % size)]);
            }
        }
        return result;
    }

    /// <summary>Repeats dimensions of size 1 until the tensor has a larger shape.</summary>
    /// <param name="sizes">Wanted shape. -1 keeps a dimension as it is.</param>
    /// <returns>The larger tensor.</returns>
    public Tensor Expand(params int[] sizes) {
        int missing = sizes.Length - shape.Length;
        int[] target = [.. sizes.Select((size, dim) => size is -1 ? shape[dim - missing] : size)];
        if (missing < 0 || !Broadcasting.Shape(shape, target).AsSpan().SequenceEqual(target)) {
            throw new ArgumentException($"Cannot expand [{string.Join(", ", shape)}] to [{string.Join(", ", sizes)}].", nameof(sizes));
        }
        return OperationTrace.Add("Expand", Record(new Tensor(StretchTo(target).storage, target), gradient => Broadcasting.SumToShape(gradient, shape)), this, target);
    }

    /// <summary>Keeps the lower triangle of each matrix and zeros the rest.</summary>
    /// <param name="diagonal">Last diagonal kept. 0 is the main one, positive values lie above it.</param>
    /// <returns>The lower triangle.</returns>
    public Tensor Tril(int diagonal = 0) => this * (Arange(Size(-1)) - Arange(Size(-2)).Unsqueeze(1)).Le(diagonal);

    /// <summary>Keeps the upper triangle of each matrix and zeros the rest.</summary>
    /// <param name="diagonal">First diagonal kept. 0 is the main one, positive values lie above it.</param>
    /// <returns>The upper triangle.</returns>
    public Tensor Triu(int diagonal = 0) => this * (Arange(Size(-1)) - Arange(Size(-2)).Unsqueeze(1)).Ge(diagonal);

    /// <summary>Adds values into chosen places. The opposite of <see cref="Gather"/>.</summary>
    /// <param name="dim">Dimension the index counts along.</param>
    /// <param name="index">Where along the dimension each value goes.</param>
    /// <param name="source">Values to add, shaped like the index.</param>
    /// <returns>The tensor with the values added.</returns>
    public Tensor ScatterAdd(int dim, Tensor index, Tensor source) {
        if (!index.shape.AsSpan().SequenceEqual(source.shape)) {
            throw new ArgumentException("The index and the values need the same shape.", nameof(source));
        }
        // Gathering row numbers of the flat tensor tells where each value belongs.
        Tensor positions = Arange(data.Length).Reshape(shape).Gather(dim, index);
        using OperationStep? step = OperationMeter.Step("ScatterAdd", storage.Length);
        float[] output = [.. data];
        for (int i = 0; i < source.data.Length; i++) {
            output[(int) positions.data[i]] += source.data[i];
        }
        return Record(new Tensor(output, shape), new Edge(this, gradient => gradient),
                                                 new Edge(source, gradient => gradient.Gather(dim, index)));
    }

    /// <summary>Overwrites chosen elements with one value.</summary>
    /// <param name="mask">Elements where this is not 0 are overwritten.</param>
    /// <param name="value">The new value.</param>
    /// <returns>The changed tensor.</returns>
    public Tensor MaskedFill(Tensor mask, float value) => Where(mask, Scalar(value), this);

    /// <summary>One vector per id, with a single 1 at the position of the id.</summary>
    /// <param name="classCount">Length of each vector.</param>
    /// <returns>A tensor with one more dimension.</returns>
    public Tensor OneHot(int classCount) => Unsqueeze(-1).Eq(Arange(classCount));

    /// <summary>Running sum along a dimension.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>Each element is the sum of all elements up to it.</returns>
    public Tensor CumSum(int dim) {
        using OperationStep? step = OperationMeter.Step("CumSum", storage.Length);
        dim = Resolve(dim);
        (int outer, int size, int inner) = Around(dim);
        float[] output = [.. data];
        for (int block = 0; block < outer; block++) {
            for (int i = inner; i < size * inner; i++) {
                output[block * size * inner + i] += output[block * size * inner + i - inner];
            }
        }
        return OperationTrace.Add("CumSum", Record(new Tensor(output, shape), gradient => gradient.Flip(dim).CumSum(dim).Flip(dim)), this, dim);
    }

    /// <summary>Product of elements.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The products along the dimension.</returns>
    public Tensor Prod(int dim, bool keepDim = false) {
        using OperationStep? step = OperationMeter.Step("ReduceProd", storage.Length);
        dim = Resolve(dim);
        (int outer, int size, int inner) = Around(dim);
        float[] data = this.data;
        float[] output = new float[outer * inner], others = new float[data.Length];
        for (int line = 0; line < output.Length; line++) {
            int start = line / inner * size * inner + line % inner;
            float product = 1;
            for (int i = 0; i < size; i++) {                      // product of everything before each element
                others[start + i * inner] = product;
                product *= data[start + i * inner];
            }
            output[line] = product;
            product = 1;
            for (int i = size - 1; i >= 0; i--) {                 // times everything after it, which also works with zeros
                others[start + i * inner] *= product;
                product *= data[start + i * inner];
            }
        }
        int[] kept = ShapeWith(dim, 1);
        return OperationTrace.Add("ReduceProd", Record(new Tensor(output, ReducedShape(dim, keepDim)), gradient => gradient.Reshape(kept) * new Tensor(others, shape)), this, dim, keepDim ? 1 : 0);
    }

    /// <summary>Sum over several dimensions.</summary>
    /// <param name="dims">Dimensions to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimensions with size 1.</param>
    /// <returns>The sums.</returns>
    public Tensor Sum(int[] dims, bool keepDim = false) {
        Tensor result = this;
        foreach (int dim in dims.Select(dim => Resolve(dim)).Distinct().OrderDescending()) {
            result = result.Sum(dim, keepDim);
        }
        return result;
    }

    /// <summary>Mean over several dimensions.</summary>
    /// <param name="dims">Dimensions to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimensions with size 1.</param>
    /// <returns>The means.</returns>
    public Tensor Mean(int[] dims, bool keepDim = false)
        => Sum(dims, keepDim) / Kernels.Count([.. dims.Select(dim => Resolve(dim)).Distinct().Select(dim => shape[dim])]);

    /// <summary>Index of the smallest element.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The indices of the smallest values.</returns>
    public Tensor Argmin(int dim, bool keepDim = false) => ExtremeIndex(dim, keepDim, largest: false);

    /// <summary>The indices that would sort a dimension. Equal values keep their order.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="descending">Largest first.</param>
    /// <returns>Indices shaped like the tensor.</returns>
    public Tensor Argsort(int dim = -1, bool descending = false) => SortOrder(dim, descending);

    /// <summary>Rounds down. No gradient passes through.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Floor() => MapFlat(PairOperation.Floor, MathF.Floor, "Floor");

    /// <summary>Rounds up. No gradient passes through.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Ceil() => MapFlat(PairOperation.Ceiling, MathF.Ceiling, "Ceil");

    /// <summary>Rounds to the nearest whole number, halves to the even one. No gradient passes through.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Round() => MapFlat(PairOperation.Round, MathF.Round, "Round");

    /// <summary>1 where an element is not a number, else 0.</summary>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor IsNan() => MapFlat(PairOperation.IsNotANumber, value => float.IsNaN(value) ? 1 : 0);

    /// <summary>log(1 + x), exact for small values.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Log1p() => Map("Log1p", PairOperation.LogarithmOfOnePlus, value => (float) Math.Log(1.0 + value), gradient => gradient / (1f + this));

    /// <summary>exp(x) - 1, exact for small values.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Expm1() => Map("Expm1", PairOperation.ExponentialMinusOne, value => (float) (Math.Exp(value) - 1), gradient => gradient * Exp());

    /// <summary>Tangent of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Tan() => Map("Tan", PairOperation.Tangent, MathF.Tan, gradient => gradient / Cos().Square());

    /// <summary>log(1 + exp(x)), without overflow and with the right slope everywhere.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Softplus()
        => Map("Softplus", PairOperation.Softplus, value => (float) (Math.Max(value, 0) + Math.Log(1 + Math.Exp(-Math.Abs((double) value)))), gradient => gradient * Sigmoid());

    /// <summary>Angle of the point (x, y), from -pi to pi.</summary>
    /// <param name="y">Vertical coordinates.</param>
    /// <param name="x">Horizontal coordinates.</param>
    /// <returns>The angles in radians.</returns>
    public static Tensor Atan2(Tensor y, Tensor x) {
        int[] result = Broadcasting.Shape(y.shape, x.shape);
        using OperationStep? step = OperationMeter.Step("Atan2", Kernels.Count(result));
        return Record(CombineOnDevice(PairOperation.Angle, y, x, result) ?? OnProcessor(),
            new Edge(y, gradient => Broadcasting.SumToShape(gradient * x / (x.Square() + y.Square()), y.shape)),
            new Edge(x, gradient => Broadcasting.SumToShape(-(gradient * y) / (x.Square() + y.Square()), x.shape)));

        Tensor OnProcessor() {
            float[] vertical = y.StretchTo(result).data, horizontal = x.StretchTo(result).data, angles = new float[vertical.Length];
            for (int i = 0; i < angles.Length; i++) {
                angles[i] = MathF.Atan2(vertical[i], horizontal[i]);
            }
            return new Tensor(angles, result);
        }
    }

    private static int Wrap(int value, int size) => (value % size + size) % size;
}
