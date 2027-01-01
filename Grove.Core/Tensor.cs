namespace Grove.Core;

/// <summary>A multi-dimensional array of numbers, the base type of the library.</summary>
/// <remarks>Everything in Grove takes and returns tensors: images, tables, texts as token ids, and weights. Operations never change a tensor, they return a new one. Shapes are written like [rows, columns], and most layers expect the batch, the number of samples, as the first dimension. More in the <see href="https://sect19n.github.io/Grove/guides/getting-started.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor" /></example>
public sealed partial class Tensor {
    private readonly Storage storage;
    private readonly int[] shape;

    /// <summary>Wraps values without copying them. Neither array may be changed afterwards.</summary>
    /// <param name="data">Elements in row-major order.</param>
    /// <param name="shape">Size of each dimension.</param>
    internal Tensor(float[] data, int[] shape) : this(new Storage(data), shape) { }

    /// <summary>Shares numbers with another tensor, or takes over the result of a device.</summary>
    /// <param name="storage">Elements in row-major order.</param>
    /// <param name="shape">Size of each dimension.</param>
    internal Tensor(Storage storage, int[] shape) {
        this.storage = storage;
        this.shape = shape;
    }

    /// <summary>The elements themselves, for reading only. If a device computed them, the first use copies them.</summary>
    internal float[] Data => storage.Values;

    private float[] data => storage.Values;

    /// <summary>Size of each dimension.</summary>
    public int[] Shape => shape;

    /// <summary>Number of dimensions.</summary>
    public int Rank => shape.Length;

    /// <summary>Size of one dimension.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>The length of that dimension.</returns>
    public int Size(int dim) => shape[Resolve(dim)];

    // Creation
    /// <summary>Tensor filled with 0.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The new tensor.</returns>
    public static Tensor Zeros(params int[] shape) => Filled(0, shape);

    /// <summary>Tensor filled with 1.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The new tensor.</returns>
    public static Tensor Ones(params int[] shape) => Filled(1, shape);

    /// <summary>Tensor filled with one value.</summary>
    /// <param name="value">Value of every element.</param>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The new tensor.</returns>
    public static Tensor Full(float value, params int[] shape) => Filled(value, shape);

    /// <summary>Uniform random values from 0 (included) to 1 (excluded).</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The new tensor.</returns>
    public static Tensor Rand(params int[] shape) => FromRandom(shape, source => source.NextSingle());

    /// <summary>Normal random values with mean 0 and variance 1.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The new tensor.</returns>
    public static Tensor Randn(params int[] shape) => FromRandom(shape, RandomOps.Normal);

    /// <summary>The values 0, 1, ..., n - 1.</summary>
    /// <param name="n">Number of values.</param>
    /// <returns>A vector of length n.</returns>
    public static Tensor Arange(int n) => new([.. Enumerable.Range(0, n).Select(i => (float) i)], [n]);

    /// <summary>Identity matrix.</summary>
    /// <param name="n">Number of rows and columns.</param>
    /// <returns>An n by n matrix.</returns>
    public static Tensor Eye(int n) => Arange(n).Unsqueeze(1).Eq(Arange(n));

    /// <summary>Tensor built from a flat row-major array.</summary>
    /// <param name="data">Element values.</param>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The new tensor.</returns>
    public static Tensor FromArray(float[] data, params int[] shape) => Kernels.Count(shape) == data.Length
        ? new Tensor([.. data], [.. shape])
        : throw new ArgumentException($"{data.Length} values do not fill shape [{string.Join(", ", shape)}].", nameof(data));

    /// <summary>The elements as a flat row-major array.</summary>
    /// <returns>A flat copy of the elements.</returns>
    public float[] ToArray() => [.. data];

    /// <summary>The value of a one-element tensor.</summary>
    /// <returns>The single element.</returns>
    public float Item() => data.Length is 1 ? data[0] : throw new InvalidOperationException($"Item needs one element, the tensor has {data.Length}.");

    // Element-wise operations
    /// <summary>Element-wise addition with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise sum.</returns>
    public static Tensor operator +(Tensor a, Tensor b) => Add(a, b);

    /// <summary>Element-wise addition with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise sum.</returns>
    public static Tensor operator +(Tensor a, float b) => Add(a, Scalar(b));

    /// <summary>Element-wise addition with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise sum.</returns>
    public static Tensor operator +(float a, Tensor b) => Add(Scalar(a), b);

    /// <summary>Element-wise subtraction with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise difference.</returns>
    public static Tensor operator -(Tensor a, Tensor b) => Subtract(a, b);

    /// <summary>Element-wise subtraction with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise difference.</returns>
    public static Tensor operator -(Tensor a, float b) => Subtract(a, Scalar(b));

    /// <summary>Element-wise subtraction with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise difference.</returns>
    public static Tensor operator -(float a, Tensor b) => Subtract(Scalar(a), b);

    /// <summary>Element-wise multiplication with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise product.</returns>
    public static Tensor operator *(Tensor a, Tensor b) => Multiply(a, b);

    /// <summary>Element-wise multiplication with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise product.</returns>
    public static Tensor operator *(Tensor a, float b) => Multiply(a, Scalar(b));

    /// <summary>Element-wise multiplication with broadcasting.</summary>
    /// <param name="a">Left side.</param>
    /// <param name="b">Right side.</param>
    /// <returns>The element-wise product.</returns>
    public static Tensor operator *(float a, Tensor b) => Multiply(Scalar(a), b);

    /// <summary>Element-wise division with broadcasting.</summary>
    /// <param name="a">Numerator.</param>
    /// <param name="b">Denominator.</param>
    /// <returns>The element-wise quotient.</returns>
    public static Tensor operator /(Tensor a, Tensor b) => Divide(a, b);

    /// <summary>Element-wise division with broadcasting.</summary>
    /// <param name="a">Numerator.</param>
    /// <param name="b">Denominator.</param>
    /// <returns>The element-wise quotient.</returns>
    public static Tensor operator /(Tensor a, float b) => Divide(a, Scalar(b));

    /// <summary>Element-wise division with broadcasting.</summary>
    /// <param name="a">Numerator.</param>
    /// <param name="b">Denominator.</param>
    /// <returns>The element-wise quotient.</returns>
    public static Tensor operator /(float a, Tensor b) => Divide(Scalar(a), b);

    /// <summary>Negates every element.</summary>
    /// <param name="a">Tensor to negate.</param>
    /// <returns>A tensor with every sign flipped.</returns>
    public static Tensor operator -(Tensor a) => a * -1f;

    /// <summary>e raised to each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Exp() => ExpOf();

    /// <summary>Natural logarithm of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Log() => LogOf();

    /// <summary>Square root of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Sqrt() => SqrtOf();

    /// <summary>Absolute value of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Abs() {
        using OperationStep? step = OperationMeter.Step("Abs", storage.Length);
        return OperationTrace.Add("Abs", Record(OnDevice(PairOperation.Absolute) ?? new Tensor(Kernels.Unary<AbsOperation>(data), shape), gradient => gradient * Sign()), this);
    }

    /// <summary>Each element raised to a power.</summary>
    /// <param name="p">The exponent.</param>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Pow(float p) => PowOf(p);

    /// <summary>Each element squared.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Square() => this * this;

    /// <summary>-1, 0 or 1 for the sign of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Sign() => MapFlat(PairOperation.Sign, value => value > 0 ? 1 : value < 0 ? -1 : 0, "Sign");

    /// <summary>Sine of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Sin() => Map("Sin", PairOperation.Sine, MathF.Sin, gradient => gradient * Cos());

    /// <summary>Cosine of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Cos() => Map("Cos", PairOperation.Cosine, MathF.Cos, gradient => -(gradient * Sin()));

    /// <summary>Hyperbolic tangent of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Tanh() => TanhOf();

    /// <summary>Sigmoid of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Sigmoid() => SigmoidOf();

    /// <summary>Error function of each element.</summary>
    /// <returns>A tensor of the same shape.</returns>
    public Tensor Erf() => ErfOf(gradient => gradient * (2f / MathF.Sqrt(MathF.PI)) * (-Square()).Exp());

    /// <summary>Limits every element to a range.</summary>
    /// <param name="min">Lowest allowed value.</param>
    /// <param name="max">Highest allowed value.</param>
    /// <returns>A tensor with every element inside the range.</returns>
    public Tensor Clamp(float min, float max) => ClampTo(min, max);

    /// <summary>The larger of each pair of elements.</summary>
    /// <param name="other">Tensor to compare with.</param>
    /// <returns>The element-wise maximum.</returns>
    public Tensor Maximum(Tensor other) => Larger(this, other);

    /// <summary>The smaller of each pair of elements.</summary>
    /// <param name="other">Tensor to compare with.</param>
    /// <returns>The element-wise minimum.</returns>
    public Tensor Minimum(Tensor other) => Smaller(this, other);

    /// <summary>1 where this is greater than other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Gt(Tensor other) => OperationTrace.Add("Greater", Combine<GreaterOperation>("Greater", this, other), this, other);

    /// <summary>1 where this is greater than other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Gt(float other) => OperationTrace.Add("Greater", Combine<GreaterOperation>("Greater", this, Scalar(other)), this, Scalar(other));

    /// <summary>1 where this is greater than or equal to other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Ge(Tensor other) => OperationTrace.Add("GreaterOrEqual", Combine<GreaterOrEqualOperation>("GreaterOrEqual", this, other), this, other);

    /// <summary>1 where this is greater than or equal to other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Ge(float other) => OperationTrace.Add("GreaterOrEqual", Combine<GreaterOrEqualOperation>("GreaterOrEqual", this, Scalar(other)), this, Scalar(other));

    /// <summary>1 where this is less than other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Lt(Tensor other) => OperationTrace.Add("Greater", Combine<GreaterOperation>("Greater", other, this), other, this);

    /// <summary>1 where this is less than other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Lt(float other) => OperationTrace.Add("Greater", Combine<GreaterOperation>("Greater", Scalar(other), this), Scalar(other), this);

    /// <summary>1 where this is less than or equal to other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Le(Tensor other) => OperationTrace.Add("GreaterOrEqual", Combine<GreaterOrEqualOperation>("GreaterOrEqual", other, this), other, this);

    /// <summary>1 where this is less than or equal to other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Le(float other) => OperationTrace.Add("GreaterOrEqual", Combine<GreaterOrEqualOperation>("GreaterOrEqual", Scalar(other), this), Scalar(other), this);

    /// <summary>1 where this equals other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Eq(Tensor other) => OperationTrace.Add("Equal", Combine<EqualOperation>("Equal", this, other), this, other);

    /// <summary>1 where this equals other, else 0.</summary>
    /// <param name="other">Value or tensor to compare with.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public Tensor Eq(float other) => OperationTrace.Add("Equal", Combine<EqualOperation>("Equal", this, Scalar(other)), this, Scalar(other));

    /// <summary>Picks each element from one of two tensors.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Where" /></example>
    /// <param name="cond">Where this is not 0, a is used.</param>
    /// <param name="a">Values used where the condition holds.</param>
    /// <param name="b">Values used elsewhere.</param>
    /// <returns>Elements of a where the condition is set, else elements of b.</returns>
    public static Tensor Where(Tensor cond, Tensor a, Tensor b) => Choose(cond, a, b);

    // Reductions
    /// <summary>Sum of elements.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The sums along the dimension.</returns>
    public Tensor Sum(int dim, bool keepDim = false) => SumAlong(dim, keepDim);

    /// <summary>Sum of elements.</summary>
    /// <returns>A one-element tensor with the total.</returns>
    public Tensor Sum() => SumAll();

    /// <summary>Mean of elements.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The means along the dimension.</returns>
    public Tensor Mean(int dim, bool keepDim = false) => SumAlong(dim, keepDim) / Size(dim);

    /// <summary>Mean of elements.</summary>
    /// <returns>A one-element tensor with the overall mean.</returns>
    public Tensor Mean() => SumAll() / storage.Length;

    /// <summary>Largest element.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The largest values along the dimension.</returns>
    public Tensor Max(int dim, bool keepDim = false) => Extreme(dim, keepDim, largest: true);

    /// <summary>Largest element.</summary>
    /// <returns>A one-element tensor with the largest value.</returns>
    public Tensor Max() => Reshape(-1).Max(0);

    /// <summary>Smallest element.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The smallest values along the dimension.</returns>
    public Tensor Min(int dim, bool keepDim = false) => Extreme(dim, keepDim, largest: false);

    /// <summary>Smallest element.</summary>
    /// <returns>A one-element tensor with the smallest value.</returns>
    public Tensor Min() => Reshape(-1).Min(0);

    /// <summary>Index of the largest element.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Argmax" /></example>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="keepDim">Keep the reduced dimension with size 1.</param>
    /// <returns>The indices of the largest values.</returns>
    public Tensor Argmax(int dim, bool keepDim = false) => ExtremeIndex(dim, keepDim, largest: true);

    /// <summary>The k largest elements and their indices.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.TopK" /></example>
    /// <param name="k">How many to return.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>The largest values and where they were.</returns>
    public (Tensor Values, Tensor Indices) TopK(int k, int dim = -1) => Largest(k, dim);

    /// <summary>Sorted values and the indices they came from.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="descending">Largest first.</param>
    /// <returns>The sorted values and where they were.</returns>
    public (Tensor Values, Tensor Indices) Sort(int dim = -1, bool descending = false) => Sorted(dim, descending);

    // Shape and indexing
    /// <summary>Same elements in a new shape.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Reshape" /></example>
    /// <param name="shape">New sizes. One of them may be -1 to be worked out.</param>
    /// <returns>The reshaped tensor.</returns>
    public Tensor Reshape(params int[] shape) => ReshapeTo(shape);

    /// <summary>Swaps two dimensions.</summary>
    /// <param name="d0">First dimension.</param>
    /// <param name="d1">Second dimension.</param>
    /// <returns>The tensor with the two dimensions swapped.</returns>
    public Tensor Transpose(int d0, int d1) => Swap(d0, d1);

    /// <summary>The last two dimensions swapped.</summary>
    public Tensor T => shape.Length < 2 ? this : Swap(-2, -1);

    /// <summary>Reorders all dimensions.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Permute" /></example>
    /// <param name="dims">Old dimension to place at each new position.</param>
    /// <returns>The reordered tensor.</returns>
    public Tensor Permute(params int[] dims) => Reorder(dims);

    /// <summary>Adds a dimension of size 1.</summary>
    /// <param name="dim">Where to add it.</param>
    /// <returns>The tensor with one more dimension.</returns>
    public Tensor Unsqueeze(int dim) => AddDimension(dim);

    /// <summary>Removes a dimension of size 1.</summary>
    /// <param name="dim">Which one to remove.</param>
    /// <returns>The tensor with one dimension less.</returns>
    public Tensor Squeeze(int dim) => RemoveDimension(dim);

    /// <summary>A range of one dimension.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Slice" /></example>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="start">First index kept.</param>
    /// <param name="end">Index to stop before.</param>
    /// <returns>The selected range, from start up to but not including end.</returns>
    public Tensor Slice(int dim, int start, int end) => Range(dim, start, end);

    /// <summary>Picks elements along a dimension by index.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Gather" /></example>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="index">Which element to take for each output position.</param>
    /// <returns>A tensor shaped like the index.</returns>
    public Tensor Gather(int dim, Tensor index) => PickElements(dim, index);

    /// <summary>Picks whole slices along a dimension.</summary>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="index">Indices of the slices to take.</param>
    /// <returns>The selected slices, in the order of the index.</returns>
    public Tensor IndexSelect(int dim, Tensor index) => PickSlices(dim, index.AsIndices(Size(dim)), index);

    /// <summary>Repeats each element in place along a dimension.</summary>
    /// <param name="repeats">Copies of each element.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>The tensor with the dimension grown by the repeat count.</returns>
    public Tensor RepeatInterleave(int repeats, int dim) => RepeatEach(repeats, dim);

    /// <summary>Joins tensors along one dimension.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.Cat" /></example>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <param name="ts">Tensors to join.</param>
    /// <returns>The joined tensor.</returns>
    public static Tensor Cat(int dim, params Tensor[] ts) => Join(dim, ts);

    // Linear algebra and autograd
    /// <summary>Matrix multiply, batched over leading dimensions.</summary>
    /// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Tensor.MatMul" /></example>
    /// <param name="other">Right side of the multiply.</param>
    /// <returns>The matrix product.</returns>
    public Tensor MatMul(Tensor other) => Product(other);
}
