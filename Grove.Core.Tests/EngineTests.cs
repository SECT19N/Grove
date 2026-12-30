namespace Grove.Core.Tests;

/// <summary>Tests that every operation passes the right gradient on.</summary>
public class GradientTests {
    /// <summary>Fixed numbers without ties or zeros.</summary>
    static Tensor Input(params int[] shape) {
        int count = shape.Aggregate(1, (product, size) => product * size);
        return Check.Of([.. Enumerable.Range(1, count).Select(i => 1.5f * MathF.Sin(i * 2.3f))], shape);
    }

    /// <summary>Functions of one tensor shaped [2, 3], by name.</summary>
    static readonly Dictionary<string, Func<Tensor, Tensor>> Functions = new() {
        ["add"] = x => x + Input(3), ["add number"] = x => 2f + x, ["subtract"] = x => Input(2, 1) - x, ["broadcast"] = x => Input(4, 2, 3) * x,
        ["multiply"] = x => x * x, ["divide"] = x => x / (Input(3) + 3f), ["divide by"] = x => 1f / (x + 3f), ["negate"] = x => -x,
        ["exp"] = x => x.Exp(), ["log"] = x => (x + 3f).Log(), ["sqrt"] = x => (x + 3f).Sqrt(), ["abs"] = x => x.Abs(),
        ["pow"] = x => (x + 3f).Pow(1.7f), ["square"] = x => x.Square(), ["sin"] = x => x.Sin(), ["cos"] = x => x.Cos(), ["tan"] = x => (x * 0.5f).Tan(),
        ["tanh"] = x => x.Tanh(), ["sigmoid"] = x => x.Sigmoid(), ["erf"] = x => x.Erf(), ["clamp"] = x => x.Clamp(-0.7f, 0.7f),
        ["softplus"] = x => x.Softplus(), ["log1p"] = x => (x + 2f).Log1p(), ["expm1"] = x => x.Expm1(),
        ["atan2 y"] = x => Tensor.Atan2(x, Tensor.Full(2, 3)), ["atan2 x"] = x => Tensor.Atan2(Tensor.Full(2, 3), x),
        ["maximum"] = x => x.Maximum(Tensor.Full(0.1f, 3)), ["minimum"] = x => Tensor.Full(0.1f, 3).Minimum(x),
        ["where"] = x => Tensor.Where(x.Gt(0), x * 2f, x * 3f), ["masked fill"] = x => x.MaskedFill(Check.Of([1, 0, 0], 3), 5),
        ["sum"] = x => x.Sum(), ["sum dim"] = x => x.Sum(0), ["sum dims"] = x => x.Sum([0, 1], keepDim: true), ["mean"] = x => x.Mean(-1, keepDim: true),
        ["max"] = x => x.Max(1), ["min"] = x => x.Min(), ["prod"] = x => x.Prod(1), ["cumsum"] = x => x.CumSum(1),
        ["topk"] = x => x.TopK(2).Values, ["sort"] = x => x.Sort(0).Values,
        ["reshape"] = x => x.Reshape(3, -1), ["transpose"] = x => x.T, ["permute"] = x => x.Unsqueeze(1).Permute(2, 0, 1), ["squeeze"] = x => x.Unsqueeze(0).Squeeze(0),
        ["slice"] = x => x.Slice(1, 1, 3), ["slice twice"] = x => x.Slice(1, 0, 2) * x.Slice(1, 1, 3),
        ["gather"] = x => x.Gather(1, Check.Of([0, 0, 2, 1], 2, 2)), ["index select"] = x => x.IndexSelect(0, Check.Of([1, 1, 0], 3)),
        ["repeat"] = x => x.RepeatInterleave(2, 1), ["cat"] = x => Tensor.Cat(1, x, x * 2f), ["stack"] = x => Tensor.Stack(1, x, x.Exp()),
        ["split"] = x => x.Split(1, 1, 2)[1], ["flip"] = x => x.Flip(1), ["roll"] = x => x.Roll(1, 1), ["tile"] = x => x.Tile(2, 2),
        ["pad"] = x => x.Pad(1, 1, 2), ["pad reflect"] = x => x.Pad(1, 2, 1, PadMode.Reflect), ["pad replicate"] = x => x.Pad(0, 1, 1, PadMode.Replicate),
        ["expand"] = x => x.Unsqueeze(0).Expand(2, -1, -1), ["tril"] = x => x.Tril(), ["triu"] = x => x.Triu(1),
        ["scatter target"] = x => x.ScatterAdd(1, Check.Of([2, 0], 2, 1), Tensor.Ones(2, 1)),
        ["scatter source"] = x => Tensor.Zeros(2, 4).ScatterAdd(1, Check.Of([3, 3, 0, 1, 2, 1], 2, 3), x),
        ["matmul left"] = x => x.MatMul(Input(3, 4)), ["matmul right"] = x => Input(4, 2).MatMul(x), ["matmul wide"] = x => x.MatMul(Input(3, 20)),
        ["matmul batch"] = x => Input(5, 1, 4, 2).MatMul(x), ["matmul vector"] = x => x.MatMul(Input(3)), ["matmul self"] = x => x.MatMul(x.T),
        ["einsum"] = x => Einsum.Apply("ij,kj,k->ik", x, Input(4, 3), Input(4)), ["trace"] = x => Linalg.Trace(x.MatMul(x.T)),
        ["norm"] = x => MathOps.Norm(x, 2, 1), ["logsumexp"] = x => MathOps.LogSumExp(x, 1), ["std"] = x => MathOps.Std(x, 1)
    };

    /// <summary>Names of the checked functions.</summary>
    public static TheoryData<string> Names => new(Functions.Keys);

    /// <summary>The backward pass agrees with measured slopes.</summary>
    /// <param name="name">Function to check.</param>
    [Theory]
    [MemberData(nameof(Names))]
    public void MatchesMeasuredSlope(string name) => Check.Gradient(Functions[name], Input(2, 3));

    /// <summary>A value used twice gets both contributions, and repeated passes add up.</summary>
    [Fact]
    public void GradientsAccumulate() {
        Parameter weight = new() { Value = Check.Of([3], 1) };
        (weight.Value * weight.Value).Sum().Backward();
        Check.Close([6], weight.Grad);
        weight.Value.Sum().Backward();
        Check.Close([7], weight.Grad);
        weight.ZeroGrad();
        Assert.Null(weight.Grad);
    }

    /// <summary>Detached, paused and frozen values get no gradient.</summary>
    [Fact]
    public void TrackingCanBeSwitchedOff() {
        Parameter weight = new() { Value = Tensor.Ones(2) };
        Assert.False(weight.Value.Detach().RequiresGrad);
        using (Autograd.NoGrad()) {
            Assert.False((weight.Value * 2f).RequiresGrad);
        }
        Assert.True((weight.Value * 2f).RequiresGrad);
        weight.IsTrainable = false;
        Assert.False((weight.Value * 2f).RequiresGrad);
        Assert.Throws<InvalidOperationException>(() => weight.Value.Sum().Backward());
    }

    /// <summary>Gradients of chosen tensors match the usual ones, also in the middle, and nothing is stored.</summary>
    [Fact]
    public void GradientsOfChosenTensors() {
        Parameter weight = new() { Value = Check.Of([2, -1], 2), Grad = Check.Of([7, 7], 2) };
        Tensor input = Check.Of([3, 5], 2).TrackGradient(), middle = input * weight.Value, unrelated = Tensor.Ones(3);
        Tensor result = (middle * middle + middle).Sum();                   // the middle is used three times
        Tensor[] gradients = result.GradientsOf(middle, unrelated, input);
        Check.Close([13, -9], gradients[0]);                                // 2 * middle + 1
        Check.Close([3], [0, 0, 0], gradients[1]);
        Check.Close([26, 9], gradients[2]);
        Check.Close([7, 7], weight.Grad!);
        Assert.Null(input.Grad);
        result.Backward();
        Check.Close(input.Grad!.ToArray(), gradients[2]);
        Check.Close([1], result.GradientsOf(result)[0]);
        Assert.Throws<InvalidOperationException>(() => middle.GradientsOf(input));
        Assert.Throws<InvalidOperationException>(() => unrelated.Sum().GradientsOf(unrelated));
    }

    /// <summary>The length of a zero vector has slope 0 instead of NaN.</summary>
    [Fact]
    public void NormOfZeroVectorStaysFinite() {
        Tensor input = Tensor.Zeros(1, 3).TrackGradient();
        MathOps.Norm(input, 2, 1).Sum().Backward();
        Check.Close([0, 0, 0], input.Grad!);
    }

    /// <summary>A very long chain does not overflow the stack.</summary>
    [Fact]
    public void LongChains() {
        Tensor input = Tensor.Ones(1).TrackGradient(), value = input;
        for (int i = 0; i < 50_000; i++) {
            value = value + 0f;
        }
        value.Backward();
        Check.Close([1], input.Grad!);
    }
}

/// <summary>Tests for the values that operations compute.</summary>
public class TensorValueTests {
    /// <summary>Products and both of their gradients equal plain loops for random sizes, so that all remainders of the fast blocks occur. Batches use another way over the threads.</summary>
    [Fact]
    public void ProductsAndGradientsMatchPlainLoops() {
        Random random = new(12);
        for (int round = 0; round < 60; round++) {
            int batch = round % 3 is 0 ? random.Next(2, 40) : 1, rows = random.Next(1, 40), inner = round % 10 is 0 ? random.Next(250, 600) : random.Next(1, 40), columns = round % 7 is 0 ? random.Next(200, 700) : random.Next(1, 60);
            bool isShared = random.Next(2) is 0;
            Tensor.Seed(round);
            Tensor left = Tensor.Randn(batch, rows, inner).TrackGradient(), right = Tensor.Randn(isShared ? [inner, columns] : [batch, inner, columns]).TrackGradient(), wanted = Tensor.Randn(batch, rows, columns);
            Tensor output = left.MatMul(right);
            output.Backward(wanted);
            float[] a = left.ToArray(), b = right.ToArray(), g = wanted.ToArray(), product = new float[batch * rows * columns], leftGradient = new float[a.Length], rightGradient = new float[b.Length];
            for (int i = 0; i < batch; i++) {
                for (int row = 0; row < rows; row++) {
                    for (int k = 0; k < inner; k++) {
                        for (int column = 0; column < columns; column++) {
                            int x = (i * rows + row) * inner + k, y = ((isShared ? 0 : i) * inner + k) * columns + column, z = (i * rows + row) * columns + column;
                            product[z] += a[x] * b[y];
                            leftGradient[x] += g[z] * b[y];
                            rightGradient[y] += a[x] * g[z];
                        }
                    }
                }
            }
            Check.Close([batch, rows, columns], product, output, 1e-3);
            Check.Close(left.Shape, leftGradient, left.Grad!, 1e-3);
            Check.Close(right.Shape, rightGradient, right.Grad!, 2e-3);
            Parameter turned = new() { Value = right.Detach().Reshape(-1, columns).Slice(0, 0, inner).T };
            Check.Close(left.Detach().MatMul(right.Detach().Reshape(-1, columns).Slice(0, 0, inner)).ToArray(), turned.Multiply(left.Detach()), 1e-3);
        }
    }

    /// <summary>All matrix multiply paths agree with the plain triple loop.</summary>
    /// <param name="rows">Rows of the left side.</param>
    /// <param name="inner">Shared size.</param>
    /// <param name="columns">Columns of the right side.</param>
    [Theory]
    [InlineData(1, 1, 1)] [InlineData(3, 5, 2)] [InlineData(7, 9, 33)] [InlineData(130, 300, 70)] [InlineData(200, 90, 3)]
    public void MatMulMatchesPlainLoop(int rows, int inner, int columns) {
        Tensor left = Tensor.Randn(2, rows, inner), right = Tensor.Randn(2, inner, columns);
        float[] a = left.ToArray(), b = right.ToArray(), expected = new float[2 * rows * columns];
        for (int batch = 0; batch < 2; batch++) {
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < columns; column++) {
                    double sum = 0;
                    for (int k = 0; k < inner; k++) {
                        sum += (double) a[(batch * rows + row) * inner + k] * b[(batch * inner + k) * columns + column];
                    }
                    expected[(batch * rows + row) * columns + column] = (float) sum;
                }
            }
        }
        Check.Close([2, rows, columns], expected, left.MatMul(right), 1e-3);
    }

    /// <summary>Large tensors, which run on several threads, give the same values as small ones.</summary>
    [Fact]
    public void ThreadedLoopsMatch() {
        Tensor large = Tensor.Randn(300, 40, 30), offset = Tensor.Randn(40, 1);
        Tensor result = (large * offset).Permute(2, 0, 1);
        Tensor small = (large.Slice(0, 123, 124) * offset).Permute(2, 0, 1);
        Check.Close(small.ToArray(), result.Slice(1, 123, 124));
        Check.Close(large.ToArray().Sum(value => (double) value), large.Sum().Item(), 1e-1);
        Check.Close(large.Slice(1, 7, 8).Sum(0).ToArray(), large.Sum(0).Slice(0, 7, 8), 1e-3);
    }

    /// <summary>Values at the ends of the range survive the vectorized functions.</summary>
    [Fact]
    public void ExtremeValues() {
        Tensor input = Tensor.Full(float.NegativeInfinity, 20);
        Check.Close(new float[20], input.Exp());
        Check.Close(new float[20], Tensor.Full(-200, 20).Sigmoid());
        Assert.All(Tensor.Zeros(20).Log().ToArray(), value => Assert.True(float.IsNegativeInfinity(value)));
    }

    /// <summary>Shape operations.</summary>
    [Fact]
    public void ShapeOperations() {
        Tensor input = Tensor.Arange(4);
        Check.Close([3, 2, 1, 0], input.Flip(0));
        Check.Close([3, 0, 1, 2], input.Roll(1, 0));
        Check.Close([2, 1, 0, 1, 2, 3, 2], input.Pad(0, 2, 1, PadMode.Reflect));
        Check.Close([0, 0, 0, 1, 2, 3, 3], input.Pad(0, 2, 1, PadMode.Replicate));
        Check.Close([9, 0, 1, 2, 3], input.Pad(0, 1, 0, value: 9));
        Assert.Equal([2, 2], Array.ConvertAll(input.Chunk(2), part => part.Size(0)));
        Assert.Equal([2, 4], Tensor.Stack(0, input, input).Shape);
        Check.Close([1, 0, 1, 1], Tensor.Ones(2, 2).Tril());
        Check.Close([0, 1, 0, 0], Tensor.Ones(2, 2).Triu(1));
        Check.Close([2, 3], [0, 0, 1, 1, 0, 0], Check.Of([2, 0], 2).OneHot(3));
    }

    /// <summary>Order, products and rounding.</summary>
    [Fact]
    public void OrderAndRounding() {
        Tensor input = Check.Of([2, -1, 2, 0.5f], 4);
        Check.Close([1], input.Argmin(0));
        Check.Close([0, 2, 3, 1], input.Argsort(descending: true));     // ties keep their order
        Check.Close([-2], input.Prod(0));
        Check.Close([2, 1, 3, 3.5f], input.CumSum(0));
        Check.Close([1, 2, 2], Check.Of([1.2f, 1.7f, 2.5f], 3).Round());
        Check.Close([0, 0.5f, 1], Tensor.Linspace(0, 1, 3));
        Check.Close([0, 1], Check.Of([1, float.NaN], 2).IsNan());
    }

    /// <summary>Wrong shapes and indices raise an error.</summary>
    [Fact]
    public void BadArgumentsThrow() {
        Assert.Throws<ArgumentException>(() => Tensor.FromArray([1, 2], 3));
        Assert.Throws<ArgumentException>(() => Tensor.Ones(2, 3).MatMul(Tensor.Ones(2, 3)));
        Assert.Throws<ArgumentException>(() => Tensor.Ones(4).Reshape(3, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => Tensor.Ones(3).IndexSelect(0, Check.Of([3], 1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => Tensor.Ones(3).Slice(0, 2, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => Tensor.Ones(3).Sum(1));
    }

    /// <summary>The same seed repeats the same numbers, and the caller's arrays stay separate.</summary>
    [Fact]
    public void SeedAndCopies() {
        float[] source = [1, 2];
        Tensor tensor = Tensor.FromArray(source, 2);
        source[0] = 9;
        tensor.ToArray()[1] = 9;
        Check.Close([1, 2], tensor);
        Tensor.Seed(5);
        float[] first = Tensor.Randn(4).ToArray();
        Assert.NotEqual(first, Tensor.Randn(4).ToArray());
        Tensor.Seed(5);
        Assert.Equal(first, Tensor.Randn(4).ToArray());
    }

    /// <summary>Patterns with a sum, a transpose and an outer product.</summary>
    [Fact]
    public void EinsumPatterns() {
        Tensor matrix = Check.Of([1, 2, 3, 4], 2, 2);
        Check.Close([10], Einsum.Apply("ij->", matrix));
        Check.Close([1, 3, 2, 4], Einsum.Apply("ij->ji", matrix));
        Check.Close([1, 2, 2, 4], Einsum.Apply("i,j->ij", Check.Of([1, 2], 2), Check.Of([1, 2], 2)));
        Assert.Throws<ArgumentException>(() => Einsum.Apply("ij,jk", matrix, matrix));
    }
}

/// <summary>Tests for matrix routines.</summary>
public class LinalgTests {
    /// <summary>QR gives orthogonal columns and multiplies back to the input.</summary>
    /// <param name="rows">Number of rows.</param>
    /// <param name="columns">Number of columns.</param>
    [Theory]
    [InlineData(6, 4)] [InlineData(4, 4)] [InlineData(3, 5)]
    public void Qr(int rows, int columns) {
        Tensor input = Tensor.Randn(rows, columns);
        (Tensor q, Tensor r) = Linalg.Qr(input);
        Check.Close(input.ToArray(), q.MatMul(r));
        Check.Close(Tensor.Eye(Math.Min(rows, columns)).ToArray(), q.T.MatMul(q));
    }

    /// <summary>The singular value decomposition multiplies back to the input.</summary>
    /// <param name="rows">Number of rows.</param>
    /// <param name="columns">Number of columns.</param>
    [Theory]
    [InlineData(6, 4)] [InlineData(3, 5)]
    public void Svd(int rows, int columns) {
        Tensor input = Tensor.Randn(rows, columns);
        (Tensor u, Tensor s, Tensor v) = Linalg.Svd(input);
        Check.Close(input.ToArray(), (u * s).MatMul(v.T));
        Check.Close(s.ToArray(), s.Sort(descending: true).Values);
    }

    /// <summary>Eigenvectors, roots, factors and inverses satisfy their definitions.</summary>
    [Fact]
    public void SymmetricMatrices() {
        Tensor half = Tensor.Randn(5, 5), matrix = half.MatMul(half.T) + Tensor.Eye(5);
        (Tensor values, Tensor vectors) = Linalg.Eigh(matrix);
        Check.Close((vectors * values).ToArray(), matrix.MatMul(vectors), 1e-3);
        Tensor root = Linalg.SqrtPsd(matrix), lower = Linalg.Cholesky(matrix);
        Check.Close(matrix.ToArray(), root.MatMul(root), 1e-3);
        Check.Close(matrix.ToArray(), lower.MatMul(lower.T), 1e-3);
        Check.Close(Tensor.Eye(5).ToArray(), matrix.MatMul(Linalg.Inverse(matrix)), 1e-3);
    }

    /// <summary>Solving, determinants and matrices without an inverse.</summary>
    [Fact]
    public void SolveAndDet() {
        Tensor matrix = Check.Of([0, 2, 1, 1], 2, 2);          // needs a row swap
        Check.Close([1, 2], Linalg.Solve(matrix, Check.Of([4, 3], 2)));
        Check.Close(-2, Linalg.Det(matrix));
        Check.Close(0, Linalg.Det(Tensor.Ones(2, 2)));
        Assert.Throws<ArgumentException>(() => Linalg.Inverse(Tensor.Ones(2, 2)));
        Assert.Throws<ArgumentException>(() => Linalg.Cholesky(-Tensor.Eye(2)));
    }

    /// <summary>Batch normalization in one step equals the formula written out, including all gradients.</summary>
    [Theory]
    [InlineData(6, 3, 5, 7), InlineData(16, 8, 32, 32), InlineData(40, 5, 1, 1), InlineData(1, 2, 3, 3)]
    public void NormalizeBatchEqualsTheFormula(int batch, int channels, int height, int width) {
        Tensor.Seed(12);
        Tensor values = Tensor.Randn(batch, channels, height, width) * 3f + 2f, weights = Tensor.Randn(batch, channels, height, width);
        Tensor scales = Tensor.Randn(1, channels, 1, 1), shifts = Tensor.Randn(1, channels, 1, 1);
        float[][] Run(bool fast) {
            Tensor input = values.TrackGradient(), scale = scales.TrackGradient(), shift = shifts.TrackGradient();
            Tensor mean = input.Mean([0, 2, 3], true), variance = (input - mean).Square().Mean([0, 2, 3], true);
            Tensor output = fast ? Tensor.NormalizeBatch(input, scale, shift).Output : (input - mean) / (variance + 1e-5f).Sqrt() * scale + shift;
            (output * weights).Sum().Backward();
            return [output.ToArray(), input.Grad!.ToArray(), scale.Grad!.ToArray(), shift.Grad!.ToArray()];
        }
        foreach ((float[] expected, float[] actual) in Run(false).Zip(Run(true))) {
            Check.Close(expected, actual, 1e-3);
        }
    }

    /// <summary>Limiting works on whole vectors and on the rest, and undefined numbers stay visible.</summary>
    [Fact]
    public void ClampOnLongInputs() {
        Tensor input = Tensor.FromArray([.. Enumerable.Range(0, 35).Select(i => i - 17f)], 35).TrackGradient();
        Tensor output = input.Clamp(-3, 5);
        output.Sum().Backward();
        for (int i = 0; i < 35; i++) {
            Assert.Equal(Math.Clamp(i - 17f, -3, 5), output.ToArray()[i]);
            Assert.Equal(i - 17 is > -3 and < 5 ? 1 : 0, input.Grad!.ToArray()[i]);
        }
        Assert.All(Tensor.Full(float.NaN, 20).Clamp(0, 1).ToArray(), value => Assert.True(float.IsNaN(value)));
    }
}
