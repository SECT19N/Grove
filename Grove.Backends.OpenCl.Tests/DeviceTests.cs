using Grove.Generate;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;

namespace Grove.Backends.OpenCl.Tests;

/// <summary>A test that needs a graphics chip. It is skipped on computers without one.</summary>
public sealed class GraphicsFactAttribute : FactAttribute {
    /// <summary>Checks for the chip.</summary>
    public GraphicsFactAttribute() {
        if (!OpenCl.IsAvailable) {
            Skip = "No graphics chip with an OpenCL driver.";
        }
    }
}

/// <summary>Every operation of the device must give what the CPU gives, up to rounding.</summary>
public class DeviceTests {
    private readonly Random random = new(1);

    private float[] Values(int count, float scale = 1, float shift = 0) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * scale + shift)];

    /// <summary>Compares with a tolerance relative to the largest number.</summary>
    private static void Same(float[] expected, float[] actual, double tolerance = 1e-5) {
        double size = Math.Max(1, expected.Length is 0 ? 0 : expected.Max(Math.Abs));
        Check.Close(expected, actual, tolerance * size);
    }

    private static void Same(float[] expected, DeviceArray? actual, double tolerance = 1e-5) {
        Assert.NotNull(actual);
        Same(expected, actual.Read(expected.Length), tolerance);
    }

    private WindowShape RandomWindow() {
        while (true) {
            int kernelHeight = random.Next(1, 6), kernelWidth = random.Next(1, 8), stride = random.Next(1, 4), dilation = random.Next(1, 3), top = random.Next(0, 4), left = random.Next(0, 4);
            int height = random.Next(1, 30), width = random.Next(1, 40);
            int roomHeight = height + 2 * top - dilation * (kernelHeight - 1) - 1, roomWidth = width + 2 * left - dilation * (kernelWidth - 1) - 1;
            if (roomHeight >= 0 && roomWidth >= 0) {
                return new WindowShape(random.Next(1, 20), height, width, random.Next(1, 40), roomHeight / stride + 1, roomWidth / stride + 1, kernelHeight, kernelWidth, top, left, stride, dilation, 1, 1);
            }
        }
    }

    [GraphicsFact]
    public void ConvolutionMatchesTheCpu() {
        for (int round = 0; round < 40; round++) {
            WindowShape shape = RandomWindow();
            int batch = random.Next(1, 6);
            float[] images = Values(batch * shape.Channels * shape.Height * shape.Width), weights = Values(shape.Filters * shape.Terms), gradient = Values(batch * shape.Filters * shape.OutputHeight * shape.OutputWidth);
            Same(ConvolutionKernels.Forward(images, weights, batch, shape), OpenCl.Default.Convolve(new Storage(images), new Storage(weights), batch, shape));
            Same(ConvolutionKernels.InputGradient(gradient, weights, batch, shape), OpenCl.Default.ConvolveInputGradient(new Storage(gradient), new Storage(weights), batch, shape));
            Same(ConvolutionKernels.WeightGradient(images, gradient, batch, shape), OpenCl.Default.ConvolveWeightGradient(new Storage(images), new Storage(gradient), batch, shape));
        }
    }

    [GraphicsFact]
    public void KernelsThatAreTooWideStayOnTheCpu() {
        WindowShape shape = new(1, 20, 40, 1, 20, 22, 1, 19, 0, 0, 1, 1, 1, 1);
        Assert.Null(OpenCl.Default.Convolve(new Storage(Values(800)), new Storage(Values(19)), 1, shape));
    }

    [GraphicsFact]
    public void MatrixProductMatchesTheCpu() {
        foreach ((int rows, int inner, int columns) in new[] { (1, 1, 1), (8, 16, 16), (7, 33, 50), (65, 100, 17), (128, 256, 64) }) {
            float[] left = Values(rows * inner), right = Values(inner * columns);
            Same(Kernels.MatMul(left, [0], right, [0], rows, inner, columns), OpenCl.Default.MatMul(new Storage(left), false, new Storage(right), false, 1, rows, inner, columns));
        }
    }

    [GraphicsFact]
    public void PairsMatchTheCpuForAllBroadcasts() {
        OpenCl device = OpenCl.Default;
        foreach ((int[] first, int[] second) in new (int[], int[])[] { ([4, 5, 6, 7], [4, 5, 6, 7]), ([4, 5, 6, 7], [1, 5, 1, 1]), ([4, 1, 6, 1], [5, 1, 7]), ([3, 4], []), ([1, 9], [8, 1]) }) {
            int[] result = Broadcasting.Shape(first, second);
            float[] a = Values(Kernels.Count(first), 3), b = Values(Kernels.Count(second), 3);
            a[0] = b[0];
            (int[] sizes, int[] aStrides, int[] bStrides) = Kernels.MergeDimensions(result, Kernels.BroadcastStrides(first, result), Kernels.BroadcastStrides(second, result));
            void Compare<TOperation>(PairOperation operation) where TOperation : struct, IBinaryOperation
                => Same(Kernels.Binary<TOperation>(a, first, b, second, result), device.Pair(operation, new Storage(a), new Storage(b), sizes, aStrides, bStrides));
            Compare<AddOperation>(PairOperation.Add);
            Compare<SubtractOperation>(PairOperation.Subtract);
            Compare<MultiplyOperation>(PairOperation.Multiply);
            Compare<DivideOperation>(PairOperation.Divide);
            Compare<LeftOperation>(PairOperation.Left);
            Compare<MaximumOperation>(PairOperation.Maximum);
            Compare<MinimumOperation>(PairOperation.Minimum);
            Compare<GreaterOperation>(PairOperation.Greater);
            Compare<GreaterOrEqualOperation>(PairOperation.GreaterOrEqual);
            Compare<EqualOperation>(PairOperation.Equal);
        }
    }

    [GraphicsFact]
    public void LimitsAndSumsMatchTheCpu() {
        float[] values = Values(20 * 9 * 50, 3), gradient = Values(values.Length);
        values[0] = 0;                                   // a value exactly on the limit has no slope
        Same(Kernels.Clamp(values, 0, 2), OpenCl.Default.Clamp(new Storage(values), 0, 2));
        Same(Kernels.Clamp(values, 0, float.PositiveInfinity), OpenCl.Default.Clamp(new Storage(values), 0, float.PositiveInfinity));
        Same(Kernels.KeepInside(gradient, values, 0, 2), OpenCl.Default.KeepInside(new Storage(gradient), new Storage(values), 0, 2));
        Same(Kernels.Unary<SqrtOperation>([.. values.Select(Math.Abs)]), OpenCl.Default.Pair(PairOperation.Root, new Storage([.. values.Select(Math.Abs)]), new Storage([0]), [values.Length], [1], [0]));
        Same(Kernels.SumMiddle(values, 20, 9, 50), OpenCl.Default.SumMiddle(new Storage(values), 20, 9, 50));
        Same(Kernels.SumMiddle(values, 1000, 9, 1), OpenCl.Default.SumMiddle(new Storage(values), 1000, 9, 1));
    }

    [GraphicsFact]
    public void OneFilterPerChannelMatchesTheCpu() {
        for (int round = 0; round < 40; round++) {
            WindowShape window = RandomWindow(), shape = window with { Channels = window.Channels + 1, Filters = window.Channels + 1, Groups = window.Channels + 1 };
            int batch = random.Next(1, 6);
            float[] images = Values(batch * shape.Channels * shape.Height * shape.Width), weights = Values(shape.Filters * shape.Terms), gradient = Values(batch * shape.Filters * shape.OutputHeight * shape.OutputWidth);
            Same(ConvolutionKernels.Forward(images, weights, batch, shape), OpenCl.Default.Convolve(new Storage(images), new Storage(weights), batch, shape));
            Same(ConvolutionKernels.InputGradient(gradient, weights, batch, shape), OpenCl.Default.ConvolveInputGradient(new Storage(gradient), new Storage(weights), batch, shape));
            Same(ConvolutionKernels.WeightGradient(images, gradient, batch, shape), OpenCl.Default.ConvolveWeightGradient(new Storage(images), new Storage(gradient), batch, shape));
        }
    }

    /// <summary>The usual sizes have faster kernels, which read 16 neighbours at once.</summary>
    [GraphicsFact]
    public void OneFilterPerChannelMatchesTheCpuForTheUsualSizes() {
        foreach (int kernel in new[] { 3, 5 }) {
            foreach (int stride in new[] { 1, 2 }) {
                foreach ((int height, int width) in new[] { (1, 1), (15, 17), (16, 16), (33, 47), (40, 64) }) {
                    int padding = kernel / 2, channels = 7, batch = 3;
                    WindowShape shape = new(channels, height, width, channels, (height + 2 * padding - kernel) / stride + 1, (width + 2 * padding - kernel) / stride + 1, kernel, kernel, padding, padding, stride, 1, 1, channels);
                    CompareConvolution(shape, batch);
                }
            }
        }
    }

    [GraphicsFact]
    public void ConvolutionInGroupsMatchesTheCpu() {
        for (int round = 0; round < 30; round++) {
            WindowShape window = RandomWindow();
            int groups = random.Next(2, 6);
            CompareConvolution(window with { Channels = groups * random.Next(1, 6), Filters = groups * random.Next(1, 20), Groups = groups }, random.Next(1, 4));
        }
    }

    private void CompareConvolution(WindowShape shape, int batch) {
        float[] images = Values(batch * shape.Channels * shape.Height * shape.Width), weights = Values(shape.Filters * shape.Terms), gradient = Values(batch * shape.Filters * shape.OutputHeight * shape.OutputWidth);
        Same(ConvolutionKernels.Forward(images, weights, batch, shape), OpenCl.Default.Convolve(new Storage(images), new Storage(weights), batch, shape));
        Same(ConvolutionKernels.InputGradient(gradient, weights, batch, shape), OpenCl.Default.ConvolveInputGradient(new Storage(gradient), new Storage(weights), batch, shape));
        Same(ConvolutionKernels.WeightGradient(images, gradient, batch, shape), OpenCl.Default.ConvolveWeightGradient(new Storage(images), new Storage(gradient), batch, shape));
    }

    /// <summary>Copies a tensor to the device and forgets the numbers on the processor, as if an operation had just made it there.</summary>
    private static Tensor Remote(Tensor tensor) => new(new Storage(OpenCl.Default.Upload(tensor.ToArray()), Kernels.Count(tensor.Shape)), tensor.Shape);

    /// <summary>Runs a function with inputs on the processor and then on the device. All its steps must run there.</summary>
    private static void SameOnBoth(Func<Tensor[], Tensor> function, double tolerance, params Tensor[] inputs) {
        (float[] Output, float[][] Gradients) Compute(Func<Tensor, Tensor> place) {
            Tensor[] tracked = Array.ConvertAll(inputs, input => place(input).TrackGradient());
            Tensor output = function(tracked), weights = place(Tensor.Arange(Kernels.Count(output.Shape)).Reshape(output.Shape).Sin());
            output.Backward(weights);
            return (output.ToArray(), Array.ConvertAll(tracked, input => input.Grad!.ToArray()));
        }
        (float[] expected, float[][] expectedGradients) = Compute(input => input);
        using IDisposable use = Device.Use(OpenCl.Default);
        (float[] Output, float[][] Gradients) actual = ([], []);
        OperationReport report = OperationReport.Of(() => actual = Compute(Remote));
        Assert.DoesNotContain(report.Operations.SelectMany(row => row.ProcessorRuns), run => run.Reason is "no kernel");
        Same(expected, actual.Output, tolerance);
        for (int i = 0; i < inputs.Length; i++) {
            Same(expectedGradients[i], actual.Gradients[i], tolerance);
        }
    }

    [GraphicsFact]
    public void CurvesMatchTheCpuWithGradients() {
        Tensor.Seed(11);
        Tensor values = 3 * Tensor.Randn(80, 70), positive = values.Abs() + 0.1f;
        foreach (Func<Tensor, Tensor> curve in new Func<Tensor, Tensor>[] {
            x => x.Abs(), x => x.Sin(), x => x.Cos(), x => x.Expm1(), x => x.Softplus(), x => x.Pow(2), x => x.Pow(3), x => x.Exp(), x => x.Tanh(), x => x.Sigmoid()
        }) {
            SameOnBoth(tensors => curve(tensors[0]), 2e-5, values);
        }
        foreach (Func<Tensor, Tensor> curve in new Func<Tensor, Tensor>[] { x => x.Log(), x => x.Log1p(), x => x.Sqrt(), x => x.Pow(0.5f), x => x.Pow(-1.5f), x => (0.1f * x).Tan() }) {
            SameOnBoth(tensors => curve(tensors[0]), 2e-5, positive);
        }
        SameOnBoth(tensors => Tensor.Atan2(tensors[0], tensors[1]), 2e-5, values, Tensor.Randn(70) + 0.01f);
        using IDisposable use = Device.Use(OpenCl.Default);
        foreach (Func<Tensor, Tensor> steps in new Func<Tensor, Tensor>[] { x => x.Floor(), x => x.Ceil(), x => x.Round(), x => x.Sign(), x => x.IsNan() }) {
            float[] halves = [.. Enumerable.Range(0, 5000).Select(i => i is 77 ? float.NaN : (i - 2500) / 2f)];
            float[] expected = steps(Tensor.FromArray(halves, 5000)).ToArray();
            Assert.Equal(expected, steps(Remote(Tensor.FromArray(halves, 5000))).ToArray());
        }
    }

    [GraphicsFact]
    public void CurvesMatchTheCpuAtTheirEdges() {
        float[] special = [0, -0f, 1, -1, float.PositiveInfinity, float.NegativeInfinity, float.NaN, 1e-20f, 100, -100];
        Tensor values = Tensor.FromArray([.. Enumerable.Range(0, 5000).Select(i => special[i % special.Length])], 5000);
        using IDisposable use = Device.Use(OpenCl.Default);
        foreach (Func<Tensor, Tensor> curve in new Func<Tensor, Tensor>[] { x => x.Log(), x => x.Abs(), x => x.Pow(2), x => x.Pow(0.5f), x => x.Sign(), x => x.Softplus(), x => x.Exp(), x => x.Sqrt() }) {
            float[] expected = curve(values).ToArray(), actual = curve(Remote(values)).ToArray();
            for (int i = 0; i < special.Length; i++) {
                Assert.True(expected[i].Equals(actual[i]) || Math.Abs(expected[i] - actual[i]) <= 1e-5 * Math.Abs(expected[i]) + 1e-30, $"{special[i]}: {expected[i]} and {actual[i]}");
            }
        }
    }

    [GraphicsFact]
    public void ChoosingMatchesTheCpuWithGradients() {
        Tensor.Seed(12);
        Tensor condition = Tensor.Rand(8, 1, 40, 40).Gt(0.5f);
        SameOnBoth(tensors => Tensor.Where(condition, tensors[0], tensors[1]), 1e-6, Tensor.Randn(8, 6, 40, 40), Tensor.Randn(6, 1, 40));
        SameOnBoth(tensors => tensors[0].MaskedFill(condition, -5), 1e-6, Tensor.Randn(8, 6, 40, 40));
    }

    [GraphicsFact]
    public void SwappedDimensionsMatchTheCpuWithGradients() {
        Tensor.Seed(13);
        SameOnBoth(tensors => tensors[0].T, 0, Tensor.Randn(70, 90));
        SameOnBoth(tensors => tensors[0].Permute(0, 2, 1, 3), 0, Tensor.Randn(4, 30, 6, 16));
        SameOnBoth(tensors => tensors[0].Permute(3, 1, 0, 2), 0, Tensor.Randn(5, 13, 9, 11));
        SameOnBoth(tensors => tensors[0].Permute(5, 3, 1, 4, 2, 0), 0, Tensor.Randn(3, 4, 5, 6, 7, 8));
        SameOnBoth(tensors => tensors[0] * tensors[1], 1e-5, Tensor.Randn(3, 4, 5, 6, 7, 8), Tensor.Randn(3, 1, 5, 1, 7, 1));
    }

    [GraphicsFact]
    public void ProductsWithABatchMatchTheCpu() {
        foreach ((int lefts, int rights, int rows, int inner, int columns) in new[] { (6, 6, 33, 20, 41), (1, 1, 1, 90, 333), (6, 1, 8, 16, 16), (1, 6, 5, 50, 7), (54, 54, 80, 64, 80) }) {
            int batch = Math.Max(lefts, rights);
            Tensor left = Tensor.Randn(lefts, rows, inner), right = Tensor.Randn(rights, inner, columns);
            float[] expected = left.MatMul(right).ToArray();
            foreach (bool isLeftTurned in new[] { false, true }) {
                foreach (bool isRightTurned in new[] { false, true }) {
                    Storage first = new((isLeftTurned ? left.T : left).ToArray()), second = new((isRightTurned ? right.T : right).ToArray());
                    Same(expected, OpenCl.Default.MatMul(first, isLeftTurned, second, isRightTurned, batch, rows, inner, columns));
                }
            }
        }
        Tensor.Seed(14);
        SameOnBoth(tensors => tensors[0].MatMul(tensors[1]), 1e-4, Tensor.Randn(4, 3, 60, 64), Tensor.Randn(4, 3, 64, 60));
        SameOnBoth(tensors => tensors[0].MatMul(tensors[1]), 1e-4, Tensor.Randn(12, 100, 64), Tensor.Randn(1, 64, 100));
    }

    /// <summary>The same product for every sample would be a mistake in the calling code that only shows in the time it takes.</summary>
    [GraphicsFact]
    public void ABatchOfEqualProductsIsRefused()
        => Assert.Throws<ArgumentException>(() => OpenCl.Default.MatMul(new Storage(Values(64)), false, new Storage(Values(64)), false, 4, 8, 8, 8));

    [GraphicsFact]
    public void DenseLayersWithABatchStartOneProduct() {
        Tensor.Seed(21);
        Dense dense = new(64);
        Tensor input = Tensor.Randn(8, 40, 96);
        dense.Build(input);
        float[] expected = dense.Forward(input).ToArray();
        using IDisposable use = Device.Use(OpenCl.Default);
        float[] actual = [];
        OperationReport report = OperationReport.Of(() => actual = dense.Forward(Remote(input)).ToArray());
        Same(expected, actual, 1e-4);
        Assert.Equal(1, Assert.Single(report.Kernels, row => row.Name is "multiply").Count);
    }

    [GraphicsFact]
    public void SumsOfEverythingMatchTheCpuWithGradients() {
        Tensor.Seed(22);
        SameOnBoth(tensors => (tensors[0] * tensors[0]).Sum(), 1e-5, Tensor.Randn(90, 80));
        SameOnBoth(tensors => tensors[0].Exp().Mean(), 1e-5, Tensor.Randn(3, 7000));
    }

    [GraphicsFact]
    public void SoftmaxMatchesTheCpuWithGradients() {
        Tensor.Seed(15);
        foreach ((int rows, int size) in new[] { (900, 7), (40, 128), (30, 777), (5, 5000) }) {
            SameOnBoth(tensors => Tensor.SoftmaxOverLast(tensors[0], isLogarithm: false), 1e-5, 5 * Tensor.Randn(rows, size));
            SameOnBoth(tensors => Tensor.SoftmaxOverLast(tensors[0], isLogarithm: true), 2e-5, 5 * Tensor.Randn(rows, size) + 300);
        }
        // Attention hides places with minus infinity, here also a whole part of a row.
        float[] scores = Values(4 * 3000);
        for (int i = 0; i < scores.Length; i++) {
            scores[i] = i % 3000 is < 1500 or > 2900 ? float.NegativeInfinity : scores[i];
        }
        float[] expected = Tensor.SoftmaxOverLast(Tensor.FromArray(scores, 4, 3000), false).ToArray();
        Same(expected, OpenCl.Default.Softmax(new Storage(scores), 4, 3000, false));
    }

    [GraphicsFact]
    public void NormsMatchTheCpuWithGradients() {
        Tensor.Seed(16);
        Tensor images = 2 * Tensor.Randn(4, 12, 20, 21) + 5, perChannel = Tensor.Randn(1, 12, 1, 1), shift = Tensor.Randn(1, 12, 1, 1);
        foreach (int groups in new[] { 1, 3, 12 }) {
            SameOnBoth(tensors => Norms.GroupNorm(tensors[0], groups, tensors[1], tensors[2]), 2e-4, images, perChannel, shift);
        }
        foreach (int size in new[] { 50, 576, 2100 }) {
            SameOnBoth(tensors => Norms.LayerNorm(tensors[0], tensors[1], tensors[2]), 2e-4, Tensor.Randn(3, 30, size), Tensor.Randn(size), Tensor.Randn(size));
            SameOnBoth(tensors => Norms.RmsNorm(tensors[0], tensors[1]), 2e-4, Tensor.Randn(3, 30, size) + 1, Tensor.Randn(size));
        }
        using IDisposable use = Device.Use(OpenCl.Default);
        Tensor far = Tensor.Randn(4, 3000) + 1000;
        float[] actual = Norms.LayerNorm(Remote(far), Tensor.Ones(3000), Tensor.Zeros(3000)).ToArray();
        using IDisposable cpu = Device.Use(null);
        Same(Norms.LayerNorm(far, Tensor.Ones(3000), Tensor.Zeros(3000)).ToArray(), actual, 1e-3);
    }

    [GraphicsFact]
    public void PickingMatchesTheCpuWithGradients() {
        Tensor.Seed(17);
        Tensor rows = Tensor.FromArray([.. Enumerable.Range(0, 200).Select(i => (float) (i * 7 % 90))], 200);      // every row several times, and not all of them in order
        SameOnBoth(tensors => tensors[0].IndexSelect(0, rows), 1e-5, Tensor.Randn(100, 64));
        SameOnBoth(tensors => tensors[0].IndexSelect(1, rows), 1e-5, Tensor.Randn(5, 100, 16));
        SameOnBoth(tensors => tensors[0].IndexSelect(2, rows), 1e-5, Tensor.Randn(5, 16, 100));
        SameOnBoth(tensors => tensors[0].Gather(1, rows.Reshape(100, 2)), 1e-5, Tensor.Randn(100, 90));
        SameOnBoth(tensors => tensors[0].Slice(1, 3, 40) + tensors[0].Slice(1, 20, 57), 1e-5, Tensor.Randn(30, 60, 8));
        SameOnBoth(tensors => tensors[0] * 2 + tensors[0].IndexSelect(0, rows).Slice(0, 0, 100), 1e-5, Tensor.Randn(100, 64));
    }

    [GraphicsFact]
    public void LargestAndSmallestValuesMatchTheCpuWithGradients() {
        Tensor.Seed(18);
        Tensor values = (4 * Tensor.Randn(30, 25, 40)).Round();                                                     // rounded, so that equal values appear
        foreach (int dim in new[] { 0, 1, 2 }) {
            SameOnBoth(tensors => tensors[0].Max(dim), 0, values);
            SameOnBoth(tensors => tensors[0].Min(dim, keepDim: true), 0, values);
            float[] expected = values.Argmax(dim).ToArray();
            using IDisposable use = Device.Use(OpenCl.Default);
            Assert.Equal(expected, Remote(values).Argmax(dim).ToArray());
        }
        using IDisposable again = Device.Use(OpenCl.Default);
        Tensor tracked = Remote(values).TrackGradient(), largest = tracked.Max(1);
        using (Device.Use(null)) {
            largest.Sum().Backward();                                                                             // the backward pass then runs on the CPU
            Tensor second = values.TrackGradient();
            second.Max(1).Sum().Backward();
            Assert.Equal(second.Grad!.ToArray(), tracked.Grad!.ToArray());
        }
    }

    [GraphicsFact]
    public void FewLongSumsMatchTheCpu() {
        foreach ((int outer, int size, int inner) in new[] { (1, 5000, 3), (3, 1000, 50), (1, 100003, 1), (7, 65, 9) }) {
            float[] values = Values(outer * size * inner, 3, 1);
            Same(Kernels.SumMiddle(values, outer, size, inner), OpenCl.Default.SumMiddle(new Storage(values), outer, size, inner));
        }
    }

    [GraphicsFact]
    public void PackedWeightsMatchTheUnpackedOnes() {
        Tensor.Seed(19);
        foreach ((int outputs, int inputs) in new[] { (300, 400), (333, 515), (17, 90) }) {
            foreach ((NumberType type, bool outputsLast) in new[] { (NumberType.Int8, false), (NumberType.Int8, true), (NumberType.Int4, false), (NumberType.Nf4, false) }) {
                PackedWeights packed = PackedWeights.Pack(outputsLast ? Tensor.Randn(inputs, outputs) : Tensor.Randn(outputs, inputs), type, outputsLast);
                PackedCodes codes = packed.ForDevice()!;
                Tensor weights = outputsLast ? packed.Unpack() : packed.Unpack().T, input = Tensor.Randn(37, inputs), gradient = Tensor.Randn(37, outputs);
                Same(input.MatMul(weights).ToArray(), OpenCl.Default.MultiplyPacked(input.Numbers, codes, 37, isBack: false), 2e-5);
                Same(gradient.MatMul(weights.T).ToArray(), OpenCl.Default.MultiplyPacked(gradient.Numbers, codes, 37, isBack: true), 2e-5);
            }
        }
    }

    /// <summary>The chip reads the prompt and the processor writes, but packed models write on the chip.</summary>
    [GraphicsFact]
    public void WritesTheSameTextAsTheCpu() {
        foreach (NumberType type in new[] { NumberType.Float32, NumberType.Int8, NumberType.Nf4 }) {
            WriteOnBoth(type);
        }
    }

    private static void WriteOnBoth(NumberType type) {
        Tensor.Seed(24);
        Gpt model = new(200, new TransformerOptions { Features = 256, Heads = 4, Layers = 2, MaxLength = 256 }, modern: true);
        int[] prompt = [.. Enumerable.Range(0, 200).Select(i => i * 37 % 200)];
        GenerationOptions options = new() { MaxTokens = 12, Temperature = 0 };
        model.Forward(Tensor.FromArray([1, 2], 1, 2));
        model.Quantize(type);
        int[] expected = Generator.Generate(model, prompt, new Random(1), options);
        using IDisposable use = Device.Use(OpenCl.Default);
        int[] actual = [];
        OperationReport report = OperationReport.Of(() => actual = Generator.Generate(model, prompt, new Random(1), options));
        Assert.Equal(expected, actual);
        Assert.Equal(12, actual.Length);
        Assert.Contains(report.Kernels, row => row.Name is "multiply" or "multiply_packed");
    }

    [GraphicsFact]
    public void OptimizersMatchTheCpu() {
        Tensor.Seed(20);
        Tensor start = Tensor.Randn(5000);
        Tensor[] gradients = [Tensor.Randn(5000), Tensor.Randn(5000), Tensor.Randn(5000)];
        foreach (Func<Optimizer> create in new Func<Optimizer>[] { () => new Sgd(0.1f), () => new Sgd(0.1f, 0.9f), () => new Sgd(0.1f, 0.9f, nesterov: true), () => new Adagrad(0.1f), () => new RmsProp(0.01f), () => new Lion(0.01f, weightDecay: 0.1f) }) {
            float[] Steps(Func<Tensor, Tensor> place) {
                Parameter weights = new() { Value = place(start) };
                Optimizer optimizer = create();
                foreach (Tensor gradient in gradients) {
                    weights.ZeroGrad();
                    weights.Value.Backward(place(gradient));
                    optimizer.Step([weights]);
                }
                return weights.Value.ToArray();
            }
            float[] expected = Steps(tensor => tensor);
            using IDisposable use = Device.Use(OpenCl.Default);
            Same(expected, Steps(Remote), 2e-5);
        }
    }

    /// <summary>Uploads do not wait for kernels, so they must never get memory that a kernel still reads.</summary>
    [GraphicsFact]
    public void UploadsDoNotDisturbRunningKernels() {
        using IDisposable use = Device.Use(OpenCl.Default);
        Tensor matrix = Tensor.Rand(512, 512) / 256;
        float[] Run(bool isSlow) {
            Tensor state = Remote(matrix), sum = Remote(Tensor.Zeros(512, 512));
            for (int i = 0; i < 300; i++) {
                sum = sum + state.MatMul(matrix) * Tensor.Full(i, 1, 512);                                         // a new upload each time, and much garbage
                if (isSlow) {
                    OpenCl.Default.Finish();
                }
                if (i % 20 is 0) {
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                }
            }
            return sum.ToArray();
        }
        Assert.Equal(Run(isSlow: true), Run(isSlow: false));
    }

    [GraphicsFact]
    public void CurvesAndLongSumsMatchTheCpu() {
        float[] values = Values(3 * 4096, 6);
        float[] On(PairOperation operation) => OpenCl.Default.Pair(operation, new Storage(values), new Storage([0]), [values.Length], [1], [0])!.Read(values.Length);
        Same([.. values.Select(MathF.Exp)], On(PairOperation.Exponential));
        Same([.. values.Select(value => 1 / (1 + MathF.Exp(-value)))], On(PairOperation.Sigmoid));
        Same([.. values.Select(MathF.Tanh)], On(PairOperation.HyperbolicTangent));
        Same(Tensor.FromArray(values, values.Length).Erf().ToArray(), On(PairOperation.ErrorFunction));
        Same(Kernels.SumMiddle(values, 48, 256, 1), OpenCl.Default.SumMiddle(new Storage(values), 48, 256, 1) ?? OpenCl.Default.Upload(Kernels.SumMiddle(values, 48, 256, 1)));
        float[] longer = Values(48 * 1024);
        Same(Kernels.SumMiddle(longer, 48, 1024, 1), OpenCl.Default.SumMiddle(new Storage(longer), 48, 1024, 1));
    }

    /// <summary>Upsampling, joining, cutting and the activation functions stay on the device, also on the way back.</summary>
    [GraphicsFact]
    public void DecoderBlockMatchesTheCpuWithAllGradients() {
        Tensor.Seed(8);
        SameWithGradients(tensors => {
            Tensor small = Tensor.Convolve(tensors[0], tensors[1], 1, 1), large = Tensor.Convolve(tensors[2], tensors[3], 1, 1);
            Tensor joined = Tensor.Cat(1, small.RepeatInterleave(2, 2).RepeatInterleave(2, 3), large);
            joined = joined * joined.Sigmoid();
            return joined.Slice(1, 8, 40).Tanh() + joined.Slice(1, 0, 32).Erf();
        }, 1e-4, Tensor.Randn(8, 16, 32, 32), 0.1f * Tensor.Randn(32, 16, 3, 3), Tensor.Randn(8, 16, 64, 64), 0.1f * Tensor.Randn(16, 16, 3, 3));
    }

    [GraphicsFact]
    public void AdamMatchesTheCpuAndKeepsOldTensors() {
        Tensor.Seed(9);
        Tensor start = Tensor.Randn(5000);
        Tensor[] gradients = [Tensor.Randn(5000), Tensor.Randn(5000), Tensor.Randn(5000)];
        float[][] Steps(bool isRemote) {
            Tensor Place(Tensor tensor) => isRemote ? new Tensor(new Storage(OpenCl.Default.Upload(tensor.ToArray()), 5000), (int[]) [5000]) : tensor;
            Tensor weights = Place(start);
            Tensor? first = null, second = null;
            List<Tensor> all = [weights];
            for (int step = 1; step <= 3; step++) {
                (weights, first, second) = Tensor.AdamStep(weights, Place(gradients[step - 1]), first, second, step, 0.01f, 0.9f, 0.999f, 1e-8f, 0.1f);
                all.AddRange([weights, first, second]);
            }
            return [.. all.Select(tensor => tensor.ToArray())];          // read at the end, so that a changed tensor would show
        }
        float[][] expected = Steps(false);
        using IDisposable use = Device.Use(OpenCl.Default);
        float[][] actual = Steps(true);
        for (int i = 0; i < expected.Length; i++) {
            Same(expected[i], actual[i]);
        }
    }

    [GraphicsFact]
    public void MaxPoolingMatchesTheCpu() {
        for (int round = 0; round < 30; round++) {
            WindowShape shape = RandomWindow();
            if (shape.Dilation != 1 || shape.Top >= shape.KernelHeight || shape.Left >= shape.KernelWidth) {
                continue;
            }
            int planes = random.Next(1, 12);
            float[] images = [.. Values(planes * shape.Height * shape.Width, 4).Select(value => MathF.Round(value))];           // rounded, so that equal values appear
            (float[] expected, int[] places) = ConvolutionKernels.MaxPool(images, planes, shape);
            (DeviceArray values, DeviceArray positions)? pooled = OpenCl.Default.MaxPool(new Storage(images), planes, shape);
            Same(expected, pooled!.Value.values);
            float[] gradient = Values(expected.Length), total = new float[images.Length];
            for (int i = 0; i < places.Length; i++) {
                total[places[i]] += gradient[i];
            }
            Same(total, OpenCl.Default.MaxPoolGradient(new Storage(gradient), pooled.Value.positions, planes, shape));
        }
    }

    /// <summary>Runs a function on the CPU and on the device, and compares the output and the gradients of all inputs.</summary>
    private static void SameWithGradients(Func<Tensor[], Tensor> function, double tolerance, params Tensor[] inputs) {
        (float[] Output, float[][] Gradients) Compute() {
            Tensor[] tracked = Array.ConvertAll(inputs, input => input.TrackGradient());
            Tensor output = function(tracked);
            (output * output).Mean().Backward();
            return (output.ToArray(), Array.ConvertAll(tracked, input => input.Grad!.ToArray()));
        }
        (float[] expected, float[][] expectedGradients) = Compute();
        using IDisposable use = Device.Use(OpenCl.Default);
        (float[] actual, float[][] gradients) = Compute();
        Same(expected, actual, tolerance);
        for (int i = 0; i < gradients.Length; i++) {
            double size = expectedGradients[i].Max(Math.Abs);
            Check.Close(expectedGradients[i], gradients[i], tolerance * size + 1e-12);
        }
    }

    [GraphicsFact]
    public void ResidualBlockMatchesTheCpuWithAllGradients() {
        Tensor.Seed(4);                                  // with some seeds a value lies so close to a kink that rounding sends its gradient elsewhere
        SameWithGradients(tensors => {
            Tensor first = Tensor.Convolve(tensors[0], tensors[1], 1, 1);
            Tensor normal = Tensor.NormalizeBatch(first, tensors[2], tensors[3]).Output.Clamp(0, float.PositiveInfinity);
            Tensor second = Tensor.Convolve(normal, tensors[4], 1, 1) + normal;
            return Tensor.SlidingMax(second, 3, 2, 1).Mean([2, 3]);
        }, 1e-4, Tensor.Randn(8, 16, 48, 48), 0.1f * Tensor.Randn(48, 16, 3, 3), Tensor.Rand(1, 48, 1, 1) + 1f, Tensor.Randn(1, 48, 1, 1), 0.1f * Tensor.Randn(48, 48, 3, 3));
    }

    [GraphicsFact]
    public void BatchNormalizationStaysExactFarFromZero() {
        Tensor.Seed(4);
        using IDisposable use = Device.Use(OpenCl.Default);
        Tensor images = Tensor.Randn(4, 3, 60, 60);
        float[] shifted = [.. images.ToArray().Select(value => value + 1000)];
        Tensor remote = new(new Storage(OpenCl.Default.Upload(shifted), shifted.Length), images.Shape);
        (Tensor output, Tensor mean, Tensor variance) = Tensor.NormalizeBatch(remote, Tensor.Ones(3), Tensor.Zeros(3));
        using IDisposable cpu = Device.Use(null);
        (Tensor expected, Tensor expectedMean, Tensor expectedVariance) = Tensor.NormalizeBatch(Tensor.FromArray(shifted, images.Shape), Tensor.Ones(3), Tensor.Zeros(3));
        Same(expected.ToArray(), output.ToArray(), 1e-4);
        Same(expectedMean.ToArray(), mean.ToArray(), 1e-6);
        Same(expectedVariance.ToArray(), variance.ToArray(), 1e-4);
    }

    [GraphicsFact]
    public void DenseLayersMatchTheCpuWithGradients() {
        Tensor.Seed(5);
        SameWithGradients(tensors => Tensor.MultiplyRows(tensors[0], tensors[1]).MatMul(tensors[2]), 1e-4,
                          Tensor.Randn(300, 400), Tensor.Randn(500, 400), Tensor.Randn(500, 260));
    }

    [GraphicsFact]
    public void ResultsStayReadableAfterTheDeviceIsNoLongerUsed() {
        Tensor.Seed(6);
        Tensor images = Tensor.Randn(4, 32, 64, 64).TrackGradient(), weights = Tensor.Randn(64, 32, 3, 3), output;
        using (Device.Use(OpenCl.Default)) {
            output = Tensor.SlidingMax(Tensor.Convolve(images, weights, 1, 1), 2, 2);
        }
        Assert.Null(Device.Current);
        output.Sum().Backward();                         // the backward pass then runs on the CPU
        float[] actual = images.Grad!.ToArray();
        Tensor again = images.Detach().TrackGradient();
        Tensor.SlidingMax(Tensor.Convolve(again, weights, 1, 1), 2, 2).Sum().Backward();
        Same(again.Grad!.ToArray(), actual, 1e-4);
    }

    [GraphicsFact]
    public void DeviceIsRestoredAndBelongsToOneThread() {
        using (Device.Use(OpenCl.Default)) {
            using (Device.Use(null)) {
                Assert.Null(Device.Current);
            }
            Assert.Same(OpenCl.Default, Device.Current);
            Thread other = new(() => Assert.Null(Device.Current));
            other.Start();
            other.Join();
        }
        Assert.Null(Device.Current);
        Assert.NotEmpty(OpenCl.Default.Name);
    }

    [GraphicsFact]
    public void MemoryIsUsedAgain() {
        using IDisposable use = Device.Use(OpenCl.Default);
        Tensor images = Tensor.Randn(8, 32, 64, 64), weights = Tensor.Randn(32, 32, 3, 3);
        for (int i = 0; i < 1500; i++) {                 // 6 GB in total, far more than the driver would give out
            _ = Tensor.Convolve(images, weights, 1, 1);
        }
        Assert.Equal([8, 32, 64, 64], Tensor.Convolve(images, weights, 1, 1).Shape);
    }

    [GraphicsFact]
    public void NetworkTrainsLikeOnTheCpu() {
        float[] Losses() {
            Tensor.Seed(7);
            Sequential model = new(new Conv2D(32, 3, padding: 1), new BatchNorm(), new Relu(), new MaxPool2D(2), new Conv2D(64, 3, padding: 1), new BatchNorm(), new Relu(), new GlobalAvgPool(), new Dense(4));
            Tensor images = Tensor.Randn(16, 16, 48, 48), wanted = Tensor.Randn(16, 4);
            model.Build(images);
            List<float> losses = [];
            for (int step = 0; step < 8; step++) {
                Tensor loss = (model.Forward(images) - wanted).Square().Mean();
                losses.Add(loss.Item());
                loss.Backward();
                foreach (Parameter parameter in model.Parameters()) {
                    parameter.Value = parameter.Value - 0.05f * parameter.Grad;
                    parameter.ZeroGrad();
                }
            }
            return [.. losses];
        }
        float[] expected = Losses();
        using IDisposable use = Device.Use(OpenCl.Default);
        float[] actual = Losses();
        Assert.True(expected[^1] < 0.8f * expected[0]);
        Check.Close(expected, actual, 0.01);
    }
}
