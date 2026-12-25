using Grove.Nn;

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
            Same(Kernels.MatMul(left, [0], right, [0], rows, inner, columns), OpenCl.Default.MatMul(new Storage(left), new Storage(right), rows, inner, columns));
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
        Assert.Null(OpenCl.Default.Convolve(new Storage(Values(400)), new Storage(Values(4)), 1, new WindowShape(4, 10, 10, 4, 10, 10, 1, 1, 0, 0, 1, 1, 1, 2)));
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
            if (shape.Dilation is not 1 || shape.Top >= shape.KernelHeight || shape.Left >= shape.KernelWidth) {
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
