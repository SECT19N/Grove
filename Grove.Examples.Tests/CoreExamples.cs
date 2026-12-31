using System.Numerics;
using Grove.Backends.OpenCl;

namespace Grove.Examples.Tests;

public class CoreExamples : Example {
    [Fact]
    public void TensorBasics() {
        #region Tensor
        Tensor table = Tensor.FromArray([1, 2, 3, 4, 5, 6], 2, 3);  // 2 rows, 3 columns

        Tensor scaled = table * 10 + 1;  // each element: 11, 21, 31, 41, 51, 61
        Tensor perColumn = table.Mean(0);  // 2.5, 3.5, 4.5
        Tensor perRow = table.Sum(1);  // 6, 15
        float total = table.Sum().Item();  // 21, as a normal number
        float[] numbers = table.ToArray();  // back to an array
        #endregion
        Check.Close([11, 21, 31, 41, 51, 61], scaled);
        Check.Close([2.5f, 3.5f, 4.5f], perColumn);
        Check.Close([6, 15], perRow);
        Check.Close(21, total);
        Assert.Equal(6, numbers.Length);
    }

    [Fact]
    public void MatMul() {
        #region Tensor.MatMul
        // Two orders of three products, and the price of each product.
        Tensor orders = Tensor.FromArray([1, 0, 2, 3, 1, 0], 2, 3);
        Tensor prices = Tensor.FromArray([5, 10, 20], 3, 1);

        Tensor totals = orders.MatMul(prices);  // [2, 1]: 45 and 25
        #endregion
        Check.Close([2, 1], [45, 25], totals);
    }

    [Fact]
    public void Reshape() {
        #region Tensor.Reshape
        Tensor row = Tensor.Arange(6);  // 0, 1, 2, 3, 4, 5
        Tensor table = row.Reshape(2, 3);  // rows 0, 1, 2 and 3, 4, 5
        Tensor pairs = row.Reshape(-1, 2);  // -1 is worked out: 3 rows of 2
        #endregion
        Check.Close([2, 3], [0, 1, 2, 3, 4, 5], table);
        Assert.Equal([3, 2], pairs.Shape);
    }

    [Fact]
    public void Permute() {
        #region Tensor.Permute
        // Many programs keep images as height, width, channels. Grove wants the channels first.
        Tensor image = Tensor.Rand(480, 640, 3);
        Tensor channelsFirst = image.Permute(2, 0, 1);  // [3, 480, 640]
        #endregion
        Assert.Equal([3, 480, 640], channelsFirst.Shape);
    }

    [Fact]
    public void Slice() {
        #region Tensor.Slice
        Tensor table = Tensor.Arange(12).Reshape(3, 4);
        Tensor firstRows = table.Slice(0, 0, 2);  // rows 0 and 1; the end is not included
        Tensor lastColumn = table.Slice(1, 3, 4);  // 3, 7, 11
        #endregion
        Assert.Equal([2, 4], firstRows.Shape);
        Check.Close([3, 1], [3, 7, 11], lastColumn);
    }

    [Fact]
    public void Join() {
        #region Tensor.Cat
        Tensor a = Tensor.Zeros(2, 3), b = Tensor.Ones(2, 3);

        Tensor longer = Tensor.Cat(0, a, b);  // [4, 3]: joined along a dimension that exists
        Tensor stacked = Tensor.Stack(0, a, b);  // [2, 2, 3]: a new dimension in front
        #endregion
        Assert.Equal([4, 3], longer.Shape);
        Assert.Equal([2, 2, 3], stacked.Shape);
    }

    [Fact]
    public void Where() {
        #region Tensor.Where
        Tensor values = Tensor.FromArray([-2, 5, -1, 3], 4);
        Tensor noNegatives = Tensor.Where(values.Gt(0), values, Tensor.Zeros(4));  // 0, 5, 0, 3
        #endregion
        Check.Close([0, 5, 0, 3], noNegatives);
    }

    [Fact]
    public void Argmax() {
        #region Tensor.Argmax
        // Scores of 2 samples for 3 classes. The best class of each sample is the prediction.
        Tensor scores = Tensor.FromArray([0.1f, 2.0f, -1.0f, 3.0f, 0.5f, 0.2f], 2, 3);
        Tensor classes = scores.Argmax(1);  // 1, 0
        #endregion
        Check.Close([1, 0], classes);
    }

    [Fact]
    public void TopK() {
        #region Tensor.TopK
        Tensor chances = Tensor.FromArray([0.1f, 0.6f, 0.05f, 0.25f], 4);
        (Tensor values, Tensor indices) = chances.TopK(2);  // 0.6 and 0.25, at places 1 and 3
        #endregion
        Check.Close([0.6f, 0.25f], values);
        Check.Close([1, 3], indices);
    }

    [Fact]
    public void Gather() {
        #region Tensor.Gather
        // From each row, take the score of the right class.
        Tensor scores = Tensor.FromArray([10, 20, 30, 40, 50, 60], 2, 3);
        Tensor labels = Tensor.FromArray([2, 0], 2);
        Tensor picked = scores.Gather(1, labels.Unsqueeze(1));  // 30, 40
        #endregion
        Check.Close([2, 1], [30, 40], picked);
    }

    [Fact]
    public void Backward() {
        #region Tensor.Backward
        Tensor x = Tensor.FromArray([3], 1).TrackGradient();
        Tensor y = x * x + 2 * x;  // 15

        y.Backward();
        float slope = x.Grad!.Item();  // 2x + 2 = 8: y grows 8 times as fast as x here
        #endregion
        Check.Close(8, slope);
    }

    [Fact]
    public void GradientsInTheMiddle() {
        #region Tensor.GradientsOf
        Tensor x = Tensor.FromArray([3], 1).TrackGradient();
        Tensor middle = x * x;  // 9
        Tensor y = 2 * middle;

        Tensor[] slopes = y.GradientsOf(middle, x);  // 2 and 12, and x.Grad stays empty
        #endregion
        Check.Close(2, slopes[0].Item());
        Check.Close(12, slopes[1].Item());
        Assert.Null(x.Grad);
    }

    [Fact]
    public void NoGradient() {
        #region Autograd
        Module model = Networks.Mlp([16], 3);
        Tensor inputs = Tensor.Randn(8, 4);

        using (Autograd.NoGrad()) {
            Tensor scores = model.Forward(inputs);  // nothing is kept for a backward pass
            Console.WriteLine(scores.RequiresGrad);  // False
        }
        #endregion
        using (Autograd.NoGrad()) {
            Assert.False(model.Forward(inputs).RequiresGrad);
        }
        Assert.True(model.Forward(inputs).RequiresGrad);
    }

    [Fact]
    public void Broadcast() {
        #region Broadcasting
        Tensor table = Tensor.Ones(2, 3);
        Tensor perColumn = Tensor.FromArray([1, 2, 3], 3);
        Tensor perRow = Tensor.FromArray([10, 20], 2, 1);

        Tensor sum = table + perColumn + perRow;  // 12, 13, 14 and 22, 23, 24
        int[] shape = Broadcasting.Shape([2, 1], [3]);  // [2, 3]
        #endregion
        Check.Close([12, 13, 14, 22, 23, 24], sum);
        Assert.Equal([2, 3], shape);
    }

    [Fact]
    public void EinsumProducts() {
        #region Einsum
        Tensor a = Tensor.Randn(8, 2, 3), b = Tensor.Randn(8, 3, 4);
        Tensor products = Einsum.Apply("bij,bjk->bik", a, b);  // 8 matrix products at once: [8, 2, 4]

        Tensor square = Tensor.FromArray([1, 2, 3, 4], 2, 2);
        Tensor columnSums = Einsum.Apply("ij->j", square);  // 4, 6: letters missing on the right are summed
        #endregion
        Check.Close(a.MatMul(b).ToArray(), products);
        Check.Close([4, 6], columnSums);
    }

    [Fact]
    public void Equations() {
        #region Linalg
        // 2x + y = 5 and x + 3y = 10
        Tensor factors = Tensor.FromArray([2, 1, 1, 3], 2, 2);
        Tensor right = Tensor.FromArray([5, 10], 2, 1);

        Tensor solution = Linalg.Solve(factors, right);  // x = 1, y = 3
        float determinant = Linalg.Det(factors);  // 5: not 0, so there is exactly one solution
        #endregion
        Check.Close([1, 3], solution);
        Check.Close(5, determinant);
    }

    [Fact]
    public void Spread() {
        #region MathOps
        Tensor table = Tensor.FromArray([1, 10, 2, 20, 3, 30], 3, 2);
        Tensor spread = MathOps.Std(table, 0);  // of each column: 1, 10
        Tensor lengths = MathOps.Norm(Tensor.FromArray([3, 4], 1, 2), 2, 1);  // 5
        #endregion
        Check.Close([1, 10], spread);
        Check.Close([5], lengths);
    }

    [Fact]
    public void RandomChoice() {
        #region RandomOps
        Random random = new(1);
        int[] counts = new int[3];
        for (int i = 0; i < 1000; i++) {
            counts[RandomOps.Multinomial([0.7f, 0.2f, 0.1f], random)]++;
        }
        // counts is about 700, 200 and 100
        #endregion
        Assert.InRange(counts[0], 640, 760);
        Assert.InRange(counts[2], 60, 140);
    }

    [Fact]
    public void Frequencies() {
        #region Signal
        // A tone that swings 8 times within 64 samples.
        Complex[] tone = [.. Enumerable.Range(0, 64).Select(i => new Complex(Math.Sin(2 * Math.PI * 8 * i / 64), 0))];
        Complex[] spectrum = Signal.Fft(tone);

        int strongest = Enumerable.Range(0, 32).MaxBy(i => spectrum[i].Magnitude);  // 8
        #endregion
        Assert.Equal(8, strongest);
    }

    [Fact]
    public void Packed() {
        #region PackedWeights
        Tensor weights = Tensor.Randn(256, 256);  // 262,144 bytes
        PackedWeights packed = PackedWeights.Pack(weights, NumberType.Int8);

        Console.WriteLine(packed.ByteCount);  // about a quarter
        Tensor almostTheSame = packed.Unpack();
        #endregion
        Assert.InRange(packed.ByteCount, 65536, 72000);
        Assert.True((almostTheSame - weights).Abs().Max().Item() < 0.05f);
    }

    [Fact]
    public void UnevenConvolution() {
        #region UnevenConvolution
        // A line of text: the height shrinks to half, but the width stays, so that no letter is lost.
        Tensor line = Tensor.Rand(1, 3, 48, 320), filters = Tensor.Randn(16, 3, 3, 3);
        Tensor smaller = Tensor.Convolve(line, filters, stride: (2, 1), padding: (1, 1), dilation: (1, 1));  // [1, 16, 24, 320]
        #endregion
        Assert.Equal([1, 16, 24, 320], smaller.Shape);
    }

    [Fact]
    public void GraphicsChip() {
        #region Device
        Module model = Networks.Cnn(10);
        Tensor photos = Tensor.Rand(4, 3, 64, 64);

        // Null means the CPU, so this also runs on a computer without a usable chip.
        using (Device.Use(OpenCl.IsAvailable ? OpenCl.Default : null)) {
            Tensor scores = model.Predict(photos);  // [4, 10]
        }
        #endregion
        Assert.Equal([4, 10], model.Predict(photos).Shape);
    }

    [Fact]
    public void WhereTheTimeGoes() {
        #region OperationReport
        Module model = Networks.Cnn(10);
        Tensor photos = Tensor.Rand(4, 3, 64, 64);
        model.Predict(photos);                      // the first run also prepares things

        OperationReport report = OperationReport.Of(() => model.Predict(photos));
        Console.WriteLine(report);                  // a table with runs and milliseconds
        string slowest = report.Operations[0].Name; // such as "Conv"
        #endregion
        Assert.Contains(slowest, report.ToString());
        Assert.Equal(report.Operations.Max(row => row.ProcessorTime), report.Operations[0].ProcessorTime);
    }
}
