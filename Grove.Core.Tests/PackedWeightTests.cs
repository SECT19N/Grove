namespace Grove.Core.Tests;

/// <summary>Tests for weights in small number types.</summary>
public class PackedWeightTests {
    static float[] Random(int count, int seed, double size = 1) {
        Random random = new(seed);
        return [.. Enumerable.Range(0, count).Select(_ => (float) (size * (2 * random.NextDouble() - 1)))];
    }

    /// <summary>Each type loses only as much as its bits allow, packing twice changes nothing more, and the bytes can be stored.</summary>
    [Theory]
    [InlineData(NumberType.Float16, 0.0005), InlineData(NumberType.BFloat16, 0.004), InlineData(NumberType.Int8, 0.004), InlineData(NumberType.Int4, 0.13), InlineData(NumberType.Nf4, 0.17), InlineData(NumberType.Ternary, 1)]
    public void KeepsTheValues(NumberType type, double error) {
        foreach (int[] shape in new int[][] { [3, 70], [5, 33], [17, 6], [4, 3, 3, 3], [2, 1], [1, 129] }) {
            foreach (bool outputsLast in new[] { false, true }) {
                Tensor values = Tensor.FromArray(Random(shape.Aggregate(1, (product, size) => product * size), 1), shape);
                PackedWeights packed = PackedWeights.Pack(values, type, outputsLast);
                Tensor back = packed.Unpack();
                Assert.Equal(shape, back.Shape);
                Check.Close(values.ToArray(), back, error);
                Check.Close(back.ToArray(), PackedWeights.Pack(back, type, outputsLast).Unpack(), 1e-6);
                PackedWeights stored = PackedWeights.FromBytes(type, shape, outputsLast, packed.ToBytes(), packed.Scales);
                Assert.Equal(back.ToArray(), stored.Unpack().ToArray());
                Assert.Throws<ArgumentException>(() => PackedWeights.FromBytes(type, shape, outputsLast, [.. packed.ToBytes(), 0], packed.Scales));
            }
        }
    }

    /// <summary>All 65536 half-size floats are read exactly, also the tiny, infinite and undefined ones.</summary>
    [Fact]
    public void ReadsAllHalfFloats() {
        byte[] bytes = [.. Enumerable.Range(0, 65536).SelectMany(i => new[] { (byte) i, (byte) (i >> 8) })];
        float[] values = PackedWeights.FromBytes(NumberType.Float16, [2, 32768], false, bytes, []).Unpack().ToArray();
        for (int i = 0; i < values.Length; i++) {
            Assert.Equal((float) BitConverter.UInt16BitsToHalf((ushort) i), values[i]);
        }
        Tensor special = Tensor.FromArray([float.PositiveInfinity, 0, -0.5f, 1.00390625f, 1.01171875f, 3e38f], 2, 3);
        Assert.Equal([float.PositiveInfinity, 0, -0.5f, 1, 1.015625f], PackedWeights.Pack(special, NumberType.BFloat16).Unpack().ToArray()[..5]);     // halves go to the even neighbour
        Assert.Throws<ArgumentException>(() => PackedWeights.Pack(special, NumberType.Int8));
    }

    /// <summary>The largest value of a block keeps its place, and memory shrinks as promised.</summary>
    [Fact]
    public void Sizes() {
        Tensor values = Tensor.FromArray(Random(64 * 256, 2), 64, 256);
        Dictionary<NumberType, double> bytes = new() { [NumberType.Float16] = 2, [NumberType.BFloat16] = 2, [NumberType.Int8] = 1.04, [NumberType.Int4] = 0.65, [NumberType.Nf4] = 0.58, [NumberType.Ternary] = 0.27 };
        foreach ((NumberType type, double each) in bytes) {
            Assert.InRange(PackedWeights.Pack(values, type).ByteCount / (64 * 256.0), 0.9 * each, each);
        }
        Assert.Throws<ArgumentException>(() => PackedWeights.Pack(values, NumberType.Float32));
        Assert.Throws<ArgumentException>(() => PackedWeights.Pack(Tensor.Ones(4), NumberType.Int8));
    }

    /// <summary>With whole numbers the 8-bit code has nothing to round, so it must match plain loops exactly, at the ends of the ranges too.</summary>
    [Fact]
    public void WholeNumbersMultiplyExactly() {
        Random random = new(3);
        for (int round = 0; round < 60; round++) {
            int rows = random.Next(1, 11), inputs = random.Next(2, 150), outputs = random.Next(1, 40), low = random.Next(0, 256);
            bool outputsLast = random.Next(2) is 0, extreme = round % 3 is 0;
            float[] input = [.. Enumerable.Range(0, rows * inputs).Select(i => (float) (i % inputs is 0 ? -low : i % inputs is 1 ? 255 - low : extreme ? 255 - low : random.Next(256) - low))];
            float[] weights = new float[inputs * outputs];
            for (int i = 0; i < inputs; i++) {
                for (int o = 0; o < outputs; o++) {
                    weights[outputsLast ? i * outputs + o : o * inputs + i] = i is 0 ? 127 : extreme ? 127 : random.Next(-127, 128);
                }
            }
            float[] expected = new float[rows * outputs];
            for (int row = 0; row < rows; row++) {
                for (int o = 0; o < outputs; o++) {
                    long sum = 0;
                    for (int i = 0; i < inputs; i++) {
                        sum += (long) input[row * inputs + i] * (long) weights[outputsLast ? i * outputs + o : o * inputs + i];
                    }
                    expected[row * outputs + o] = sum;
                }
            }
            Parameter parameter = new() { OutputsLast = outputsLast, Value = Tensor.FromArray(weights, outputsLast ? [inputs, outputs] : [outputs, inputs]) };
            parameter.Packed = PackedWeights.Pack(parameter.Value, NumberType.Int8, outputsLast);
            Assert.Equal(expected, parameter.Multiply(Tensor.FromArray(input, rows, inputs)).ToArray());
        }
    }

    /// <summary>The same for filters, compared with the normal convolution.</summary>
    [Fact]
    public void WholeNumbersConvolveExactly() {
        Random random = new(4);
        for (int round = 0; round < 60; round++) {
            int channels = random.Next(1, 6), filters = random.Next(1, 20), kernel = random.Next(1, 5), stride = random.Next(1, 4), dilation = random.Next(1, 3), padding = random.Next(0, 3);
            int height = random.Next(8, 14), width = random.Next(8, 14), batch = round % 10 is 0 ? 40 : random.Next(1, 4);
            float[] input = [.. Enumerable.Range(0, batch * channels * height * width).Select(i => (float) (i % (channels * height * width) is 0 ? -100 : i % (channels * height * width) is 1 ? 155 : random.Next(256) - 100))];
            float[] weights = [.. Enumerable.Range(0, filters * channels * kernel * kernel).Select(i => (float) (i % (channels * kernel * kernel) is 0 ? -127 : random.Next(-127, 128)))];
            Tensor images = Tensor.FromArray(input, batch, channels, height, width);
            Parameter parameter = new() { Value = Tensor.FromArray(weights, filters, channels, kernel, kernel) };
            Tensor expected = Tensor.Convolve(images, parameter.Value, stride, padding, dilation);
            parameter.Packed = PackedWeights.Pack(parameter.Value, NumberType.Int8);
            Assert.Equal(weights, parameter.Value.ToArray());
            if (parameter.Convolve(images, stride, padding, dilation, 1) is Tensor output) {              // null on processors without the instruction
                Assert.Equal(expected.Shape, output.Shape);
                Assert.Equal(expected.ToArray(), output.ToArray());
            }
        }
    }

    /// <summary>Multiplying with packed weights gives the same as unpacking them first, up to the rounding of the inputs. Sizes are random, so that all remainders occur.</summary>
    [Theory]
    [InlineData(NumberType.Float16, 1e-5), InlineData(NumberType.BFloat16, 1e-5), InlineData(NumberType.Int4, 0.012), InlineData(NumberType.Nf4, 0.02), InlineData(NumberType.Ternary, 1e-5)]
    public void MultipliesLikeUnpacked(NumberType type, double error) {
        Random random = new(8);
        for (int round = 0; round < 80; round++) {
            int rows = round % 4 is 0 ? random.Next(1, 90) : random.Next(1, 9), inputs = random.Next(1, 200), outputs = random.Next(1, 150);
            bool outputsLast = random.Next(2) is 0;
            Tensor weights = Tensor.FromArray(Random(inputs * outputs, round), outputsLast ? [inputs, outputs] : [outputs, inputs]), input = Tensor.FromArray(Random(rows * inputs, 100 + round), rows, inputs);
            Parameter parameter = new() { OutputsLast = outputsLast, Value = weights };
            parameter.Packed = PackedWeights.Pack(weights, type, outputsLast);
            Tensor unpacked = parameter.Value;
            // Errors add up like random steps, so they grow with the root of the number of inputs.
            Check.Close(input.MatMul(outputsLast ? unpacked : unpacked.T).ToArray(), parameter.Multiply(input), error * Math.Sqrt(inputs));
        }
    }

    /// <summary>Whole inputs and whole 4-bit weights with scales of 1 leave nothing to round.</summary>
    [Fact]
    public void WholeFourBitNumbersMultiplyExactly() {
        Random random = new(9);
        for (int round = 0; round < 60; round++) {
            int rows = random.Next(1, 40), inputs = random.Next(2, 150), outputs = random.Next(1, 100), low = random.Next(0, 256);
            bool outputsLast = random.Next(2) is 0;
            float[] input = [.. Enumerable.Range(0, rows * inputs).Select(i => (float) (i % inputs is 0 ? -low : i % inputs is 1 ? 255 - low : random.Next(256) - low))];
            // A block that contains -8 has the scale 1.
            float[] weights = [.. Enumerable.Range(0, inputs * outputs).Select(i => (float) (i % (outputsLast ? outputs : inputs) % 32 is 0 ? -8 : random.Next(-8, 8)))];
            Parameter parameter = new() { OutputsLast = outputsLast, Value = Tensor.FromArray(weights, outputsLast ? [inputs, outputs] : [outputs, inputs]) };
            Tensor expected = Tensor.FromArray(input, rows, inputs).MatMul(outputsLast ? parameter.Value : parameter.Value.T);
            parameter.Packed = PackedWeights.Pack(parameter.Value, NumberType.Int4, outputsLast);
            Assert.Equal(expected.ToArray(), parameter.Multiply(Tensor.FromArray(input, rows, inputs)).ToArray());
        }
    }

    /// <summary>Gradients pass through packed weights to the input, and an undefined input does not become a normal number.</summary>
    [Fact]
    public void PackedGradients() {
        foreach (bool outputsLast in new[] { false, true }) {
            Parameter parameter = new() { OutputsLast = outputsLast, Value = Tensor.FromArray(Random(6 * 5, 5), outputsLast ? [5, 6] : [6, 5]) };
            parameter.Packed = PackedWeights.Pack(parameter.Value, NumberType.Int4, outputsLast);
            Assert.False(parameter.IsTrainable);
            parameter.IsTrainable = true;
            Assert.False(parameter.IsTrainable);
            Tensor input = Tensor.FromArray(Random(2 * 3 * 5, 6), 2, 3, 5).TrackGradient(), factor = Tensor.FromArray(Random(2 * 3 * 6, 7), 2, 3, 6), plain = input.Detach().TrackGradient();
            (parameter.Multiply(input) * factor).Sum().Backward();
            (plain.MatMul(outputsLast ? parameter.Value : parameter.Value.T) * factor).Sum().Backward();
            Check.Close(plain.Grad!.ToArray(), input.Grad!, 1e-6);
        }
        Parameter bytes = new() { Value = Tensor.Ones(2, 40) };
        bytes.Packed = PackedWeights.Pack(bytes.Value, NumberType.Int8);
        float[] broken = new float[40];
        broken[7] = float.NaN;
        Assert.All(bytes.Multiply(Tensor.FromArray(broken, 1, 40)).ToArray(), value => Assert.False(float.IsFinite(value)));
    }
}
