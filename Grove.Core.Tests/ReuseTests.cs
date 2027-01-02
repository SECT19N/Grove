using System.Reflection;

namespace Grove.Core.Tests;

/// <summary>Arrays of finished gradients are used again. Nothing that somebody can still read may change by that.</summary>
public class ReuseTests {
    /// <summary>A little of everything that passes gradients: shared inputs, views, broadcasts, slices, joins, products, norms and convolutions.</summary>
    private static Tensor Mixed(Tensor input, Tensor weights) {
        Tensor hidden = input.MatMul(weights), twice = hidden + hidden, turned = twice.T.Reshape(hidden.Shape) * hidden;
        Tensor joined = Tensor.Cat(0, turned.Slice(0, 0, 20), hidden.Slice(0, 10, 40), input + 1f);
        Tensor picked = joined.IndexSelect(0, Tensor.Arange(30)).Sigmoid() * joined.Slice(0, 30, 60).Clamp(-1, 1);
        Tensor normal = Tensor.NormalizeRows(picked, 40, isCentered: true, 1e-5f, "Norm"), probabilities = Tensor.SoftmaxOverLast(normal, isLogarithm: false);
        Tensor images = Tensor.Convolve(Tensor.TimesSigmoid(probabilities).Reshape(1, 1, 30, 40), weights.Slice(0, 0, 3).Slice(1, 0, 3).Reshape(1, 1, 3, 3), padding: 1);
        return (Tensor.SlidingMax(images, 2, 2).Sum(3).Square().Mean() + (weights / (input.Square() + 1f)).Mean(0).Sum() + hidden.Max(1).Mean()).Exp();
    }

    private static float[][] Train(Tensor input, int steps, bool reuse) {
        bool before = Arrays.IsOn;
        Arrays.IsOn = reuse;
        try {
            Tensor weights = Tensor.FromArray([.. Enumerable.Range(0, 1600).Select(i => 0.1f * MathF.Sin(i))], 40, 40);
            List<float[]> results = [];
            for (int i = 0; i < steps; i++) {
                Tensor own = weights.TrackGradient(), tracked = input.TrackGradient(), loss = Mixed(tracked, own);
                loss.Backward();
                results.AddRange([loss.ToArray(), own.Grad!.ToArray(), tracked.Grad!.ToArray()]);
                weights -= 0.01f * own.Grad;
            }
            return [.. results];
        } finally {
            Arrays.IsOn = before;
        }
    }

    [Fact]
    public void ReuseChangesNoResult() {
        Tensor.Seed(1);
        Tensor input = Tensor.Randn(40, 40);
        float[][] expected = Train(input, 4, reuse: false);
        Assert.Equal(expected, Train(input, 4, reuse: true));
        Assert.True(Arrays.FreeBytes > 0, "Nothing came back, so this test shows nothing.");
        bool before = Arrays.IsChecking;
        Arrays.IsChecking = true;                                // other tests may run with it too, which does not change their results
        try {
            Assert.Equal(expected, Train(input, 4, reuse: true));
        } finally {
            Arrays.IsChecking = before;
        }
    }

    [Fact]
    public void OldTensorsKeepTheirValues() {
        Tensor.Seed(2);
        List<(Tensor Tensor, float[] Values)> old = [];
        Tensor Keep(Tensor tensor) {
            old.Add((tensor, tensor.ToArray()));
            return tensor;
        }
        Tensor weights = Keep(Tensor.Randn(40, 40));
        for (int i = 0; i < 6; i++) {
            Tensor own = weights.TrackGradient(), input = Keep(Tensor.Randn(40, 40)).TrackGradient();
            Tensor hidden = Keep(input.MatMul(own)), view = Keep(hidden.Reshape(1600)), part = Keep(hidden.Slice(0, 3, 30)), cut = Keep(hidden.Detach());
            Tensor slope = Keep(Tensor.Randn(40, 40));
            Keep((hidden * cut).Square() + Keep(view.Reshape(40, 40)).Exp() + part.Sum()).Backward(slope);
            Keep(own.Grad!);
            Keep(input.Grad!);
            Keep(own.Grad!.Reshape(1600));
            weights = Keep(weights - 0.001f * own.Grad!);
        }
        Assert.All(old, entry => Assert.Equal(entry.Values, entry.Tensor.ToArray()));
    }

    /// <summary>A sum passes its gradient on as it is, so the gradients of both inputs are one array.</summary>
    [Fact]
    public void GradientsThatShareAnArrayStay() {
        Tensor first = Tensor.Randn(30, 30).TrackGradient(), second = Tensor.Randn(30, 30).TrackGradient(), middle = Tensor.Randn(30, 30).TrackGradient();
        Tensor inner = middle.Exp() * 2f;
        ((first + second + inner) * 3f).Sum().Backward();
        float[] expected = [.. Enumerable.Repeat(3f, 900)];
        for (int i = 0; i < 3; i++) {
            (Tensor.Randn(30, 30).TrackGradient().Exp() * 5f).Square().Sum().Backward();
        }
        Assert.Equal(expected, first.Grad!.ToArray());
        Assert.Equal(expected, second.Grad!.ToArray());
        Check.Close((6f * middle.Exp()).ToArray(), middle.Grad!, 1e-4);
    }

    [Fact]
    public void AGivenGradientStays() {
        Tensor given = Tensor.Randn(30, 30), tracked = Tensor.Randn(30, 30).TrackGradient();
        float[] values = given.ToArray();
        (tracked + tracked + tracked * 2f).Backward(given);
        tracked.Exp().Sum().Backward();
        Assert.Equal(values, given.ToArray());
    }

    /// <summary>A result can be walked through several times, and gradients of tensors in the middle can be asked for.</summary>
    [Fact]
    public void SeveralPassesThroughOneResult() {
        Tensor.Seed(3);
        Tensor input = Tensor.Randn(40, 40), weights = Tensor.Randn(40, 40) * 0.1f, tracked = input.TrackGradient();
        Tensor hidden = tracked.MatMul(weights), other = hidden.Sigmoid(), loss = (other * hidden).Square().Mean();
        Tensor[] first = loss.GradientsOf(hidden, other, tracked), second = loss.GradientsOf(hidden, other, tracked);
        float[][] values = Array.ConvertAll(first, tensor => tensor.ToArray());
        loss.Backward();
        float[] once = tracked.Grad!.ToArray();
        loss.Backward();
        Assert.Equal(values, Array.ConvertAll(first, tensor => tensor.ToArray()));
        Assert.Equal(values, Array.ConvertAll(second, tensor => tensor.ToArray()));
        Assert.Equal(values[2], once);
        Check.Close([.. once.Select(value => 2 * value)], tracked.Grad!, 1e-6);
    }

    [Fact]
    public void ThreadsDoNotShareArrays() {
        Tensor.Seed(4);
        Tensor[] inputs = [.. Enumerable.Range(0, 6).Select(_ => Tensor.Randn(40, 40))];
        float[][][] expected = Array.ConvertAll(inputs, input => Train(input, 3, reuse: false)), actual = new float[inputs.Length][][];
        Thread[] threads = [.. inputs.Select((input, i) => new Thread(() => actual[i] = Train(input, 3, reuse: true)))];
        Array.ForEach(threads, thread => thread.Start());
        Array.ForEach(threads, thread => thread.Join());
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void AnErrorInABackwardPassLeavesNothingBehind() {
        Tensor.Seed(5);
        Tensor input = Tensor.Randn(40, 40), tracked = input.TrackGradient();
        float[][] expected = Train(input, 2, reuse: false);
        Tensor broken = Tensor.WithoutGradient(tracked.Exp(), "broken", tracked);
        Assert.Throws<NotSupportedException>(() => (broken * 2f).Square().Sum().Backward());
        Assert.Equal(expected, Train(input, 2, reuse: true));
    }

    /// <summary>Sizes that no longer appear must not stay in memory.</summary>
    [Fact]
    public void ArraysThatAreNotNeededGo() {
        Arrays.Clear();
        void Step(int size) => (Tensor.Ones(size, size).TrackGradient().Exp() * 2f).Exp().Square().Sum().Backward();
        Step(500);
        Assert.InRange(Arrays.FreeBytes, 500 * 500 * 4, 10 * 500 * 500 * 4);
        for (int i = 0; i < 3; i++) {
            Step(20);
        }
        Assert.InRange(Arrays.FreeBytes, 1, 10 * 20 * 20 * 4);
        long steady = Arrays.FreeBytes;
        for (int i = 0; i < 10; i++) {
            Step(20);
        }
        Assert.Equal(steady, Arrays.FreeBytes);
        Arrays.Clear();
        Assert.Equal(0, Arrays.FreeBytes);
    }

    [Fact]
    public void AStepCreatesLess() {
        Tensor.Seed(6);
        Tensor input = Tensor.Randn(200, 200).TrackGradient();
        long Bytes(bool reuse) {
            Arrays.IsOn = reuse;
            try {
                long created = 0;
                for (int i = 0; i < 3; i++) {
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    ((input.Exp() * 2f + input).Sigmoid() * 0.5f).Square().Sum().Backward();
                    created = GC.GetAllocatedBytesForCurrentThread() - before;
                }
                return created;
            } finally {
                Arrays.IsOn = true;
            }
        }
        long without = Bytes(false), with = Bytes(true);
        Assert.True(with < 0.6 * without, $"{with} bytes with reuse, {without} without.");
    }

    /// <summary>Gradient functions exist only in this library. Reuse depends on it, because one from outside could keep an array.</summary>
    [Fact]
    public void GradientFunctionsCannotComeFromOutside() {
        Assembly core = typeof(Tensor).Assembly;
        Assert.False(core.GetType("Grove.Core.Edge", throwOnError: true)!.IsVisible);
        Assert.DoesNotContain(typeof(Tensor).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance),
            method => method.GetParameters().Any(parameter => parameter.ParameterType == typeof(Func<Tensor, Tensor>)));
    }
}
