namespace Grove.TestSupport;

/// <summary>Assertions shared by the tests.</summary>
public static class Check {
    /// <summary>Builds a tensor for a test.</summary>
    /// <param name="data">Elements in row-major order.</param>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The tensor.</returns>
    public static Tensor Of(float[] data, params int[] shape) => Tensor.FromArray(data, shape);

    /// <summary>Builds a parameter with a known gradient.</summary>
    /// <param name="value">Weight values.</param>
    /// <param name="grad">Gradient values.</param>
    /// <param name="shape">Shape of both.</param>
    /// <returns>The parameter.</returns>
    public static Parameter Param(float[] value, float[] grad, params int[] shape)
        => new() { Value = Of(value, shape), Grad = Of(grad, shape) };

    /// <summary>Fails the test if two numbers differ by more than the tolerance.</summary>
    /// <param name="expected">Wanted value.</param>
    /// <param name="actual">Value to check.</param>
    /// <param name="tol">Largest allowed difference.</param>
    public static void Close(double expected, double actual, double tol = 1e-4) {
        if (double.IsInfinity(expected) || double.IsNaN(expected)) {
            Assert.Equal(expected, actual);
        } else {
            Assert.True(Math.Abs(expected - actual) <= tol, $"expected {expected}, got {actual}");
        }
    }

    /// <summary>Compares two arrays element by element.</summary>
    /// <param name="expected">Wanted values.</param>
    /// <param name="actual">Values to check.</param>
    /// <param name="tol">Largest allowed difference.</param>
    public static void Close(float[] expected, float[] actual, double tol = 1e-4) {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) {
            Close(expected[i], actual[i], tol);
        }
    }

    /// <summary>Compares a tensor with expected values.</summary>
    /// <param name="expected">Wanted values in row-major order.</param>
    /// <param name="actual">Tensor to check.</param>
    /// <param name="tol">Largest allowed difference.</param>
    public static void Close(float[] expected, Tensor actual, double tol = 1e-4) => Close(expected, actual.ToArray(), tol);

    /// <summary>Compares the shape and values of a tensor.</summary>
    /// <param name="shape">Wanted shape.</param>
    /// <param name="expected">Wanted values in row-major order.</param>
    /// <param name="actual">Tensor to check.</param>
    /// <param name="tol">Largest allowed difference.</param>
    public static void Close(int[] shape, float[] expected, Tensor actual, double tol = 1e-4) {
        Assert.Equal(shape, actual.Shape);
        Close(expected, actual.ToArray(), tol);
    }

    /// <summary>Compares the backward pass of a function with slopes measured by moving each input element.</summary>
    /// <param name="function">Function to check. It must return the same result every time.</param>
    /// <param name="input">Point to check. Keep it away from kinks.</param>
    /// <param name="tol">Largest allowed error, relative for slopes above 1.</param>
    /// <param name="step">Distance moved up and down.</param>
    public static void Gradient(Func<Tensor, Tensor> function, Tensor input, double tol = 1e-2, float step = 1e-2f) {
        // Weighting each output differently catches gradients that end up in the wrong place.
        Tensor Loss(Tensor point) {
            Tensor output = function(point);
            int count = output.ToArray().Length;
            float[] weights = [.. Enumerable.Range(1, count).Select(i => 1 + 0.5f * MathF.Sin(i * 1.7f))];
            return (output * Tensor.FromArray(weights, output.Shape)).Sum();
        }
        Tensor tracked = input.TrackGradient();
        Loss(tracked).Backward();
        Assert.NotNull(tracked.Grad);
        float[] analytic = tracked.Grad.ToArray(), values = input.ToArray();
        for (int i = 0; i < values.Length; i++) {
            float original = values[i];
            values[i] = original + step;
            double above = Loss(Tensor.FromArray(values, input.Shape)).Item();
            values[i] = original - step;
            double below = Loss(Tensor.FromArray(values, input.Shape)).Item();
            values[i] = original;
            double numeric = (above - below) / (2 * step);
            Assert.True(Math.Abs(numeric - analytic[i]) <= tol * Math.Max(1, Math.Abs(numeric)),
                        $"element {i}: backward gave {analytic[i]}, measured {numeric}");
        }
    }
}
