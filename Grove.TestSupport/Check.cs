namespace Grove.TestSupport;

public static class Check {
    public static Tensor Of(float[] data, params int[] shape) => Tensor.FromArray(data, shape);

    public static Parameter Param(float[] value, float[] grad, params int[] shape)
        => new() { Value = Of(value, shape), Grad = Of(grad, shape) };

    public static void Close(double expected, double actual, double tol = 1e-4) {
        if (double.IsInfinity(expected) || double.IsNaN(expected)) Assert.Equal(expected, actual);
        else Assert.True(Math.Abs(expected - actual) <= tol, $"expected {expected}, got {actual}");
    }

    public static void Close(float[] expected, float[] actual, double tol = 1e-4) {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Close(expected[i], actual[i], tol);
    }

    public static void Close(float[] expected, Tensor actual, double tol = 1e-4) => Close(expected, actual.ToArray(), tol);

    public static void Close(int[] shape, float[] expected, Tensor actual, double tol = 1e-4) {
        Assert.Equal(shape, actual.Shape);
        Close(expected, actual.ToArray(), tol);
    }
}
