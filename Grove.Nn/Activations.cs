using Grove.Core;

namespace Grove.Nn;

public static class Activations {
    public static Tensor Relu(Tensor input) => input.Clamp(0, float.PositiveInfinity);
    public static Tensor LeakyRelu(Tensor input, float slope = 0.01f) => Tensor.Where(input.Gt(0), input, input * slope);
    public static Tensor Gelu(Tensor input) => 0.5f * input * (1f + (input / MathF.Sqrt(2)).Erf());

    public static Tensor GeluTanh(Tensor input)
        => 0.5f * input * (1f + (MathF.Sqrt(2 / MathF.PI) * (input + 0.044715f * input.Pow(3))).Tanh());

    public static Tensor Silu(Tensor input) => input * input.Sigmoid();
    public static Tensor Sigmoid(Tensor input) => 1f / (1f + (-input).Exp());

    /// <summary>The exp form overflows past an input of 88 in fp32, so this uses the kernel.</summary>
    public static Tensor Tanh(Tensor input) => input.Tanh();

    public static Tensor Softmax(Tensor input, int dim = -1) {
        var exponentials = (input - input.Max(dim, keepDim: true).Detach()).Exp();
        return exponentials / exponentials.Sum(dim, keepDim: true);
    }

    public static Tensor LogSoftmax(Tensor input, int dim = -1) => input - MathOps.LogSumExp(input, dim, keepDim: true);

    /// <summary>probabilities = Softmax(input). outputGradient is the gradient of the loss with respect to them.</summary>
    public static Tensor SoftmaxBackward(Tensor probabilities, Tensor outputGradient, int dim = -1)
        => probabilities * (outputGradient - (outputGradient * probabilities).Sum(dim, keepDim: true));
}
