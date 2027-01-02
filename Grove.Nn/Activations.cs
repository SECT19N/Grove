using Grove.Core;

namespace Grove.Nn;

/// <summary>Activation functions.</summary>
public static class Activations {
    /// <summary>Keeps positive values and zeroes the rest.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Relu(Tensor input) => input.Clamp(0, float.PositiveInfinity);

    /// <summary>ReLU that lets a little of the negative values through.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="slope">Multiplier for negative values.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor LeakyRelu(Tensor input, float slope = 0.01f) => Tensor.Where(input.Gt(0), input, input * slope);

    /// <summary>Gaussian error linear unit.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Gelu(Tensor input) => 0.5f * input * (1f + (input / MathF.Sqrt(2)).Erf());

    /// <summary>GELU approximated with tanh.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor GeluTanh(Tensor input)
        => 0.5f * input * (1f + (MathF.Sqrt(2 / MathF.PI) * (input + 0.044715f * input.Pow(3))).Tanh());

    /// <summary>The input times its sigmoid.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Silu(Tensor input) => Tensor.CanCombine ? Tensor.TimesSigmoid(input) : input * input.Sigmoid();

    /// <summary>Squashes values into the range 0 to 1.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>Values between 0 and 1.</returns>
    public static Tensor Sigmoid(Tensor input) => input.Sigmoid();

    /// <summary>The exp form overflows past an input of 88 in fp32, so this uses the kernel.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>Values between -1 and 1.</returns>
    public static Tensor Tanh(Tensor input) => input.Tanh();

    /// <summary>Turns scores into probabilities that sum to 1.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>Probabilities that add to 1 along the dimension.</returns>
    public static Tensor Softmax(Tensor input, int dim = -1) {
        if (IsLast(input, dim)) {
            return Tensor.SoftmaxOverLast(input, isLogarithm: false);
        }
        Tensor exponentials = (input - input.Max(dim, keepDim: true).Detach()).Exp();
        return exponentials / exponentials.Sum(dim, keepDim: true);
    }

    /// <summary>Logarithm of softmax, computed stably.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>Log-probabilities.</returns>
    public static Tensor LogSoftmax(Tensor input, int dim = -1)
        => IsLast(input, dim) ? Tensor.SoftmaxOverLast(input, isLogarithm: true) : input - MathOps.LogSumExp(input, dim, keepDim: true);

    private static bool IsLast(Tensor input, int dim) => input.Shape.Length > 0 && (dim is -1 || dim == input.Shape.Length - 1);

    /// <summary>probabilities = Softmax(input). outputGradient is the gradient of the loss with respect to them.</summary>
    /// <param name="probabilities">Output of the softmax.</param>
    /// <param name="outputGradient">Gradient with respect to that output.</param>
    /// <param name="dim">Dimension to work along. Negative values count from the end.</param>
    /// <returns>The gradient of the input.</returns>
    public static Tensor SoftmaxBackward(Tensor probabilities, Tensor outputGradient, int dim = -1)
        => probabilities * (outputGradient - (outputGradient * probabilities).Sum(dim, keepDim: true));

    /// <summary>The input when positive, otherwise a smooth curve that levels off at -alpha.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="alpha">How far below zero the output can go.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Elu(Tensor input, float alpha = 1f) => Tensor.Where(input.Gt(0), input, alpha * (input.Minimum(Tensor.Zeros()).Exp() - 1f));

    /// <summary>A scaled ELU that keeps activations close to mean 0 and variance 1.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Selu(Tensor input) => 1.0507009873554805f * Elu(input, 1.6732632423543772f);

    /// <summary>ReLU with a learned slope below zero.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="slopes">Learned slopes, broadcast against the input.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor PRelu(Tensor input, Tensor slopes) => Tensor.Where(input.Gt(0), input, input * slopes);

    /// <summary>ReLU capped at 6.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Relu6(Tensor input) => input.Clamp(0, 6);

    /// <summary>log(1 + e^x), written so that large inputs do not overflow.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Softplus(Tensor input) => input.Softplus();

    /// <summary>input * tanh(softplus(input)).</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Mish(Tensor input) => input * Softplus(input).Tanh();

    /// <summary>A cheap piecewise version of SiLU.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor HardSwish(Tensor input) => input * (input + 3f).Clamp(0, 6) / 6f;

    /// <summary>Splits one dimension in half and gates the first half with the second.</summary>
    /// <param name="input">The tensor to work on. The split dimension must have an even size.</param>
    /// <param name="dim">Dimension to split.</param>
    /// <returns>A tensor with the split dimension halved.</returns>
    public static Tensor Glu(Tensor input, int dim = -1) {
        int size = input.Size(dim), half = size / 2;
        return input.Slice(dim, 0, half) * input.Slice(dim, half, size).Sigmoid();
    }

    /// <summary>A cheap piecewise version of the sigmoid.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor HardSigmoid(Tensor input) => (input / 6f + 0.5f).Clamp(0, 1);

    /// <summary>Limits values to -1..1.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor HardTanh(Tensor input) => input.Clamp(-1, 1);

    /// <summary>input / (1 + |input|).</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Softsign(Tensor input) => input / (1f + input.Abs());

    /// <summary>ELU whose slope is 1 at zero for every alpha.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="alpha">How far negative values can go.</param>
    /// <returns>The activated tensor.</returns>
    public static Tensor Celu(Tensor input, float alpha = 1f)
        => Tensor.Where(input.Gt(0), input, alpha * ((input.Minimum(Tensor.Zeros()) / alpha).Exp() - 1f));

    /// <summary>Random choice that still passes gradients on.</summary>
    /// <param name="logits">Raw scores.</param>
    /// <param name="temperature">Low values give results close to a single choice.</param>
    /// <param name="hard">Return exactly one 1 per choice. Gradients then come from the soft version.</param>
    /// <param name="dim">Dimension that holds the options.</param>
    /// <returns>Weights that add up to 1.</returns>
    public static Tensor GumbelSoftmax(Tensor logits, float temperature = 1f, bool hard = false, int dim = -1) {
        Tensor noise = -(-Tensor.Rand(logits.Shape).Clamp(1e-10f, 1).Log()).Clamp(1e-10f, float.PositiveInfinity).Log();
        Tensor soft = Softmax((logits + noise) / temperature, dim);
        if (!hard) {
            return soft;
        }
        Tensor choice = soft.Eq(soft.Max(dim, keepDim: true).Detach());
        return choice - soft.Detach() + soft;
    }
}
