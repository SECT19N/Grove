using Grove.Core;

namespace Grove.Nn;

/// <summary>Sub-modules are passed in as functions, so each block shows only its wiring. Weights are [in, out].</summary>
public static class Blocks {
    public static Tensor Residual(Tensor input, Func<Tensor, Tensor> layer) => input + layer(input);

    public static Tensor Mlp(Tensor input, Tensor inputWeights, Tensor outputWeights)
        => Activations.Gelu(input.MatMul(inputWeights)).MatMul(outputWeights);

    public static Tensor SwiGlu(Tensor input, Tensor inputWeights, Tensor gateWeights, Tensor outputWeights)
        => (Activations.Silu(input.MatMul(inputWeights)) * input.MatMul(gateWeights)).MatMul(outputWeights);

    public static Tensor GeGlu(Tensor input, Tensor inputWeights, Tensor gateWeights, Tensor outputWeights)
        => (Activations.Gelu(input.MatMul(inputWeights)) * input.MatMul(gateWeights)).MatMul(outputWeights);

    public static Tensor EncoderLayer(Tensor input, Func<Tensor, Tensor> attention, Func<Tensor, Tensor> feedForward,
                                      Func<Tensor, Tensor> attentionNorm, Func<Tensor, Tensor> feedForwardNorm) {
        var attended = input + attention(attentionNorm(input));
        return attended + feedForward(feedForwardNorm(attended));
    }

    public static Tensor DecoderLayer(Tensor input, Tensor context, Func<Tensor, Tensor> selfAttention,
                                      Func<Tensor, Tensor, Tensor> crossAttention, Func<Tensor, Tensor> feedForward,
                                      Func<Tensor, Tensor> selfNorm, Func<Tensor, Tensor> crossNorm, Func<Tensor, Tensor> feedForwardNorm) {
        var selfAttended = input + selfAttention(selfNorm(input));
        var crossAttended = selfAttended + crossAttention(crossNorm(selfAttended), context);
        return crossAttended + feedForward(feedForwardNorm(crossAttended));
    }

    public static Tensor ConvBlock(Tensor input, Func<Tensor, Tensor> convolution, Func<Tensor, Tensor> norm)
        => Activations.Relu(norm(convolution(input)));

    /// <summary>Use a 1x1 convolution as skip when the shapes differ.</summary>
    public static Tensor ResBlock(Tensor input, Func<Tensor, Tensor> firstConvolution, Func<Tensor, Tensor> firstNorm,
                                  Func<Tensor, Tensor> secondConvolution, Func<Tensor, Tensor> secondNorm, Func<Tensor, Tensor>? skip = null) {
        var shortcut = skip == null ? input : skip(input);
        var hidden = Activations.Relu(firstNorm(firstConvolution(input)));
        return Activations.Relu(shortcut + secondNorm(secondConvolution(hidden)));
    }

    /// <summary>Squeeze-and-excitation. input [batch, channels, height, width]; squeezeWeights [channels, reduced], exciteWeights [reduced, channels].</summary>
    public static Tensor SeBlock(Tensor input, Tensor squeezeWeights, Tensor exciteWeights) {
        var squeezed = Activations.Relu(Layers.GlobalAvgPool(input).MatMul(squeezeWeights));
        var channelScale = squeezed.MatMul(exciteWeights).Sigmoid();
        return input * channelScale.Unsqueeze(-1).Unsqueeze(-1);
    }

    public static Tensor Inception(Tensor input, params Func<Tensor, Tensor>[] branches)
        => Tensor.Cat(1, branches.Select(branch => branch(input)).ToArray());

    public static Tensor UnetUp(Tensor decoderInput, Tensor encoderOutput, Func<Tensor, Tensor> upsample, Func<Tensor, Tensor> block)
        => block(Tensor.Cat(1, upsample(decoderInput), encoderOutput));

    public static Tensor Conformer(Tensor input, Func<Tensor, Tensor> firstFeedForward, Func<Tensor, Tensor> selfAttention,
                                   Func<Tensor, Tensor> convolution, Func<Tensor, Tensor> secondFeedForward, Func<Tensor, Tensor> norm) {
        input = input + 0.5f * firstFeedForward(input);
        input = input + selfAttention(input);
        input = input + convolution(input);
        return norm(input + 0.5f * secondFeedForward(input));
    }

    public static Tensor MambaBlock(Tensor input, Tensor inputWeights, Tensor outputWeights,
                                    Func<Tensor, Tensor> convolution, Func<Tensor, Tensor> stateSpace) {
        var expanded = input.MatMul(inputWeights);                     // [batch, time, 2 * innerSize]
        int innerSize = expanded.Size(-1) / 2;
        var signal = Activations.Silu(convolution(expanded.Slice(-1, 0, innerSize)));
        var gate = expanded.Slice(-1, innerSize, 2 * innerSize);
        return (stateSpace(signal) * Activations.Silu(gate)).MatMul(outputWeights);
    }

    /// <summary>Diffusion transformer block (adaLN-Zero). The norm has no scale or shift of its own.</summary>
    public static Tensor DitBlock(Tensor input, Tensor conditioning, Func<Tensor, Tensor> modulationMlp, Func<Tensor, Tensor> attention,
                                  Func<Tensor, Tensor> feedForward, Func<Tensor, Tensor> norm) {
        var modulation = modulationMlp(conditioning).Unsqueeze(1);     // [batch, 1, 6 * features]
        int features = input.Size(-1);
        Tensor Part(int index) => modulation.Slice(-1, index * features, (index + 1) * features);
        Tensor attentionShift = Part(0), attentionScale = Part(1), attentionGate = Part(2);
        Tensor feedForwardShift = Part(3), feedForwardScale = Part(4), feedForwardGate = Part(5);
        var attended = input + attentionGate * attention(norm(input) * (1f + attentionScale) + attentionShift);
        return attended + feedForwardGate * feedForward(norm(attended) * (1f + feedForwardScale) + feedForwardShift);
    }
}
