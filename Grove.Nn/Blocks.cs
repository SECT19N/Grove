using Grove.Core;

namespace Grove.Nn;

/// <summary>Sub-modules are passed in as functions, so each block shows only its wiring. Weights are [in, out].</summary>
public static class Blocks {
    /// <summary>Adds a layer's output to its input.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="layer">The wrapped layer.</param>
    /// <returns>The input plus the layer output.</returns>
    public static Tensor Residual(Tensor input, Func<Tensor, Tensor> layer) => input + layer(input);

    /// <summary>Two layers with GELU between them.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="inputWeights">First layer.</param>
    /// <param name="outputWeights">Second layer.</param>
    /// <returns>The block output.</returns>
    public static Tensor Mlp(Tensor input, Tensor inputWeights, Tensor outputWeights)
        => Activations.Gelu(input.MatMul(inputWeights)).MatMul(outputWeights);

    /// <summary>Feed-forward with a SiLU gate.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="inputWeights">Value projection.</param>
    /// <param name="gateWeights">Gate projection.</param>
    /// <param name="outputWeights">Output projection.</param>
    /// <returns>The block output.</returns>
    public static Tensor SwiGlu(Tensor input, Tensor inputWeights, Tensor gateWeights, Tensor outputWeights)
        => (Activations.Silu(input.MatMul(inputWeights)) * input.MatMul(gateWeights)).MatMul(outputWeights);

    /// <summary>Feed-forward with a GELU gate.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="inputWeights">Value projection.</param>
    /// <param name="gateWeights">Gate projection.</param>
    /// <param name="outputWeights">Output projection.</param>
    /// <returns>The block output.</returns>
    public static Tensor GeGlu(Tensor input, Tensor inputWeights, Tensor gateWeights, Tensor outputWeights)
        => (Activations.Gelu(input.MatMul(inputWeights)) * input.MatMul(gateWeights)).MatMul(outputWeights);

    /// <summary>Transformer encoder layer with the norm first.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="attention">Self-attention.</param>
    /// <param name="feedForward">Feed-forward network.</param>
    /// <param name="attentionNorm">Norm before attention.</param>
    /// <param name="feedForwardNorm">Norm before the feed-forward.</param>
    /// <returns>The layer output.</returns>
    public static Tensor EncoderLayer(Tensor input, Func<Tensor, Tensor> attention, Func<Tensor, Tensor> feedForward,
                                      Func<Tensor, Tensor> attentionNorm, Func<Tensor, Tensor> feedForwardNorm) {
        Tensor attended = input + attention(attentionNorm(input));
        return attended + feedForward(feedForwardNorm(attended));
    }

    /// <summary>Transformer encoder layer with the norms after the sums, as in the first transformers and in BERT.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="attention">Self-attention.</param>
    /// <param name="feedForward">Feed-forward network.</param>
    /// <param name="attentionNorm">Norm after attention.</param>
    /// <param name="feedForwardNorm">Norm after the feed-forward.</param>
    /// <returns>The layer output.</returns>
    public static Tensor EncoderLayerNormsLast(Tensor input, Func<Tensor, Tensor> attention, Func<Tensor, Tensor> feedForward,
                                               Func<Tensor, Tensor> attentionNorm, Func<Tensor, Tensor> feedForwardNorm) {
        Tensor attended = attentionNorm(input + attention(input));
        return feedForwardNorm(attended + feedForward(attended));
    }

    /// <summary>Transformer decoder layer with the norm first.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="context">Encoder output to attend to.</param>
    /// <param name="selfAttention">Causal self-attention.</param>
    /// <param name="crossAttention">Attention over the context.</param>
    /// <param name="feedForward">Feed-forward network.</param>
    /// <param name="selfNorm">Norm before self-attention.</param>
    /// <param name="crossNorm">Norm before cross-attention.</param>
    /// <param name="feedForwardNorm">Norm before the feed-forward.</param>
    /// <returns>The layer output.</returns>
    public static Tensor DecoderLayer(Tensor input, Tensor context, Func<Tensor, Tensor> selfAttention,
                                      Func<Tensor, Tensor, Tensor> crossAttention, Func<Tensor, Tensor> feedForward,
                                      Func<Tensor, Tensor> selfNorm, Func<Tensor, Tensor> crossNorm, Func<Tensor, Tensor> feedForwardNorm) {
        Tensor selfAttended = input + selfAttention(selfNorm(input));
        Tensor crossAttended = selfAttended + crossAttention(crossNorm(selfAttended), context);
        return crossAttended + feedForward(feedForwardNorm(crossAttended));
    }

    /// <summary>Convolution, then norm, then ReLU.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="convolution">The convolution.</param>
    /// <param name="norm">The normalization.</param>
    /// <returns>The block output.</returns>
    public static Tensor ConvBlock(Tensor input, Func<Tensor, Tensor> convolution, Func<Tensor, Tensor> norm)
        => Activations.Relu(norm(convolution(input)));

    /// <summary>Use a 1x1 convolution as skip when the shapes differ.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="firstConvolution">First convolution.</param>
    /// <param name="firstNorm">Norm after the first convolution.</param>
    /// <param name="secondConvolution">Second convolution.</param>
    /// <param name="secondNorm">Norm after the second convolution.</param>
    /// <param name="skip">Changes the input's shape to match. Null passes it through.</param>
    /// <returns>The block output.</returns>
    public static Tensor ResBlock(Tensor input, Func<Tensor, Tensor> firstConvolution, Func<Tensor, Tensor> firstNorm,
                                  Func<Tensor, Tensor> secondConvolution, Func<Tensor, Tensor> secondNorm, Func<Tensor, Tensor>? skip = null) {
        Tensor shortcut = skip is null ? input : skip(input);
        Tensor hidden = Activations.Relu(firstNorm(firstConvolution(input)));
        return Activations.Relu(shortcut + secondNorm(secondConvolution(hidden)));
    }

    /// <summary>Squeeze-and-excitation. input [batch, channels, height, width]; squeezeWeights [channels, reduced], exciteWeights [reduced, channels].</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="squeezeWeights">Shrinks the channel count.</param>
    /// <param name="exciteWeights">Restores the channel count.</param>
    /// <returns>The input with rescaled channels.</returns>
    public static Tensor SeBlock(Tensor input, Tensor squeezeWeights, Tensor exciteWeights) {
        Tensor squeezed = Activations.Relu(Layers.GlobalAvgPool(input).MatMul(squeezeWeights));
        Tensor channelScale = squeezed.MatMul(exciteWeights).Sigmoid();
        return input * channelScale.Unsqueeze(-1).Unsqueeze(-1);
    }

    /// <summary>Runs several branches and joins their channels.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="branches">The parallel branches.</param>
    /// <returns>The branch outputs joined along the channels.</returns>
    public static Tensor Inception(Tensor input, params Func<Tensor, Tensor>[] branches)
        => Tensor.Cat(1, branches.Select(branch => branch(input)).ToArray());

    /// <summary>One upsampling stage of a U-Net.</summary>
    /// <param name="decoderInput">Features from the previous decoder stage.</param>
    /// <param name="encoderOutput">Matching features from the encoder.</param>
    /// <param name="upsample">Enlarges the decoder features.</param>
    /// <param name="block">Processes the joined features.</param>
    /// <returns>The block output.</returns>
    public static Tensor UnetUp(Tensor decoderInput, Tensor encoderOutput, Func<Tensor, Tensor> upsample, Func<Tensor, Tensor> block)
        => block(Tensor.Cat(1, upsample(decoderInput), encoderOutput));

    /// <summary>Conformer block: two half-step feed-forwards around attention and convolution.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="firstFeedForward">First feed-forward module.</param>
    /// <param name="selfAttention">Attention module.</param>
    /// <param name="convolution">Convolution module.</param>
    /// <param name="secondFeedForward">Second feed-forward module.</param>
    /// <param name="norm">Final layer norm.</param>
    /// <returns>The block output.</returns>
    public static Tensor Conformer(Tensor input, Func<Tensor, Tensor> firstFeedForward, Func<Tensor, Tensor> selfAttention,
                                   Func<Tensor, Tensor> convolution, Func<Tensor, Tensor> secondFeedForward, Func<Tensor, Tensor> norm) {
        input = input + 0.5f * firstFeedForward(input);
        input = input + selfAttention(input);
        input = input + convolution(input);
        return norm(input + 0.5f * secondFeedForward(input));
    }

    /// <summary>Gated state-space block.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="inputWeights">Expands the input into signal and gate.</param>
    /// <param name="outputWeights">Projects back to the input size.</param>
    /// <param name="convolution">Causal 1D convolution.</param>
    /// <param name="stateSpace">The selective state-space layer.</param>
    /// <returns>The block output.</returns>
    public static Tensor MambaBlock(Tensor input, Tensor inputWeights, Tensor outputWeights,
                                    Func<Tensor, Tensor> convolution, Func<Tensor, Tensor> stateSpace) {
        Tensor expanded = input.MatMul(inputWeights);                     // [batch, time, 2 * innerSize]
        int innerSize = expanded.Size(-1) / 2;
        Tensor signal = Activations.Silu(convolution(expanded.Slice(-1, 0, innerSize)));
        Tensor gate = expanded.Slice(-1, innerSize, 2 * innerSize);
        return (stateSpace(signal) * Activations.Silu(gate)).MatMul(outputWeights);
    }

    /// <summary>Diffusion transformer block (adaLN-Zero). The norm has no scale or shift of its own.</summary>
    /// <param name="input">The tensor to work on.</param>
    /// <param name="conditioning">Timestep and label embedding.</param>
    /// <param name="modulationMlp">Produces the shifts, scales and gates.</param>
    /// <param name="attention">Self-attention.</param>
    /// <param name="feedForward">Feed-forward network.</param>
    /// <param name="norm">Layer norm.</param>
    /// <returns>The block output.</returns>
    public static Tensor DitBlock(Tensor input, Tensor conditioning, Func<Tensor, Tensor> modulationMlp, Func<Tensor, Tensor> attention,
                                  Func<Tensor, Tensor> feedForward, Func<Tensor, Tensor> norm) {
        Tensor modulation = modulationMlp(conditioning).Unsqueeze(1);     // [batch, 1, 6 * features]
        int features = input.Size(-1);
        // Part(index) returns slice number index of the six modulation vectors.
        Tensor Part(int index) => modulation.Slice(-1, index * features, (index + 1) * features);
        Tensor attentionShift = Part(0), attentionScale = Part(1), attentionGate = Part(2);
        Tensor feedForwardShift = Part(3), feedForwardScale = Part(4), feedForwardGate = Part(5);
        Tensor attended = input + attentionGate * attention(norm(input) * (1f + attentionScale) + attentionShift);
        return attended + feedForwardGate * feedForward(norm(attended) * (1f + feedForwardScale) + feedForwardShift);
    }
}
