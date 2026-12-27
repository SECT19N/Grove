using Grove.Core;
using Grove.Nn;

namespace Grove.Train;

/// <summary>Freezes a layer and trains a small correction to its weights instead (LoRA). Good for fine-tuning with little memory.</summary>
public sealed class LoraLayer : Module {
    private readonly Module layer;
    private readonly int rank;
    private readonly float scale;
    private Parameter? target;
    private Parameter? down;
    private Parameter? up;

    /// <summary>Wraps a layer.</summary>
    /// <param name="layer">Layer with a weight called "weights", such as Dense or Conv2D.</param>
    /// <param name="rank">Size of the correction. Small numbers such as 8 are usual.</param>
    /// <param name="alpha">Strength of the correction.</param>
    public LoraLayer(Module layer, int rank = 8, float alpha = 16) {
        Remember(new { layer, rank, alpha });
        this.layer = AddChild(layer, "layer");
        this.rank = rank;
        scale = alpha / rank;
        layer.Freeze();
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        if (target is null) {
            target = WeightNorm.MainWeights(layer, input);
            int outputs = target.Value.Size(0), inputs = target.Value.Reshape(outputs, -1).Size(1);
            down = AddParameter("down", Initializers.HeUniform([rank, inputs]));
            up = AddParameter("up", Tensor.Zeros(outputs, rank));      // zeros: the wrapped layer starts out unchanged
        }
        return target.With(target.Value + Correction(), () => layer.Forward(input));
    }

    /// <summary>Adds the correction to the frozen weights for good and starts a new one.</summary>
    /// <returns>The plain layer, which now gives the same results on its own.</returns>
    public Module Merge() {
        if (target is not null) {
            using IDisposable pause = Autograd.NoGrad();
            target.Value = target.Value + Correction();
            up!.Value = Tensor.Zeros(up.Value.Shape);
        }
        return layer;
    }

    private Tensor Correction() => (scale * up!.Value.MatMul(down!.Value)).Reshape(target!.Value.Shape);
}

/// <summary>Rounds the weights of a layer to a few bits while training, so the model learns to live with it.</summary>
/// <remarks>Use it for very small types such as <c>Ternary</c>. For <c>Int8</c>, packing after training is enough. More in the <see href="https://sect19n.github.io/Grove/guides/smaller-models.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="QuantizationAware" /></example>
public sealed class QuantizationAware : Module {
    private readonly Module layer;
    private readonly Func<Tensor, bool, Tensor> round;
    private Parameter? target;

    /// <summary>Wraps a layer.</summary>
    /// <param name="layer">Layer with a weight called "weights", such as Dense or Conv2D.</param>
    /// <param name="bits">Bits per weight.</param>
    public QuantizationAware(Module layer, int bits = 8) {
        Remember(new { layer, bits });
        this.layer = AddChild(layer, "layer");
        round = (values, _) => Round(values, bits);
    }

    /// <summary>Wraps a layer that will be stored in one of the packed types later. Ternary weights work only when they are trained like this.</summary>
    /// <param name="layer">Layer with a weight called "weights", such as Dense or Conv2D.</param>
    /// <param name="type">The type that <see cref="Compression"/> will use after training.</param>
    public QuantizationAware(Module layer, NumberType type) {
        Remember(new { layer, type });
        this.layer = AddChild(layer, "layer");
        round = (values, outputsLast) => type is NumberType.Float32 ? values : values + (PackedWeights.Pack(values.Detach(), type, outputsLast).Unpack() - values.Detach());
    }

    /// <summary>Rounds values to the grid of a symmetric code. The gradient passes as if nothing had been rounded.</summary>
    /// <param name="values">Tensor to round.</param>
    /// <param name="bits">Bits per value.</param>
    /// <returns>The rounded values.</returns>
    public static Tensor Round(Tensor values, int bits) {
        (int[] codes, float scale) = Quantization.QuantSym(values.ToArray(), bits);
        Tensor rounded = Tensor.FromArray(Array.ConvertAll(codes, code => code * scale), values.Shape);
        return values + (rounded - values.Detach());
    }

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        target ??= WeightNorm.MainWeights(layer, input);
        return target.With(target.Packed is null ? round(target.Value, target.OutputsLast) : target.Value, () => layer.Forward(input));
    }
}
