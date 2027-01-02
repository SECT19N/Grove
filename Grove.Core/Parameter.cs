namespace Grove.Core;

/// <summary>A weight tensor together with its gradient.</summary>
/// <remarks>You get one from <c>AddParameter</c> when you write a layer of your own, and pass them to an optimizer when you write your own training loop. Otherwise the layers and the trainer handle them. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class Parameter {
    private Tensor value = null!;
    private PackedWeights? packed;
    private (Tensor Up, Tensor Down)? addition;
    private bool isTrainable = true;

    /// <summary>Current weight values. Assigning keeps the numbers and drops their history. Packed weights are unpacked on every read, and packed again when assigned.</summary>
    public Tensor Value {
        get {
            Tensor current = packed is null ? value : packed.Unpack();
            return addition is (Tensor up, Tensor down) ? current + up.MatMul(down).Reshape(current.Shape) : current;
        }
        set {
            if (packed is null) {
                this.value = value.AsLeafOf(this);
            } else {
                packed = PackedWeights.Pack(value, packed.Type, OutputsLast);
            }
        }
    }

    /// <summary>Shape of the weight, without unpacking it.</summary>
    public int[] Shape => packed?.Shape ?? value.Shape;

    /// <summary>The numbers in a smaller type, or null for normal weights. Assigning null unpacks them for good. Packed weights cannot be trained.</summary>
    public PackedWeights? Packed {
        get => packed;
        set {
            if (value is null) {
                if (packed is not null) {
                    this.value = packed.Unpack().AsLeafOf(this);
                }
                packed = null;
                return;
            }
            if (value.OutputsLast != OutputsLast) {
                throw new ArgumentException("The packed weights have their outputs in another dimension.", nameof(value));
            }
            packed = value;
            this.value = null!;
            IsTrainable = false;
        }
    }

    /// <summary>Memory used by the numbers, in bytes.</summary>
    public long ByteCount => packed?.ByteCount ?? 4L * Kernels.Count(value.Shape);

    /// <summary>Gradient of the loss with respect to the values. Null until a backward pass reaches the weight.</summary>
    public Tensor Grad = null!;

    /// <summary>False keeps the weight fixed: it gets no gradient, so optimizers skip it. Packed weights always stay fixed.</summary>
    public bool IsTrainable {
        get => isTrainable;
        set {
            isTrainable = value && packed is null;
            if (!isTrainable) {
                Grad = null!;
            }
            if (this.value is not null) {
                this.value = this.value.AsLeafOf(this);
            }
        }
    }

    /// <summary>True if the last dimension of a weight matrix stands for the outputs. Otherwise the first one does.</summary>
    public bool OutputsLast { get; init; }

    /// <summary>Clears the gradient. Call it before each new backward pass.</summary>
    public void ZeroGrad() => Grad = null!;

    /// <summary>Runs a function while the weight reads as another tensor, which may depend on it. Gradients flow through that tensor.</summary>
    /// <param name="replacement">Tensor to use in place of the weight.</param>
    /// <param name="run">Function that reads the weight.</param>
    /// <returns>What the function returned.</returns>
    public Tensor With(Tensor replacement, Func<Tensor> run) {
        (Tensor, PackedWeights?, (Tensor, Tensor)?) original = (value, packed, addition);
        (value, packed, addition) = (replacement, null, null);
        try {
            return run();
        } finally {
            (value, packed, addition) = original;
        }
    }

    /// <summary>Runs a function while the product of two thin matrices is added to the weight. Layers that only multiply never build the full sum.</summary>
    /// <param name="up">Tensor shaped [first dimension of the weight, rank].</param>
    /// <param name="down">Tensor shaped [rank, all other dimensions].</param>
    /// <param name="run">Function that reads the weight.</param>
    /// <returns>What the function returned.</returns>
    public Tensor WithAddition(Tensor up, Tensor down, Func<Tensor> run) {
        (Tensor, Tensor)? original = addition;
        addition = (up, down);
        try {
            return run();
        } finally {
            addition = original;
        }
    }

    /// <summary>Multiplies the last dimension of a tensor with this weight matrix. Packed weights are used without keeping an unpacked copy.</summary>
    /// <param name="input">Tensor shaped [..., inputs].</param>
    /// <returns>Tensor shaped [..., outputs].</returns>
    public Tensor Multiply(Tensor input) {
        if (Shape.Length is not 2) {
            throw new InvalidOperationException("Only matrices can be multiplied.");
        }
        Tensor output = packed is not null ? Tensor.MultiplyPacked(input, packed) : OutputsLast ? input.MatMul(value) : Tensor.MultiplyRows(input, value);
        if (addition is (Tensor up, Tensor down)) {
            output += OutputsLast ? input.MatMul(up).MatMul(down) : input.MatMul(down.T).MatMul(up.T);
        }
        return output;
    }

    /// <summary>Convolution with packed 8-bit filters, or null if only the normal way with <see cref="Value"/> works.</summary>
    /// <param name="input">Tensor shaped [batch, channels, height, width].</param>
    /// <param name="stride">How far the filters move each step.</param>
    /// <param name="padding">Zeros added on each side.</param>
    /// <param name="dilation">Distance between kernel elements.</param>
    /// <param name="groups">Number of channel groups.</param>
    /// <returns>Tensor shaped [batch, filters, height, width], or null.</returns>
    public Tensor? Convolve(Tensor input, int stride, int padding, int dilation, int groups)
        => packed is null || addition is not null ? null : Tensor.ConvolvePacked(input, packed, stride, padding, dilation, groups);

    /// <summary>Reads rows of the weight matrix, such as the vectors of tokens.</summary>
    /// <param name="indices">Row numbers in a tensor of any shape.</param>
    /// <returns>Tensor shaped [...indices, columns].</returns>
    public Tensor Lookup(Tensor indices) {
        if (packed is null) {
            return Value.IndexSelect(0, indices.Reshape(-1)).Reshape([.. indices.Shape, Shape[1]]);
        }
        float[] rows = indices.ToArray(), values = new float[checked(rows.Length * Shape[1])];
        using (OperationMeter.Step("Unpack", values.Length)) {
            for (int i = 0; i < rows.Length; i++) {
                packed.UnpackRow((int) rows[i], values.AsSpan(i * Shape[1], Shape[1]));
            }
        }
        Tensor output = OperationTrace.Add("LookupPacked", Tensor.FromArray(values, [.. indices.Shape, Shape[1]]), indices, packed);
        return addition is (Tensor up, Tensor down) ? output + up.IndexSelect(0, indices.Reshape(-1)).MatMul(down).Reshape(output.Shape) : output;
    }
}
