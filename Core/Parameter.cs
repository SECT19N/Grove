namespace Grove.Core;

/// <summary>A weight tensor together with its gradient.</summary>
public sealed class Parameter {
    private Tensor value = null!;
    private bool isTrainable = true;

    /// <summary>Current weight values. Assigning keeps the numbers and drops their history.</summary>
    public Tensor Value {
        get => value;
        set => this.value = value.AsLeafOf(this);
    }

    /// <summary>Gradient of the loss with respect to the values. Null until a backward pass reaches the weight.</summary>
    public Tensor Grad = null!;

    /// <summary>False keeps the weight fixed: it gets no gradient, so optimizers skip it.</summary>
    public bool IsTrainable {
        get => isTrainable;
        set {
            isTrainable = value;
            if (!value) {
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
        Tensor original = value;
        value = replacement;
        try {
            return run();
        } finally {
            value = original;
        }
    }
}
