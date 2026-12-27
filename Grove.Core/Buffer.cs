namespace Grove.Core;

/// <summary>A tensor that belongs to a model and is saved with it, but is not trained. Running averages are an example.</summary>
/// <remarks>Use it in a layer of your own for values that must be saved but not trained, such as running averages. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class Buffer {
    /// <summary>Current values.</summary>
    public Tensor Value;

    /// <summary>Creates the buffer.</summary>
    /// <param name="value">Starting value.</param>
    public Buffer(Tensor value) => Value = value;
}
