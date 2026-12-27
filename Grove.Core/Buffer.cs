namespace Grove.Core;

/// <summary>A tensor that belongs to a model and is saved with it, but is not trained. Running averages are an example.</summary>
public sealed class Buffer {
    /// <summary>Current values.</summary>
    public Tensor Value;

    /// <summary>Creates the buffer.</summary>
    /// <param name="value">Starting value.</param>
    public Buffer(Tensor value) => Value = value;
}
