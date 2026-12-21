using Grove.Core;

namespace Grove.Generate;

/// <summary>Past keys and values are kept, so each new token runs attention once. Pass Length as the RoPE offset.</summary>
public sealed class KvCache {
    public Tensor? Keys, Values;                         // [batch, heads, time, headSize]
    public int Length => Keys?.Size(2) ?? 0;

    public (Tensor Keys, Tensor Values) Append(Tensor newKeys, Tensor newValues) {
        Keys = Keys is null ? newKeys : Tensor.Cat(2, Keys, newKeys);
        Values = Values is null ? newValues : Tensor.Cat(2, Values, newValues);
        return (Keys, Values);
    }
}
