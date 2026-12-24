using Grove.Core;
using Grove.Nn;

namespace Grove.Generate;

/// <summary>Past keys and values are kept, so each new token runs attention once. Pass Length as the RoPE offset.</summary>
public sealed class KvCache : IKeyValueCache {
    /// <summary>Keys of all cached positions.</summary>
    public Tensor? Keys, Values;                         // [batch, heads, time, headSize]

    /// <summary>Number of cached positions.</summary>
    public int Length => Keys?.Size(2) ?? 0;

    /// <summary>Adds new keys and values and returns everything cached.</summary>
    /// <param name="newKeys">Keys of the new tokens.</param>
    /// <param name="newValues">Values of the new tokens.</param>
    /// <returns>All cached keys and values, including the new ones.</returns>
    public (Tensor Keys, Tensor Values) Append(Tensor newKeys, Tensor newValues) {
        Keys = Keys is null ? newKeys : Tensor.Cat(2, Keys, newKeys);
        Values = Values is null ? newValues : Tensor.Cat(2, Values, newValues);
        return (Keys, Values);
    }

    /// <summary>Forgets the last positions.</summary>
    /// <param name="length">Number of positions that stay.</param>
    public void Truncate(int length) {
        if (length >= Length) {
            return;
        }
        Keys = length is 0 ? null : Keys!.Slice(2, 0, length);
        Values = length is 0 ? null : Values!.Slice(2, 0, length);
    }
}
