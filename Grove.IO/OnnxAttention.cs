using Grove.Core;
using Grove.Nn;

namespace Grove.IO;

/// <summary>The operations of ONNX Runtime that do a whole attention layer in one step.</summary>
static class OnnxAttention {
    /// <summary>GroupQueryAttention: several query heads share a head for keys and values. Earlier tokens come in and go out as keys and values.</summary>
    public static OnnxOperation Grouped(OnnxStep step) {
        int heads = step.Whole("num_heads", 0), shared = step.Whole("kv_num_heads", 0), window = step.Whole("local_window_size", -1);
        bool isRotary = step.Whole("do_rotary", 0) is 1, isInterleaved = step.Whole("rotary_interleaved", 0) is 1, isCausal = step.Whole("causal", 1) is 1;
        float scale = step.Real("scale", 0), limit = step.Real("softcap", 0);
        foreach (string setting in new[] { "smooth_softmax", "qk_output", "sliding_window_cache", "kv_cache_bit_width" }) {
            if (step.Whole(setting, 0) > 0) {
                throw new NotSupportedException(setting);
            }
        }
        if (step.Inputs.Skip(11).Any(name => name.Length > 0)) {
            throw new NotSupportedException("one of the inputs after attention_bias");
        }
        if (step.Uses(3)) {
            throw new NotSupportedException("the scores as an output");
        }
        return inputs => {
            Tensor query = inputs[0]!.Tensor;
            int batch = query.Size(0), time = query.Size(1);
            Tensor queries, keys, values;
            if (inputs[1] is OnnxValue key) {
                (queries, keys, values) = (Attention.SplitHeads(query, heads), Attention.SplitHeads(key.Tensor, shared), Attention.SplitHeads(inputs[2]!.Tensor, shared));
            } else {
                int size = query.Size(2) / (heads + 2 * shared);
                queries = Attention.SplitHeads(query.Slice(2, 0, heads * size), heads);
                keys = Attention.SplitHeads(query.Slice(2, heads * size, (heads + shared) * size), shared);
                values = Attention.SplitHeads(query.Slice(2, (heads + shared) * size, query.Size(2)), shared);
            }
            OnnxValue? pastKeys = inputs[3], pastValues = inputs[4];
            int past = pastKeys?.Shape[2] ?? 0, total = inputs[6]!.Sizes[0];
            int[] lengths = Array.ConvertAll(inputs[5]!.Sizes, last => last + 1);
            if (total != past + time) {
                throw new NotSupportedException($"a store with room for more tokens than there are ({past} earlier and {time} new ones, but {total} in all).");
            }
            if (lengths.Length != batch || lengths.Any(length => length < 1 || length > total)) {
                throw new ArgumentException($"seqlens_k does not fit {batch} texts with up to {total} tokens.");
            }
            // Where the new tokens of each text begin. Only texts that start now can be filled up behind their end.
            int[] starts = Array.ConvertAll(lengths, length => past is 0 ? 0 : length - time);
            if (starts.Any(start => start < 0)) {
                throw new NotSupportedException("new tokens that are filled up, together with earlier ones.");
            }
            if (isRotary) {
                // Texts that start now count on from the first position, as in ONNX Runtime.
                float[] places = inputs.ElementAtOrDefault(9) is OnnxValue given ? past > 0 ? given.Tensor.ToArray() : [.. Enumerable.Range(0, batch * time).Select(place => given.Numbers[0] + (float) (place % time))] : [.. starts.SelectMany(start => Enumerable.Range(start, time)).Select(place => (float) place)];
                if (places.Length != batch * time) {
                    throw new ArgumentException($"position_ids has {places.Length} numbers for {batch * time} tokens.");
                }
                Tensor positions = Tensor.FromArray(places, batch, time), cosines = inputs[7]!.Tensor, sines = inputs[8]!.Tensor;
                (queries, keys) = (Turn(queries, positions, cosines, sines, isInterleaved), Turn(keys, positions, cosines, sines, isInterleaved));
            }
            (keys, values) = (Join(pastKeys, keys), Join(pastValues, values));
            (OnnxValue presentKeys, OnnxValue presentValues) = (new(keys), new(values));
            if (shared != heads) {
                (keys, values) = (keys.RepeatInterleave(heads / shared, 1), values.RepeatInterleave(heads / shared, 1));
            }
            Tensor? mask = Mask();
            if (inputs.ElementAtOrDefault(10) is OnnxValue bias) {
                mask = mask is null ? bias.Tensor : mask + bias.Tensor;
            }
            Tensor attended = Attention.Weights(queries, keys, mask, scale is 0 ? null : scale, limit is 0 ? null : limit).MatMul(values);
            return [new OnnxValue(Attention.JoinHeads(attended)), presentKeys, presentValues];

            // Shorter texts have a gap between their earlier tokens and the end of the store, so the new ones go there.
            Tensor Join(OnnxValue? earlier, Tensor added) {
                if (past is 0) {
                    return added;
                }
                Tensor before = earlier!.Tensor;
                if (starts.All(start => start == past)) {
                    return Tensor.Cat(2, before, added);
                }
                return Tensor.Cat(0, [.. starts.Select((start, text) => {
                    Tensor[] parts = [before.Slice(0, text, text + 1).Slice(2, 0, start), added.Slice(0, text, text + 1), Tensor.Zeros(1, added.Size(1), past - start, added.Size(3))];
                    return Tensor.Cat(2, [.. parts.Where(part => part.Size(2) > 0)]);
                })]);
            }

            Tensor? Mask() {
                if (time is 1 && window < 1 && lengths.All(length => length == total)) {
                    return null;
                }
                float[] mask = new float[batch * time * total];
                for (int text = 0; text < batch; text++) {
                    for (int row = 0; row < time; row++) {
                        int last = starts[text] + row;
                        for (int column = 0; column < total; column++) {
                            bool isSeen = column < lengths[text] && (!isCausal || column <= last && (window < 1 || column > last - window));
                            mask[(text * time + row) * total + column] = isSeen ? 0 : float.NegativeInfinity;
                        }
                    }
                }
                return Tensor.FromArray(mask, batch, 1, time, total);
            }
        };
    }

    /// <summary>RotaryEmbedding: turns pairs of features by angles from a table.</summary>
    public static OnnxOperation Rotate(OnnxStep step) {
        bool isInterleaved = step.Whole("interleaved", 0) is 1;
        int heads = step.Whole("num_heads", 0);
        if (step.Whole("is_packed_batching", 0) is not 0) {
            throw new NotSupportedException("is_packed_batching");
        }
        if (step.Real("scale", 1) is not 1) {
            throw new NotSupportedException("scale");
        }
        return inputs => {
            Tensor value = inputs[0]!.Tensor, cosines = inputs[2]!.Tensor, sines = inputs[3]!.Tensor;
            bool isFlat = value.Rank is 3;
            Tensor split = isFlat ? Attention.SplitHeads(value, heads > 0 ? heads : value.Size(2) / (2 * cosines.Size(1))) : value;
            int batch = split.Size(0), time = split.Size(2);
            Tensor positions = inputs[1]!.Tensor;
            positions = positions.Rank is 2 ? positions : (Tensor.Arange(time) + positions.Reshape(1)).Reshape(1, time).Expand(batch, time);
            Tensor turned = Turn(split, positions, cosines, sines, isInterleaved);
            return [new OnnxValue(isFlat ? Attention.JoinHeads(turned) : turned)];
        };
    }

    /// <summary>Turns pairs of features. Those without a place in the tables stay as they are.</summary>
    /// <param name="value">Shaped [batch, heads, time, headSize].</param>
    /// <param name="positions">Shaped [batch, time].</param>
    /// <param name="cosines">For each position and pair, [positions, pairs].</param>
    /// <param name="sines">The same for the sines.</param>
    /// <param name="isInterleaved">Whether the two of a pair are neighbours. Otherwise they are half of the features apart.</param>
    static Tensor Turn(Tensor value, Tensor positions, Tensor cosines, Tensor sines, bool isInterleaved) {
        int batch = value.Size(0), time = value.Size(2), size = value.Size(3), pairs = cosines.Size(1), turned = 2 * pairs;
        if (turned > size) {
            throw new ArgumentException($"The tables have {pairs} pairs, and a head has only {size} features.");
        }
        Tensor index = positions.Reshape(-1);
        (Tensor cosine, Tensor sine) = (cosines.IndexSelect(0, index).Reshape(batch, 1, time, pairs), sines.IndexSelect(0, index).Reshape(batch, 1, time, pairs));
        Tensor own = turned == size ? value : value.Slice(3, 0, turned), result;
        if (isInterleaved) {
            Tensor both = own.Reshape(batch, value.Size(1), time, pairs, 2);
            (Tensor first, Tensor second) = (both.Slice(4, 0, 1).Squeeze(4), both.Slice(4, 1, 2).Squeeze(4));
            result = Tensor.Cat(4, (first * cosine - second * sine).Unsqueeze(4), (second * cosine + first * sine).Unsqueeze(4)).Reshape(own.Shape);
        } else {
            (Tensor first, Tensor second) = (own.Slice(3, 0, pairs), own.Slice(3, pairs, turned));
            result = Tensor.Cat(3, first * cosine - second * sine, second * cosine + first * sine);
        }
        return turned == size ? result : Tensor.Cat(3, result, value.Slice(3, turned, size));
    }

    /// <summary>MultiHeadAttention: the usual attention, with an input for each of queries, keys and values.</summary>
    public static OnnxOperation MultiHead(OnnxStep step) {
        int heads = step.Whole("num_heads", 0);
        float hidden = step.Real("mask_filter_value", -10000), scale = step.Real("scale", 0);
        bool isCausal = step.Whole("unidirectional", 0) is 1;
        if (step.Inputs.Skip(8).Any(name => name.Length > 0)) {
            throw new NotSupportedException("one of the inputs after past_value");
        }
        if (step.Uses(3)) {
            throw new NotSupportedException("the scores as an output");
        }
        return inputs => {
            Tensor query = inputs[0]!.Tensor;
            if (inputs.ElementAtOrDefault(1) is null || inputs.ElementAtOrDefault(2) is null) {
                throw new NotSupportedException("queries, keys and values in one input.");
            }
            Tensor key = inputs[1]!.Tensor, value = inputs[2]!.Tensor;
            if (query.Rank is not 3 || key.Rank is not 3 || value.Rank is not 3) {
                throw new NotSupportedException("queries, keys and values that are joined or cut into heads already.");
            }
            if (inputs.ElementAtOrDefault(3) is OnnxValue shift) {
                int size = query.Size(2);
                query += shift.Tensor.Slice(0, 0, size);
                key += shift.Tensor.Slice(0, size, 2 * size);
                value += shift.Tensor.Slice(0, 2 * size, 2 * size + value.Size(2));
            }
            (Tensor queries, Tensor keys, Tensor values) = (Attention.SplitHeads(query, heads), Attention.SplitHeads(key, heads), Attention.SplitHeads(value, heads));
            if (inputs.ElementAtOrDefault(6) is OnnxValue { Shape: [_, _, > 0, _] } past) {
                (keys, values) = (Tensor.Cat(2, past.Tensor, keys), Tensor.Cat(2, inputs[7]!.Tensor, values));
            }
            int batch = queries.Size(0), time = queries.Size(2), total = keys.Size(2);
            Tensor? mask = null;
            if (inputs.ElementAtOrDefault(4) is OnnxValue padding) {
                Tensor keep = padding.Tensor;
                keep = padding.Shape switch {
                    [int texts] when texts == batch => Tensor.Arange(total).Unsqueeze(0).Lt(keep.Unsqueeze(1)).Reshape(batch, 1, 1, total),
                    [int texts, int length] when texts == batch && length == total => keep.Reshape(batch, 1, 1, total),
                    [int texts, int rows, int length] when texts == batch && rows == time && length == total => keep.Unsqueeze(1),
                    _ => throw new NotSupportedException($"a mask shaped [{string.Join(", ", padding.Shape)}].")
                };
                mask = keep.Eq(0) * hidden;
            }
            if (isCausal) {
                Tensor later = Tensor.Where((Tensor.Arange(total).Unsqueeze(0) - Tensor.Arange(time).Unsqueeze(1)).Gt(total - time), Tensor.Full(hidden, 1), Tensor.Zeros(1));
                mask = mask is null ? later : mask + later;
            }
            if (inputs.ElementAtOrDefault(5) is OnnxValue bias) {
                mask = mask is null ? bias.Tensor : mask + bias.Tensor;
            }
            Tensor attended = Attention.Weights(queries, keys, mask, scale is 0 ? null : scale).MatMul(values);
            return [new OnnxValue(Attention.JoinHeads(attended)), new OnnxValue(keys), new OnnxValue(values)];
        };
    }
}
