using Grove.Core;

namespace Grove.Nn;

/// <summary>Attention functions.</summary>
public static class Attention {
    /// <summary>softmax(queries * keys transposed / sqrt(features) + mask) * values. Shapes are [..., time, features].</summary>
    /// <param name="queries">What each position is looking for.</param>
    /// <param name="keys">What each position offers.</param>
    /// <param name="values">What is passed on when a key matches.</param>
    /// <param name="mask">Added to the scores: 0 keeps, minus infinity blocks.</param>
    /// <returns>The attended values.</returns>
    public static Tensor ScaledDotProduct(Tensor queries, Tensor keys, Tensor values, Tensor? mask = null) => Weights(queries, keys, mask).MatMul(values);

    /// <summary>How much each query takes from each key: softmax(queries * keys transposed / sqrt(features) + mask).</summary>
    /// <param name="queries">What each position is looking for, [..., time, features].</param>
    /// <param name="keys">What each position offers, [..., contextTime, features].</param>
    /// <param name="mask">Added to the scores: 0 keeps, minus infinity blocks.</param>
    /// <param name="scale">Number to multiply the scores with, or null for 1 / sqrt(features).</param>
    /// <param name="limit">Bends large scores, so that none is further from 0 than this, as in Gemma 2. Null leaves them.</param>
    /// <returns>Shares shaped [..., time, contextTime]. Each row adds up to 1.</returns>
    public static Tensor Weights(Tensor queries, Tensor keys, Tensor? mask = null, float? scale = null, float? limit = null) {
        Tensor scores = scale is float factor ? queries.MatMul(keys.T) * factor : queries.MatMul(keys.T) / MathF.Sqrt(queries.Size(-1));
        if (limit is float most) {
            scores = Limit(scores, most);
        }
        if (mask is not null) {
            scores = scores + mask;
        }
        return Activations.Softmax(scores, -1);
    }

    /// <summary>Bends large scores, so that none is further from 0 than a limit: limit * tanh(scores / limit). Small ones hardly change.</summary>
    /// <param name="scores">Any scores.</param>
    /// <param name="limit">The limit, above 0.</param>
    /// <returns>The bent scores.</returns>
    public static Tensor Limit(Tensor scores, float limit) => (scores / limit).Tanh() * limit;

    /// <summary>Compares contents with distances: how well each query fits the distance to each key, plus how well each key fits the distance to each query, as DeBERTa does.</summary>
    /// <param name="queries">What each position is looking for, [batch, heads, time, headSize].</param>
    /// <param name="keys">What each position offers, [batch, heads, time, headSize].</param>
    /// <param name="distanceQueries">What each group of distances is looking for, [1, heads, groups, headSize].</param>
    /// <param name="distanceKeys">What each group of distances offers, [1, heads, groups, headSize].</param>
    /// <param name="groups">Group of each pair of positions, [query, key].</param>
    /// <returns>Scores shaped [batch, heads, query, key], not yet divided by anything.</returns>
    public static Tensor DistanceScores(Tensor queries, Tensor keys, Tensor distanceQueries, Tensor distanceKeys, Tensor groups) {
        int[] shape = [queries.Size(0), queries.Size(1), groups.Size(0), groups.Size(1)];
        Tensor contents = queries.MatMul(distanceKeys.T).Gather(-1, groups.Expand(shape));
        return contents + keys.MatMul(distanceQueries.T).Gather(-1, groups.T.Expand(shape)).T;
    }

    /// <summary>0 keeps a score and minus infinity blocks it.</summary>
    /// <param name="length">Number of positions.</param>
    /// <param name="window">How many positions back can be seen, including the current one.</param>
    /// <returns>A square mask with 0 where attention is allowed and negative infinity elsewhere.</returns>
    public static Tensor CausalMask(int length, int window = int.MaxValue) {
        Tensor queryPosition = Tensor.Arange(length).Unsqueeze(1);
        Tensor keyPosition = Tensor.Arange(length).Unsqueeze(0);
        Tensor keep = queryPosition.Ge(keyPosition) * keyPosition.Gt(queryPosition - (float) window);
        return Tensor.Where(keep, Tensor.Zeros(1), Tensor.Full(float.NegativeInfinity, 1));
    }

    /// <summary>Lets each position see only the ones near it, in both directions. 0 keeps a score and minus infinity blocks it.</summary>
    /// <param name="length">Number of positions.</param>
    /// <param name="window">How many positions can be seen on each side, including the current one.</param>
    /// <returns>A square mask with 0 where attention is allowed and negative infinity elsewhere.</returns>
    public static Tensor NearMask(int length, int window) {
        Tensor distance = (Tensor.Arange(length).Unsqueeze(1) - Tensor.Arange(length).Unsqueeze(0)).Abs();
        return Tensor.Where(distance.Ge(window), Tensor.Full(float.NegativeInfinity, 1), Tensor.Zeros(1));
    }

    /// <summary>The query heads share a smaller number of key and value heads. Weights are [in, out]: queryWeights and outputWeights [features, features]; keyWeights and valueWeights [features, keyValueHeads * headSize].</summary>
    /// <param name="input">Shape [batch, time, features].</param>
    /// <param name="queryWeights">Projection to queries.</param>
    /// <param name="keyWeights">Projection to keys.</param>
    /// <param name="valueWeights">Projection to values.</param>
    /// <param name="outputWeights">Projection of the combined heads.</param>
    /// <param name="queryHeads">Number of query heads.</param>
    /// <param name="keyValueHeads">Number of key and value heads.</param>
    /// <param name="mask">Added to the scores: 0 keeps, minus infinity blocks.</param>
    /// <returns>Tensor shaped like the input.</returns>
    public static Tensor MultiHead(Tensor input, Tensor queryWeights, Tensor keyWeights, Tensor valueWeights, Tensor outputWeights,
                                   int queryHeads, int keyValueHeads, Tensor? mask = null) {
        int batch = input.Size(0), time = input.Size(1), features = input.Size(2), headSize = features / queryHeads;
        Tensor queries = input.MatMul(queryWeights).Reshape(batch, time, queryHeads, headSize).Transpose(1, 2);    // [batch, queryHeads, time, headSize]
        Tensor keys = input.MatMul(keyWeights).Reshape(batch, time, keyValueHeads, headSize).Transpose(1, 2);      // [batch, keyValueHeads, time, headSize]
        Tensor values = input.MatMul(valueWeights).Reshape(batch, time, keyValueHeads, headSize).Transpose(1, 2);
        keys = keys.RepeatInterleave(queryHeads / keyValueHeads, 1);                                             // one copy per query head it serves
        values = values.RepeatInterleave(queryHeads / keyValueHeads, 1);
        Tensor attended = ScaledDotProduct(queries, keys, values, mask);
        return attended.Transpose(1, 2).Reshape(batch, time, features).MatMul(outputWeights);
    }

    /// <summary>Walks the keys in blocks with a running max, so the full score matrix is never stored. queries [queryCount, features], keys and values [keyCount, features].</summary>
    /// <param name="queries">Query rows.</param>
    /// <param name="keys">Key rows.</param>
    /// <param name="values">Value rows.</param>
    /// <param name="blockSize">Keys handled at a time.</param>
    /// <returns>The attended values.</returns>
    public static Tensor OnlineSoftmax(Tensor queries, Tensor keys, Tensor values, int blockSize) {
        int keyCount = keys.Size(0);
        float scale = 1f / MathF.Sqrt(queries.Size(-1));
        Tensor runningMax = Tensor.Full(float.NegativeInfinity, queries.Size(0), 1);
        Tensor runningSum = Tensor.Zeros(queries.Size(0), 1);
        Tensor runningOutput = Tensor.Zeros(queries.Size(0), values.Size(1));
        for (int start = 0; start < keyCount; start += blockSize) {
            int end = Math.Min(start + blockSize, keyCount);
            Tensor scores = queries.MatMul(keys.Slice(0, start, end).T) * scale;
            Tensor newMax = runningMax.Maximum(scores.Max(-1, keepDim: true));
            Tensor correction = (runningMax - newMax).Exp();
            Tensor weights = (scores - newMax).Exp();
            runningSum = correction * runningSum + weights.Sum(-1, keepDim: true);
            runningOutput = correction * runningOutput + weights.MatMul(values.Slice(0, start, end));
            runningMax = newMax;
        }
        return runningOutput / runningSum;
    }

    /// <summary>Cuts each vector into one part per head.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="heads">Number of heads.</param>
    /// <returns>Tensor shaped [batch, heads, time, headSize].</returns>
    public static Tensor SplitHeads(Tensor input, int heads)
        => input.Reshape(input.Size(0), input.Size(1), heads, input.Size(2) / heads).Transpose(1, 2);

    /// <summary>Puts the parts of all heads back together.</summary>
    /// <param name="input">Tensor shaped [batch, heads, time, headSize].</param>
    /// <returns>Tensor shaped [batch, time, features].</returns>
    public static Tensor JoinHeads(Tensor input)
        => input.Transpose(1, 2).Reshape(input.Size(0), input.Size(2), input.Size(1) * input.Size(3));

    /// <summary>Hides padded positions from every query.</summary>
    /// <param name="keep">1 for real tokens and 0 for padding, shaped [batch, time].</param>
    /// <returns>A mask shaped [batch, 1, 1, time] to add to the scores.</returns>
    public static Tensor PaddingMask(Tensor keep)
        => Tensor.Where(keep, Tensor.Zeros(1), Tensor.Full(float.NegativeInfinity, 1)).Unsqueeze(1).Unsqueeze(1);
}
