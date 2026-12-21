using Grove.Core;

namespace Grove.Nn;

public static class Attention {
    /// <summary>softmax(queries * keys transposed / sqrt(features) + mask) * values. Shapes are [..., time, features].</summary>
    public static Tensor ScaledDotProduct(Tensor queries, Tensor keys, Tensor values, Tensor? mask = null) {
        var scores = queries.MatMul(keys.T) / MathF.Sqrt(queries.Size(-1));
        if (mask is not null) scores = scores + mask;
        return Activations.Softmax(scores, -1).MatMul(values);
    }

    /// <summary>0 keeps a score and minus infinity blocks it.</summary>
    public static Tensor CausalMask(int length, int window = int.MaxValue) {
        var queryPosition = Tensor.Arange(length).Unsqueeze(1);
        var keyPosition = Tensor.Arange(length).Unsqueeze(0);
        var keep = queryPosition.Ge(keyPosition) * keyPosition.Gt(queryPosition - (float) window);
        return Tensor.Where(keep, Tensor.Zeros(1), Tensor.Full(float.NegativeInfinity, 1));
    }

    /// <summary>
    /// The query heads share a smaller number of key and value heads. Weights are [in, out]:
    /// queryWeights and outputWeights [features, features]; keyWeights and valueWeights [features, keyValueHeads * headSize].
    /// </summary>
    public static Tensor MultiHead(Tensor input, Tensor queryWeights, Tensor keyWeights, Tensor valueWeights, Tensor outputWeights,
                                   int queryHeads, int keyValueHeads, Tensor? mask = null) {
        int batch = input.Size(0), time = input.Size(1), features = input.Size(2), headSize = features / queryHeads;
        var queries = input.MatMul(queryWeights).Reshape(batch, time, queryHeads, headSize).Transpose(1, 2);    // [batch, queryHeads, time, headSize]
        var keys = input.MatMul(keyWeights).Reshape(batch, time, keyValueHeads, headSize).Transpose(1, 2);      // [batch, keyValueHeads, time, headSize]
        var values = input.MatMul(valueWeights).Reshape(batch, time, keyValueHeads, headSize).Transpose(1, 2);
        keys = keys.RepeatInterleave(queryHeads / keyValueHeads, 1);                                             // one copy per query head it serves
        values = values.RepeatInterleave(queryHeads / keyValueHeads, 1);
        var attended = ScaledDotProduct(queries, keys, values, mask);
        return attended.Transpose(1, 2).Reshape(batch, time, features).MatMul(outputWeights);
    }

    /// <summary>
    /// Walks the keys in blocks with a running max, so the full score matrix is never stored.
    /// queries [queryCount, features], keys and values [keyCount, features].
    /// </summary>
    public static Tensor OnlineSoftmax(Tensor queries, Tensor keys, Tensor values, int blockSize) {
        int keyCount = keys.Size(0);
        float scale = 1f / MathF.Sqrt(queries.Size(-1));
        var runningMax = Tensor.Full(float.NegativeInfinity, queries.Size(0), 1);
        var runningSum = Tensor.Zeros(queries.Size(0), 1);
        var runningOutput = Tensor.Zeros(queries.Size(0), values.Size(1));
        for (int start = 0; start < keyCount; start += blockSize) {
            int end = Math.Min(start + blockSize, keyCount);
            var scores = queries.MatMul(keys.Slice(0, start, end).T) * scale;
            var newMax = runningMax.Maximum(scores.Max(-1, keepDim: true));
            var correction = (runningMax - newMax).Exp();
            var weights = (scores - newMax).Exp();
            runningSum = correction * runningSum + weights.Sum(-1, keepDim: true);
            runningOutput = correction * runningOutput + weights.MatMul(values.Slice(0, start, end));
            runningMax = newMax;
        }
        return runningOutput / runningSum;
    }
}
