using Grove.Core;

namespace Grove.Train;

public static class Pruning {
    /// <summary>Magnitude pruning mask at the target sparsity.</summary>
    public static Tensor Mask(Tensor weights, float sparsity) {
        var magnitudes = weights.Abs().Reshape(-1);
        int prunedCount = (int) (sparsity * magnitudes.Size(0));
        if (prunedCount == 0) return Tensor.Ones(weights.Shape);
        var threshold = magnitudes.Sort().Values.Slice(0, prunedCount - 1, prunedCount);
        return weights.Abs().Gt(threshold);
    }
}
