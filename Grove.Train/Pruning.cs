using Grove.Core;

namespace Grove.Train;

/// <summary>Removing small weights.</summary>
public static class Pruning {
    /// <summary>Magnitude pruning mask at the target sparsity.</summary>
    /// <param name="weights">Weights to prune.</param>
    /// <param name="sparsity">Share of weights to remove, from 0 to 1.</param>
    /// <returns>A tensor of zeros and ones.</returns>
    public static Tensor Mask(Tensor weights, float sparsity) {
        Tensor magnitudes = weights.Abs().Reshape(-1);
        int prunedCount = (int) (sparsity * magnitudes.Size(0));
        if (prunedCount is 0) {
            return Tensor.Ones(weights.Shape);
        }
        Tensor threshold = magnitudes.Sort().Values.Slice(0, prunedCount - 1, prunedCount);
        return weights.Abs().Gt(threshold);
    }
}
