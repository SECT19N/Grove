using Grove.Core;

namespace Grove.Nn;

public static class Regularization {
    /// <summary>Inverted dropout scales at train time, so eval is the identity.</summary>
    public static Tensor Dropout(Tensor input, float dropProbability, bool training) {
        if (!training || dropProbability == 0) return input;
        var mask = Tensor.Rand(input.Shape).Ge(dropProbability);
        return input * mask / (1 - dropProbability);
    }

    /// <summary>Drops a whole residual branch for each sample. Usage: output = input + DropPath(layer(input), ...).</summary>
    public static Tensor DropPath(Tensor branch, float dropProbability, bool training) {
        if (!training || dropProbability == 0) return branch;
        var maskShape = new int[branch.Rank];
        Array.Fill(maskShape, 1);
        maskShape[0] = branch.Size(0);
        var mask = Tensor.Rand(maskShape).Ge(dropProbability);
        return branch * mask / (1 - dropProbability);
    }
}
