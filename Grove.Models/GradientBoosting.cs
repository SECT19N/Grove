namespace Grove.Models;

/// <summary>The sums are of the first and second loss derivatives over the examples in a leaf.</summary>
public static class GradientBoosting {
    /// <summary>Best output value for a leaf.</summary>
    /// <param name="gradientSum">Sum of first derivatives in the leaf.</param>
    /// <param name="hessianSum">Sum of second derivatives in the leaf.</param>
    /// <param name="regularization">Penalty on large leaf values.</param>
    /// <returns>The best output value of the leaf.</returns>
    public static double LeafWeight(double gradientSum, double hessianSum, double regularization)
        => -gradientSum / (hessianSum + regularization);

    /// <summary>How much splitting a leaf improves the loss.</summary>
    /// <param name="leftGradient">Gradient sum of the left side.</param>
    /// <param name="leftHessian">Second-derivative sum of the left side.</param>
    /// <param name="rightGradient">Gradient sum of the right side.</param>
    /// <param name="rightHessian">Second-derivative sum of the right side.</param>
    /// <param name="regularization">Penalty on large leaf values.</param>
    /// <param name="splitPenalty">Cost of adding a split.</param>
    /// <returns>How much the split improves the objective.</returns>
    public static double SplitGain(double leftGradient, double leftHessian, double rightGradient, double rightHessian,
                                   double regularization, double splitPenalty) {
        double leftScore = leftGradient * leftGradient / (leftHessian + regularization);
        double rightScore = rightGradient * rightGradient / (rightHessian + regularization);
        double combinedGradient = leftGradient + rightGradient;
        double parentScore = combinedGradient * combinedGradient / (leftHessian + rightHessian + regularization);
        return 0.5 * (leftScore + rightScore - parentScore) - splitPenalty;
    }
}
