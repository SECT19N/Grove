namespace Grove.Models;

/// <summary>The sums are of the first and second loss derivatives over the examples in a leaf.</summary>
public static class GradientBoosting {
    public static double LeafWeight(double gradientSum, double hessianSum, double regularization)
        => -gradientSum / (hessianSum + regularization);

    public static double SplitGain(double leftGradient, double leftHessian, double rightGradient, double rightHessian,
                                   double regularization, double splitPenalty) {
        double leftScore = leftGradient * leftGradient / (leftHessian + regularization);
        double rightScore = rightGradient * rightGradient / (rightHessian + regularization);
        double combinedGradient = leftGradient + rightGradient;
        double parentScore = combinedGradient * combinedGradient / (leftHessian + rightHessian + regularization);
        return 0.5 * (leftScore + rightScore - parentScore) - splitPenalty;
    }
}
