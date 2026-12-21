namespace Grove.Core;

/// <summary>Central difference per element. Run real checks in double precision.</summary>
public static class GradCheck {
    public static double MaxRelError(Func<double[], double> function, double[] input, double[] analyticGradient, double step = 1e-5) {
        double worstError = 0;
        for (int i = 0; i < input.Length; i++) {
            double original = input[i];
            input[i] = original + step; double valueAbove = function(input);
            input[i] = original - step; double valueBelow = function(input);
            input[i] = original;
            double numericGradient = (valueAbove - valueBelow) / (2 * step);
            double largestMagnitude = Math.Max(Math.Max(Math.Abs(analyticGradient[i]), Math.Abs(numericGradient)), 1e-8);
            double error = Math.Abs(analyticGradient[i] - numericGradient) / largestMagnitude;
            worstError = Math.Max(worstError, error);
        }
        return worstError;
    }
}
