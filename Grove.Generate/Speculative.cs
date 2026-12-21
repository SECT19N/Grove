using Grove.Core;

namespace Grove.Generate;

public static class Speculative {
    /// <summary>A draft model proposes a token and the target model checks it. The output follows the target exactly.</summary>
    public static int VerifyToken(int proposedToken, float[] targetProbabilities, float[] draftProbabilities, Random random) {
        double acceptance = Math.Min(1.0, targetProbabilities[proposedToken] / draftProbabilities[proposedToken]);
        if (random.NextDouble() < acceptance) return proposedToken;
        var residual = new float[targetProbabilities.Length];
        float total = 0;
        for (int i = 0; i < residual.Length; i++) {
            residual[i] = Math.Max(0, targetProbabilities[i] - draftProbabilities[i]);
            total += residual[i];
        }
        for (int i = 0; i < residual.Length; i++) residual[i] /= total;
        return RandomOps.Multinomial(residual, random);
    }
}
