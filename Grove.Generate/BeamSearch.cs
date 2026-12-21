namespace Grove.Generate;

public static class BeamSearch {
    /// <summary>The length penalty stops short answers from winning.</summary>
    public static double Score(double sumLogProbability, int length, double penaltyPower = 0.6)
        => sumLogProbability / Math.Pow((5.0 + length) / 6.0, penaltyPower);
}
