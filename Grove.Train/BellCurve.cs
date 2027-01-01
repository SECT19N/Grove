using Grove.Core;

namespace Grove.Train;

/// <summary>Chances of numbers that are drawn from a bell curve. Building blocks for agents whose actions are amounts.</summary>
public static class BellCurve {
    /// <summary>Logarithm of the root of two pi.</summary>
    internal const float LogRoot = 0.91893853f;

    /// <summary>Draws one number with middle 0 and width 1.</summary>
    /// <param name="random">Random number source.</param>
    /// <returns>The number.</returns>
    public static double Draw(Random random) => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());

    /// <summary>Logarithm of the density, added up over the numbers of each row.</summary>
    /// <param name="values">Drawn numbers, [batch, size].</param>
    /// <param name="middles">Middles of the curves, [batch, size].</param>
    /// <param name="logWidths">Logarithm of the widths (standard deviations), [batch, size] or [size].</param>
    /// <returns>One number per row, [batch].</returns>
    public static Tensor LogDensity(Tensor values, Tensor middles, Tensor logWidths) => (((values - middles) * (-logWidths).Exp()).Square() * -0.5f - logWidths - LogRoot).Sum(1);

    /// <summary>The same for numbers that are squashed into -1 to 1 by tanh after drawing. Squashing pushes the numbers together at both ends, so the density there grows.</summary>
    /// <param name="values">Drawn numbers before the squashing, [batch, size]. The numbers after it would not do, because those near the ends are rounded to 1.</param>
    /// <param name="middles">Middles of the curves before the squashing, [batch, size].</param>
    /// <param name="logWidths">Logarithm of the widths before the squashing, [batch, size] or [size].</param>
    /// <returns>One number per row, [batch].</returns>
    public static Tensor SquashedLogDensity(Tensor values, Tensor middles, Tensor logWidths) {
        // log(1 - tanh(x)^2), written so that it does not become log(0) for large x.
        Tensor slope = 2f * (MathF.Log(2) - values - (-2f * values).Softplus());
        return LogDensity(values, middles, logWidths) - slope.Sum(1);
    }
}
