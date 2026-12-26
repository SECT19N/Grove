using Grove.Core;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Continues the made-up sales of a shop and checks how good such forecasts are.</summary>
static class ForecastSample {
    const int Days = 730, Week = 7, Ahead = 14;

    /// <summary>Tests forecasts on the past, then looks two weeks ahead.</summary>
    /// <param name="arguments">SVG file for a chart, optional.</param>
    public static void Run(string[] arguments) {
        Tensor.Seed(1);
        Tensor sales = Sales(new Random(1));
        ForecastOptions options = new() { Steps = Ahead, Season = Week, InputLength = 4 * Week };
        BacktestResult test = Forecaster.Backtest(sales, options, rounds: 6);
        Console.WriteLine($"Six times two weeks that the model did not know: {test}");

        Forecast next = Forecaster.Fit(sales, options).Predict(sales);
        float[] middle = next.Middle.ToArray(), low = next.Low.ToArray(), high = next.High.ToArray();
        for (int day = 0; day < Ahead; day++) {
            Console.WriteLine($"  in {day + 1,2} days: {middle[day],4:F0} sales, usually {low[day]:F0} to {high[day]:F0}");
        }
        if (arguments.Length > 0) {
            const int Shown = 8 * Week;
            double[] ahead = [.. Enumerable.Range(1, Ahead).Select(day => (double) day)];
            Series Line(string name, float[] values) => new(name, ahead, [.. values.Select(value => (double) value)]);
            Chart chart = Chart.Lines("Sales per day", "Days from today", [
                new Series("known", [.. Enumerable.Range(1 - Shown, Shown).Select(day => (double) day)], [.. sales.ToArray()[^Shown..].Select(value => (double) value)]), Line("forecast", middle), Line("low", low), Line("high", high)
            ]);
            chart.Save(arguments[0]);
            Console.WriteLine($"Chart: {arguments[0]}");
        }
    }

    /// <summary>More on Saturdays, less on Sundays, more in summer, slow growth, chance, and good days that are followed by good days.</summary>
    static Tensor Sales(Random random) {
        float[] sales = new float[Days];
        double mood = 0;
        for (int day = 0; day < Days; day++) {
            mood = 0.8 * mood + 8 * (random.NextDouble() + random.NextDouble() - 1);
            sales[day] = (float) (100 + 0.05 * day + 15 * Math.Sin(2 * Math.PI * day / 365) + (day % Week) switch { 5 => 40, 6 => -50, _ => 0 } + mood + 10 * (random.NextDouble() - 0.5));
        }
        return Tensor.FromArray(sales, Days);
    }
}
