using Grove.Data;

namespace Grove.Train.Tests;

/// <summary>Tests for continuing series.</summary>
public class ForecasterTests {
    static readonly ForecastOptions Weekly = new() { Steps = 7, Season = 7 };

    /// <summary>A weekly pattern on a rising line, with some noise.</summary>
    static Tensor Series(int length, float noise = 0.5f, float slope = 0.2f) {
        Random random = new(3);
        return Tensor.FromArray([.. Enumerable.Range(0, length).Select(day => 50 + slope * day + (day % 7 is 5 or 6 ? 12 : 0) + 3 * MathF.Sin(day * 0.9f) + noise * (random.NextSingle() + random.NextSingle() + random.NextSingle() - 1.5f) * 2)], length);
    }

    /// <summary>The network sees the slope and the slow wave, which the last week alone does not show. The errors stay close to the noise.</summary>
    [Fact]
    public void BeatsTheLastSeason() {
        Tensor.Seed(1);
        BacktestResult result = Forecaster.Backtest(Series(400), Weekly, rounds: 3);
        Assert.True(result.Error < 0.5 * result.SeasonalError, result.ToString());
        Assert.InRange(result.InRange, 0.5, 1);
        Assert.Equal([379, 386, 393], result.Forecasts.Select(entry => entry.Start));
    }

    /// <summary>The seasonal error is that of a repeated week, and the future is not used: changing it leaves the earlier forecasts as they were.</summary>
    [Fact]
    public void BacktestDoesNotSeeTheFuture() {
        ForecastOptions quick = Weekly with { Epochs = 2 };
        float[] values = Series(120).ToArray(), changed = [.. values];
        for (int day = 113; day < 120; day++) {
            changed[day] = 1000;
        }
        Tensor.Seed(1);
        BacktestResult first = Forecaster.Backtest(Tensor.FromArray(values, 120), quick, rounds: 2);
        Tensor.Seed(1);
        BacktestResult second = Forecaster.Backtest(Tensor.FromArray(changed, 120), quick, rounds: 2);
        Assert.Equal(first.Forecasts[0].Forecast.Middle.ToArray(), second.Forecasts[0].Forecast.Middle.ToArray());
        Assert.Equal(first.Forecasts[1].Forecast.Middle.ToArray(), second.Forecasts[1].Forecast.Middle.ToArray());
        Assert.Equal(Enumerable.Range(106, 14).Average(day => Math.Abs(values[day] - values[day - 7])), first.SeasonalError, 1e-3);
    }

    /// <summary>Several columns, more steps than a season, a range in the right order, and the same answers after saving.</summary>
    [Fact]
    public void SeveralColumnsAndFiles() {
        Tensor.Seed(1);
        Tensor both = Tensor.Stack(1, Series(150), 1000f - 5f * Series(150));
        Forecaster model = Forecaster.Fit(both, new ForecastOptions { Steps = 10, Season = 7, Epochs = 20 });
        Forecast forecast = model.Predict(both);
        Assert.Equal([10, 2], forecast.Middle.Shape);
        Assert.All(forecast.Low.ToArray().Zip(forecast.Middle.ToArray(), forecast.High.ToArray()), entry => Assert.True(entry.First <= entry.Second && entry.Second <= entry.Third));
        Assert.InRange(forecast.Middle.Slice(1, 0, 1).Mean().Item(), 75, 95);
        Assert.InRange(forecast.Middle.Slice(1, 1, 2).Mean().Item(), 525, 625);
        string path = Path.GetTempFileName();
        try {
            model.Save(path);
            Assert.Equal(forecast.High.ToArray(), Forecaster.Load(path).Predict(both).High.ToArray());
        } finally {
            File.Delete(path);
        }
    }

    /// <summary>Unusable series and settings give a clear error.</summary>
    [Fact]
    public void BadInputsThrow() {
        Assert.Throws<ArgumentException>(() => Forecaster.Fit(Series(15), Weekly));
        Assert.Throws<ArgumentException>(() => Forecaster.Fit(Series(100) / 0f * 0f, Weekly));
        Assert.Throws<ArgumentException>(() => Forecaster.Fit(Series(100), Weekly with { InputLength = 5 }));
        Assert.Throws<ArgumentException>(() => Forecaster.Backtest(Series(60), Weekly, rounds: 8));
    }
}
