using Grove.Data;
using Grove.IO;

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

    /// <summary>Sales with a weekly pattern, and holidays at irregular distances on which 30 more are sold.</summary>
    static (Tensor Sales, Tensor Holidays) Shop(int length) {
        Random random = new(5);
        float[] holidays = new float[length];
        for (int day = 4; day < length; day += random.Next(9, 24)) {
            holidays[day] = 1;
        }
        Tensor known = Tensor.FromArray(holidays, length);
        return (Series(length, slope: 0) + 30f * known, known);
    }

    /// <summary>With the holidays, the days themselves and those a week later, when the repeated week is wrong, are predicted much better.</summary>
    [Fact]
    public void KnownHolidaysHelp() {
        (Tensor sales, Tensor holidays) = Shop(500);
        float[] real = sales.ToArray(), special = holidays.ToArray();
        (double Holiday, double WeekLater) Errors(Tensor? known) {
            Tensor.Seed(1);
            BacktestResult result = Forecaster.Backtest(sales, Weekly, rounds: 10, known);
            (int Day, double Error)[] days = [.. result.Forecasts.SelectMany(entry => entry.Forecast.Middle.ToArray().Select((value, step) => (entry.Start + step, (double) Math.Abs(value - real[entry.Start + step]))))];
            return (days.Where(entry => special[entry.Day] is 1).Average(entry => entry.Error), days.Where(entry => special[entry.Day - 7] is 1).Average(entry => entry.Error));
        }
        (double Holiday, double WeekLater) without = Errors(null), with = Errors(holidays);
        Assert.True(with.Holiday < 0.4 * without.Holiday, $"holidays: {with.Holiday} with and {without.Holiday} without the table");
        Assert.True(with.WeekLater < 0.7 * without.WeekLater, $"a week later: {with.WeekLater} with and {without.WeekLater} without the table");
    }

    /// <summary>A round sees what is known about its own days, but nothing about later ones.</summary>
    [Fact]
    public void BacktestDoesNotSeeLaterKnownValues() {
        ForecastOptions quick = Weekly with { Epochs = 2 };
        (Tensor sales, Tensor holidays) = Shop(120);
        float[] changedSales = sales.ToArray(), changedKnown = holidays.ToArray();
        for (int day = 113; day < 120; day++) {
            changedSales[day] = 1000;
            changedKnown[day] = 5;
        }
        Forecast[] Rounds(Tensor series, Tensor known) {
            Tensor.Seed(1);
            return [.. Forecaster.Backtest(series, quick, rounds: 2, known).Forecasts.Select(entry => entry.Forecast)];
        }
        Forecast[] first = Rounds(sales, holidays), second = Rounds(Tensor.FromArray(changedSales, 120), Tensor.FromArray(changedKnown, 120));
        Assert.Equal(first[0].Middle.ToArray(), second[0].Middle.ToArray());
        Assert.NotEqual(first[1].Middle.ToArray(), second[1].Middle.ToArray());
    }

    /// <summary>Several columns on both sides, one of which never changes. Rows that are not needed make no difference, and a file keeps everything.</summary>
    [Fact]
    public void KnownColumnsAndFiles() {
        (Tensor all, Tensor holidays) = Shop(160);
        Tensor sales = all.Slice(0, 0, 150), both = Tensor.Stack(1, sales, 500f - sales), known = Tensor.Stack(1, holidays, Tensor.Full(3, 160), 1000f + 50f * holidays);
        ForecastOptions quick = Weekly with { Epochs = 3 };
        Tensor.Seed(1);
        Forecaster model = Forecaster.Fit(both, quick, known);
        Tensor.Seed(1);
        Forecaster exact = Forecaster.Fit(both, quick, known.Slice(0, 0, 150));
        float[] expected = model.Predict(both, known).High.ToArray();
        Assert.All(expected, value => Assert.True(float.IsFinite(value)));
        Assert.Equal(expected, exact.Predict(both, known.Slice(0, 0, 157)).High.ToArray());
        string path = Path.GetTempFileName();
        try {
            model.Save(path);
            Assert.Equal(expected, Forecaster.Load(path).Predict(both, known).High.ToArray());
            Forecaster.Fit(both, quick).Save(path);
            Assert.DoesNotContain("known", ModelFile.Open(path).Notes["forecaster"]);           // the same file as before there were such tables
            Assert.Equal([7, 2], Forecaster.Load(path).Predict(both).Middle.Shape);
        } finally {
            File.Delete(path);
        }
    }

    /// <summary>Tables that do not fit the series or the model give a clear error.</summary>
    [Fact]
    public void BadKnownValuesThrow() {
        ForecastOptions quick = Weekly with { Epochs = 1 };
        Tensor sales = Series(100), known = Tensor.Zeros(107);
        Forecaster with = Forecaster.Fit(sales, quick, known), without = Forecaster.Fit(sales, quick);
        Assert.Contains("at least 100", Assert.Throws<ArgumentException>(() => Forecaster.Fit(sales, quick, Tensor.Zeros(99))).Message);
        Assert.Contains("at least 100", Assert.Throws<ArgumentException>(() => Forecaster.Backtest(sales, quick, 2, Tensor.Zeros(99))).Message);
        Assert.Contains("at least 107", Assert.Throws<ArgumentException>(() => with.Predict(sales, Tensor.Zeros(106))).Message);
        Assert.Contains("missing", Assert.Throws<ArgumentException>(() => Forecaster.Fit(sales, quick, Tensor.Full(float.NaN, 100))).Message);
        Assert.Contains("shaped", Assert.Throws<ArgumentException>(() => Forecaster.Fit(sales, quick, Tensor.Zeros(100, 1, 1))).Message);
        Assert.Contains("1 columns", Assert.Throws<ArgumentException>(() => with.Predict(sales, Tensor.Zeros(107, 2))).Message);
        Assert.Contains("trained with", Assert.Throws<ArgumentException>(() => with.Predict(sales)).Message);
        Assert.Contains("trained without", Assert.Throws<ArgumentException>(() => without.Predict(sales, known)).Message);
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
