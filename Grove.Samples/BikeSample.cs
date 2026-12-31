using System.Globalization;
using System.IO.Compression;
using Grove.Core;
using Grove.Data;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Predicts how many bikes are rented in Washington, D.C., with and without knowing the holidays in advance.</summary>
static class BikeSample {
    const int Week = 7, Ahead = 14, Rounds = 13;

    /// <summary>Rented bikes per day in 2011 and 2012. Hadi Fanaee-T, Bike Sharing, UCI Machine Learning Repository, 2013, https://doi.org/10.24432/C5W894, licence CC BY 4.0. Downloaded when needed and not passed on.</summary>
    static CsvTable Bikes() {
        string archive = Download.Fetch(Download.DefaultFolder("bikes"), "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip", "B70182D0D0508E9ABBB79306CE5C0CEC34869000F8220175AC83D11DBE845401", allowed: true, name: "bikes.zip");
        using ZipArchive zip = ZipFile.OpenRead(archive);
        using StreamReader reader = new((zip.GetEntry("day.csv") ?? throw new InvalidDataException($"{archive} holds no day.csv.")).Open());
        return CsvTable.Read(reader);
    }

    /// <summary>Compares forecasts that know nothing about the coming days, only the weekends, and also the holidays.</summary>
    /// <param name="arguments">SVG file for a chart, optional.</param>
    public static void Run(string[] arguments) {
        CsvTable table = Bikes();
        // The table also holds the weather. It was measured on the day itself, so a forecast must not see it.
        Tensor riders = table.ToTensor("casual", "registered"), holiday = table.ToTensor("holiday");
        Tensor weekend = Tensor.FromArray([.. table.Column("weekday").Select(day => day is "0" or "6" ? 1f : 0)], table.RowCount, 1);         // 0 is Sunday
        float[] real = riders.ToArray(), isHoliday = holiday.ToArray();
        int first = table.RowCount - Rounds * Ahead;
        int[] all = [.. Enumerable.Range(first, Rounds * Ahead)], holidays = [.. all.Where(day => isHoliday[day] is 1)], weekLater = [.. all.Where(day => isHoliday[day - Week] is 1)];
        Console.WriteLine($"The last {all.Length} of {table.RowCount} days, always {Ahead} days ahead. {holidays.Length} of them are holidays, {weekLater.Length} come a week after one.");
        Console.WriteLine("Mean error in riders per day, for casual and registered ones:");
        Console.WriteLine($"  {"",-22} {"all days",9} {"holidays",9} {"week later",11}");

        // The simplest forecast: the last week that was known at the start of each round
        Print("repeating last week", [.. all.Select(day => {
            int step = (day - first) % Ahead, source = day - step - Week + step % Week;
            return (Math.Abs(real[2 * day] - real[2 * source]) + Math.Abs(real[2 * day + 1] - real[2 * source + 1])) / 2.0;
        })]);
        ForecastOptions options = new() { Steps = Ahead, Season = Week };
        float[] without = Test("nothing known", null);
        Test("weekends known", weekend);
        float[] with = Test("and holidays known", Tensor.Cat(1, weekend, holiday));

        if (arguments.Length > 0) {
            int thanksgiving = Array.IndexOf(table.Column("dteday"), "2012-11-22"), start = first + (thanksgiving - first) / Ahead * Ahead;
            Series Line(string name, int from, Func<int, double> value) {
                int[] days = [.. Enumerable.Range(from, start + Ahead - from)];
                return new Series(name, [.. days.Select(day => (double) (day - thanksgiving))], [.. days.Select(value)]);
            }
            Chart.Lines("Registered riders around Thanksgiving 2012", "Days from Thanksgiving", [
                Line("real", start - 2 * Week, day => real[2 * day + 1]), Line("nothing known", start, day => without[2 * (day - first) + 1]), Line("holidays known", start, day => with[2 * (day - first) + 1])
            ]).Save(arguments[0]);
            Console.WriteLine($"Chart: {arguments[0]}");
        }

        // Prints the mean errors and returns the forecasts of all days.
        float[] Test(string name, Tensor? known) {
            float[] middle = [.. Forecaster.Backtest(riders, options, Rounds, known).Forecasts.SelectMany(entry => entry.Forecast.Middle.ToArray())];
            Print(name, [.. all.Select((day, i) => (Math.Abs(middle[2 * i] - real[2 * day]) + Math.Abs(middle[2 * i + 1] - real[2 * day + 1])) / 2.0)]);
            return middle;
        }

        void Print(string name, double[] errors) {
            string Mean(int[] days) => days.Average(day => errors[day - first]).ToString("F0", CultureInfo.InvariantCulture);
            Console.WriteLine($"  {name,-22} {Mean(all),9} {Mean(holidays),9} {Mean(weekLater),11}");
        }
    }
}
