# Tables and forecasts

## Your own tables

```csharp
CsvTable[] parts = CsvTable.Load("houses.csv").Split(new Random(1), 0.8, 0.2);
TablePreparation preparation = TablePreparation.Fit(parts[0], target: "price");    // from the training rows only
Console.WriteLine(preparation);                                                    // what it decided about each column

TableModel model = new(Networks.Mlp([64, 32], preparation.OutputCount), preparation);
model.Fit(parts[0], epochs: 60, validation: parts[1]);
Console.WriteLine($"{model.ScoreName} {model.Score(parts[1]):F3}");
model.Save("houses.safetensors");

string[] prices = TableModel.Load("houses.safetensors").Predict(CsvTable.Load("new.csv"));
```

- **Gaps:** numbers and dates get the median, and an extra input tells the model where a value was missing. Texts get a category of their own. Empty fields, `NA`, `N/A`, `NaN`, `null`, `?` and `-` count as missing.
- **Dates** become days, year, month, day and weekday. December is next to January. For dates such as 03/04/2024, name the format in `TableOptions.DateFormats`.
- **Texts** with few different values become categories. Rare ones are joined, and new ones do no harm later. Columns with too many different texts are left out.
- **The target** can be a class or a number. `TableOptions` overrides every automatic choice.
- `model.ColumnWorth(parts[1], new Random(1))` tells which columns matter.
- For small tables, `BoostedTrees` are often the better first try. They take the same `preparation.Samples(table)`. The sample `table` compares both.

For tables that do not fit into memory, `new CsvFile("large.csv").ToSamples(["size", "age"], "price")` reads rows only when they are used. `TextFile` does the same for lines of text.

## Forecasts

`Forecaster` continues a series of numbers at equal distances in time, such as sales per day:

```csharp
Tensor sales = CsvTable.Load("sales.csv").ToTensor("sold");                                       // one row per day, oldest first
ForecastOptions options = new() { Steps = 14, Season = 7 };                                       // two weeks ahead, with a weekly pattern
Console.WriteLine(Forecaster.Backtest(sales, options));

Forecast next = Forecaster.Fit(sales, options).Predict(sales);                                    // next.Middle, next.Low and next.High
```

- **Always look at the backtest first.** It trains on the start of the series only, predicts what follows, and repeats this later in time. It also shows the error of simply repeating the last season. If the model is not clearly better, use that instead.
- 80 % of the real values should lie between `Low` and `High`. The backtest shows how many really do.
- Several columns are predicted together. Holidays, prices and other things that are known in advance cannot be given. Fill gaps before.
- In the sample `forecast`, with made-up sales, the mean error is 6.3 instead of 7.3 for repeating the last week, and 75 % of the values lie in the range.

## Unusual rows and groups

These models need no labels:

```csharp
Tensor scores = IsolationForest.Fit(table, new Random(1)).Score(table);                           // above 0.6 is unusual
Tensor density = GaussianMixture.Fit(table, groups: 2, new Random(1)).LogDensity(table);          // the lowest values are the most unusual
Tensor groups = Dbscan.Fit(table, radius: 0.5f);                                                  // -1 for rows that belong to no group
```

- `IsolationForest` is a good first try for many columns. `GaussianMixture` also notices values that are fine alone but do not fit together. `Dbscan` finds groups of any shape. `KMeans` needs the number of groups.
- Bring the columns to the same scale first, for example with `ColumnScaler.Standard(table).Apply(table)`.
- In the sample `unusual`, with 40 broken machines among 2040 made-up ones, the forest finds 25 of them and the mixture all 40.
