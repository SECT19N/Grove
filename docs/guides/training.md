# Training and reports

## Watching the training

`ProgressBar` shows a moving bar and leaves one line per epoch. Both can be changed:

```csharp
new ProgressBar {
    Parts = [Show.Loss, Show.Score("accuracy"), Show.LearningRate, Show.TimeLeft, progress => $"step {progress.Trainer.Step}"],
    EpochLine = result => $"{result.Epoch}: {result.Metrics["accuracy"]:P1}"
}
```

Useful companions in `TrainingOptions`:

```csharp
ClipNorm = 1,
Schedule = Schedulers.WithWarmup(200, (step, total) => 0.001),                  // warm up, then stay
CheckpointPath = "run.safetensors", Resume = true,                               // continue after a stop
Metrics = [new Accuracy(), ConfusionMetric.MacroF1(classCount), new FunctionMetric("error", (prediction, target) => (prediction - target).Abs())],
Callbacks = [
    new ProgressBar(),
    new LowerRateOnPlateau(factor: 0.5f, patience: 3),
    new EarlyStopping(patience: 8, restoreBest: true),
    new CsvLog("history.csv")
]
```

`Console.WriteLine(model.Summary(sample))` prints a table of all layers with shapes, weights and times. It needs `using Grove.Diagnostics;`.

## Finding good settings

`SettingsSearch` trains with many settings and ends weak runs early. After the first few runs, a run stops once its best value is worse than that of half of the others at the same epoch:

```csharp
SearchSpace space = new SearchSpace().Range("rate", 1e-4, 0.1, logarithmic: true).Whole("size", 16, 256, logarithmic: true).Choice("batch", 32, 64);
SearchResult result = SettingsSearch.Run(space.Random(20, new Random(1)), settings => {
    Module model = Networks.Mlp([settings.Get<int>("size")], 3);
    Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(settings.Get<float>("rate")), new TrainingOptions { Epochs = 10, Metrics = [new Accuracy()] });
    return new SearchRun(trainer, new DataLoader(training, settings.Get<int>("batch"), shuffle: true), new DataLoader(validation, 256));
}, "accuracy", higherIsBetter: true, log: Console.Out);
SearchReport.Write("search.html", result);
```

`space.Grid()` tries every combination instead. The best value of a search is a little too good, because it was picked for being the best. Train once more with `result.Best.Settings` and measure that on test data. The sample `search` does this: 98.2 % in the search, 97.7 % on the test data.

## Long runs

```csharp
TrainingOptions options = new() { CheckpointPath = "run.safetensors", CheckpointEvery = 500, KeepCheckpoints = 3, Resume = true };
```

This saves after every epoch and also after every 500 updates, and keeps the last three files. If the program is stopped, start it again: it continues in the middle of the epoch, with the same result as without the pause.

## Finding out what takes the time

```csharp
Console.WriteLine(OperationReport.Of(() => trainer.Fit(training)));
```

This prints how often each kind of operation ran and how long it took, forwards and backwards. What is not an operation on tensors, such as reading files, is "everything else". "MB created" is the size of the new arrays. They are not in use at the same time, but the garbage collector must free them again, so an operation that creates many is worth a look. Without a graphics chip, the arrays of finished gradients are used again in the next step and do not count. It works with and without a [graphics chip](graphics-chip.md#what-ran-where). `ModelSummary` shows the time per layer instead.

## Reports and charts

See the [report of a real run](../example/mnist.html): LeNet on MNIST for five epochs, made with the sample `mnist`. Its example digits come from the MNIST database by Yann LeCun, Corinna Cortes and Christopher J.C. Burges.

`HtmlReport` writes one HTML file per run and keeps it up to date. Open it in a browser and watch the training: loss, scores, learning rate, gradient size per layer, confusion matrix, example answers, the most confident mistakes, all settings and all layers. It needs `using Grove.Reports;`.

```csharp
HtmlReport report = new("runs/first.html", "First try") { Classes = images.Classes, SampleInput = Tensor.Zeros(1, 3, 64, 64) };
Callbacks = [new ProgressBar(), report]

RunOverview.Write("runs", "accuracy", higherIsBetter: true);         // compares all reports in a folder: runs/overview.html
```

Before training, `LearningRateFinder` suggests a learning rate. After training, `LossLandscape` shows how the loss changes around the weights:

```csharp
RateTrial trial = LearningRateFinder.Run(model, new CrossEntropyLoss(), () => new AdamW(), training);
trial.ToRunsChart().Save("rates.svg");                               // trial.Suggestion is the rate to start with, or null

Sample batch = validation.First();
LossLandscape landscape = LossLandscape.Compute(model, new CrossEntropyLoss(), batch.Input, batch.Target, new Random(1));
report.Add(trainer, landscape.ToSurface());
```

The finder first lets the rate rise during one short training, to see which range matters. Then it trains with 6 rates from this range for a few steps each, always from the same weights and with the same batches. The best 3 train on, and the one with the lowest loss is suggested. The best rate of a short training is a good start, but not always the best one for a long training.

This takes 680 updates. You can also set a share of your training, every number, or the range of the rates. With both ends of the range, there is no first training, which saves 200 updates:

```csharp
RateTrialOptions share = RateTrialOptions.ShareOf(training.BatchCount * epochs, 0.05);     // 5 percent of the training, but at least 340 updates
RateTrialOptions own = new() { SweepSteps = 300, Rates = 8, FirstSteps = 60, Kept = 3, SecondSteps = 120 };
RateTrialOptions range = new() { LowestRate = 1e-4, HighestRate = 0.1 };                    // compares rates between these
LearningRateFinder.Run(model, new CrossEntropyLoss(), () => new AdamW(), training, options: share);
```

The suggestion is `null` if no rate made the model clearly better. Try a longer trial or larger batches, because the losses of small batches differ a lot. If that does not help, the model may be hard to train, for example because of many `Sigmoid` layers in a row. `Relu` or `Gelu` between the layers and normalization help then.

`Chart` draws lines, points, bars, histograms, heat maps and image grids from your own numbers. `chart.Save("name.svg")` writes a picture.
