using Grove.Diagnostics;
using Grove.Reports;

namespace Grove.Examples.Tests;

#region Callback
// Stops as soon as the validation accuracy is good enough.
sealed class StopWhenGood(double wanted) : Callback {
    public override void OnEpochEnd(Trainer trainer, EpochResult result) {
        if (result.Metrics["accuracy"] >= wanted) {
            trainer.StopRequested = true;
        }
    }
}
#endregion

#region IEnvironment
// Walk along five fields. The goal is the last one.
sealed class Corridor : IEnvironment {
    private int place, steps;

    public int StateSize => 5;
    public int ActionCount => 2;  // 0 is left, 1 is right

    public float[] Reset(Random random) {
        (place, steps) = (0, 0);
        return State();
    }

    public StepResult Step(int action) {
        place = Math.Clamp(place + (action is 1 ? 1 : -1), 0, 4);
        steps++;
        bool arrived = place is 4;
        return new StepResult(State(), arrived ? 1 : -0.1f, IsOver: arrived, IsCut: !arrived && steps is 20);
    }

    private float[] State() => [.. Enumerable.Range(0, 5).Select(i => i == place ? 1f : 0f)];
}
#endregion

#region IContinuousEnvironment
// Heat a room to 20 degrees. The action is how much to heat: -1 is off, and 1 is full power.
sealed class Room : IContinuousEnvironment {
    private float warmth;
    private int steps;

    public int StateSize => 1;
    public int ActionSize => 1;

    public float[] Reset(Random random) {
        (warmth, steps) = (10 + 15 * random.NextSingle(), 0);
        return State();
    }

    public StepResult Step(float[] action) {
        float power = (action[0] + 1) / 2;
        warmth += 4 * power - 0.1f * warmth;  // the heater, and what is lost through the walls
        steps++;
        return new StepResult(State(), -Math.Abs(warmth - 20) / 10, IsOver: false, IsCut: steps is 20);
    }

    private float[] State() => [(warmth - 20) / 10];  // numbers around 0 are easier to learn from
}
#endregion

public class TrainingExamples : Example {
    private readonly TensorDataset points = SyntheticData.Blobs(new Random(1), pointsPerClass: 60, classes: 3);

    private DataLoader Training => new(points, 30, shuffle: true);

    private DataLoader Validation => new(points, 90);

    [Fact]
    public void Full() {
        #region Trainer
        TensorDataset data = SyntheticData.Spirals(new Random(1));  // points of 3 classes
        Subset<Sample>[] parts = DatasetSplit.Random(data, new Random(1), 0.8, 0.2);
        DataLoader training = new(parts[0], 32, shuffle: true), validation = new(parts[1], 64);

        Module model = Networks.Mlp([64, 64], 3);
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.01f), new TrainingOptions {
            Epochs = 20,
            ClipNorm = 1,
            Metrics = [new Accuracy()],
            Callbacks = [new ProgressBar()]
        });
        List<EpochResult> epochs = trainer.Fit(training, validation);

        Console.WriteLine(epochs[^1].Metrics["accuracy"]);  // close to 1
        Tensor classes = trainer.Predict(Tensor.Randn(5, 2)).Argmax(1);
        #endregion
        Assert.True(epochs[^1].Metrics["accuracy"] > 0.9);
        Assert.Equal([5], classes.Shape);
    }

    [Fact]
    public void Options() {
        Module model = Networks.Mlp([16], 3);
        DataLoader training = Training, validation = Validation;
        #region TrainingOptions
        TrainingOptions options = new() {
            Epochs = 5,
            ClipNorm = 1,  // no step gets too large
            Schedule = Schedulers.WarmupCosine(0.01, warmupSteps: 10),  // the rate rises first, then falls to 0
            CheckpointPath = "run.safetensors", Resume = true,  // started again, it continues where it stopped
            Metrics = [new Accuracy()]
        };
        new Trainer(model, new CrossEntropyLoss(), new AdamW(), options).Fit(training, validation);
        #endregion
        Assert.True(File.Exists("run.safetensors"));
    }

    [Fact]
    public void Quick() {
        #region QuickTraining
        TensorDataset data = SyntheticData.Blobs(new Random(1));
        Module model = Networks.Mlp([32], 3);

        model.Fit(data.Inputs, data.Targets, new CrossEntropyLoss(), epochs: 10, validationShare: 0.2, metrics: [new Accuracy()]);
        TestResult result = model.Evaluate(data, new CrossEntropyLoss(), new Accuracy());
        Tensor scores = model.Predict(Tensor.Randn(4, 2));  // [4, 3]
        #endregion
        Assert.True(result.Metrics["accuracy"] > 0.8);
        Assert.Equal([4, 3], scores.Shape);
    }

    [Fact]
    public void OwnCallback() {
        List<EpochResult> epochs = new Trainer(Networks.Mlp([32], 3), new CrossEntropyLoss(), new AdamW(0.03f),
            new TrainingOptions { Epochs = 50, Metrics = [new Accuracy()], Callbacks = [new StopWhenGood(0.8)] }).Fit(Training, Validation);
        Assert.True(epochs.Count < 50);
    }

    [Fact]
    public void Stopping() {
        Module model = Networks.Mlp([32], 3);
        DataLoader training = Training, validation = Validation;
        #region EarlyStopping
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.05f), new TrainingOptions {
            Epochs = 200,  // more than needed
            Callbacks = [new EarlyStopping(patience: 5, restoreBest: true)]
        });
        List<EpochResult> epochs = trainer.Fit(training, validation);  // ends after 5 epochs without a better validation loss
        #endregion
        Assert.True(epochs.Count <= 200);
    }

    [Fact]
    public void Best() {
        DataLoader training = Training, validation = Validation;
        #region SaveBest
        Module model = Networks.Mlp([32], 3);
        new Trainer(model, new CrossEntropyLoss(), new AdamW(0.01f), new TrainingOptions {
            Epochs = 5,
            Metrics = [new Accuracy()],
            Callbacks = [new SaveBest("best.safetensors", "accuracy", higherIsBetter: true), new CsvLog("history.csv")]
        }).Fit(training, validation);

        // Later: make the same network, build its layers, and load the weights.
        Module loaded = Networks.Mlp([32], 3);
        loaded.Build(Tensor.Zeros(1, 2));
        Checkpoint.Load("best.safetensors", loaded);
        #endregion
        Assert.Equal(6, File.ReadAllLines("history.csv").Length);
        Assert.Equal([4, 3], loaded.Predict(Tensor.Randn(4, 2)).Shape);
    }

    [Fact]
    public void Rate() {
        DataLoader training = new(points, 30, shuffle: true);
        #region LearningRateFinder
        Module model = Networks.Mlp([32], 3);
        RateTrial trial = LearningRateFinder.Run(model, new CrossEntropyLoss(), () => new AdamW(), training);

        AdamW optimizer = new((float) (trial.Suggestion ?? 0.001));    // null if no rate clearly made the model better
        trial.ToRunsChart().Save("rates.svg");  // one line for each rate that was tried
        #endregion
        Assert.InRange(optimizer.LearningRate, 1e-6f, 1);
        #region RateTrialOptions
        const int Epochs = 20;
        RateTrialOptions share = RateTrialOptions.ShareOf(training.BatchCount * Epochs, 0.05);      // 5 percent of the training
        RateTrialOptions own = new() { SweepSteps = 100, Rates = 5, FirstSteps = 30, Kept = 2, SecondSteps = 60 };
        RateTrialOptions range = new() { LowestRate = 1e-4, HighestRate = 0.1 };                    // these ends instead of a sweep
        RateTrial other = LearningRateFinder.Run(model, new CrossEntropyLoss(), () => new AdamW(), training, options: own);
        #endregion
        Assert.Equal((340, 480), (share.Updates, range.Updates));
        Assert.Equal([5, 3], [other.Runs.Count, other.Runs.Count(run => run.WasDropped)]);
        Assert.True(File.Exists("rates.svg"));
    }

    [Fact]
    public void Search() {
        DataLoader training = Training, validation = Validation;
        #region SettingsSearch
        SearchSpace space = new SearchSpace().Range("rate", 1e-3, 0.1, logarithmic: true).Choice("size", 8, 32);

        SearchResult result = SettingsSearch.Run(space.Random(4, new Random(1)), settings => {
            Module model = Networks.Mlp([settings.Get<int>("size")], 3);
            Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(settings.Get<float>("rate")), new TrainingOptions { Epochs = 3, Metrics = [new Accuracy()] });
            return new SearchRun(trainer, training, validation);
        }, "accuracy", higherIsBetter: true);

        Console.WriteLine(result.Best.Settings);  // train once more with these, and measure on test data
        SearchReport.Write("search.html", result);
        #endregion
        Assert.True(result.Best.Settings.Get<float>("rate") > 0);
        Assert.True(File.Exists("search.html"));
    }

    [Fact]
    public void Lora() {
        Tensor inputs = points.Inputs;
        #region Adapters
        Module model = Networks.Mlp([64, 64], 3);  // imagine a large, finished model
        model.Build(inputs);

        IReadOnlyList<string> names = Adapters.Add(model, name => name.EndsWith("weights"), rank: 4);  // everything else is frozen
        // Train as usual, then keep only the small additions.
        Adapters.Save("task.safetensors", model);
        Adapters.Merge(model);  // or make them part of the weights
        #endregion
        Assert.NotEmpty(names);
        Assert.True(File.Exists("task.safetensors"));
    }

    [Fact]
    public void Thaw() {
        DataLoader training = Training;
        #region UnfreezeLater
        Sequential backbone = new(new Dense(32), new Relu(), new Dense(32), new Relu());  // imagine a pretrained network
        backbone.Build(Tensor.Zeros(1, 2));
        backbone.Freeze();
        Module model = new Sequential(backbone, new Dense(3));

        // For 2 epochs only the new layer learns, then the backbone too, at a tenth of the rate.
        new Trainer(model, new CrossEntropyLoss(), new AdamW(), new TrainingOptions {
            Epochs = 4, Callbacks = [new UnfreezeLater(2, rateScale: 0.1f, backbone)]
        }).Fit(training);
        #endregion
        Assert.False(backbone.IsFrozen);
    }

    [Fact]
    public void Prune() {
        DataLoader training = Training;
        #region PruneGradually
        Module model = Networks.Mlp([64], 3);
        new Trainer(model, new CrossEntropyLoss(), new AdamW(0.01f), new TrainingOptions {
            Epochs = 10, Callbacks = [new PruneGradually(sparsity: 0.8f)]  // in the end, 80 % of the weights are 0
        }).Fit(training);
        #endregion
        Tensor[] weights = [.. model.NamedParameters().Where(weight => weight.Value.Shape.Length > 1).Select(weight => weight.Value.Value)];
        Assert.InRange(weights.Sum(weight => weight.Eq(0).Sum().Item()) / weights.Sum(weight => weight.ToArray().Length), 0.75, 0.85);
    }

    [Fact]
    public void FewBits() {
        DataLoader training = Training;
        #region QuantizationAware
        // The layers learn to live with weights of -1, 0 and 1 (times a scale).
        Module model = new Sequential(
            new QuantizationAware(new Dense(64), NumberType.Ternary), new Relu(),
            new Dense(3));
        model.Fit(training, new CrossEntropyLoss(), epochs: 5);
        #endregion
        Assert.Equal([1, 3], model.Predict(Tensor.Zeros(1, 2)).Shape);
    }

    [Fact]
    public void Distill() {
        #region Distillation
        Module teacher = Networks.Mlp([256, 256], 3), student = Networks.Mlp([16], 3);  // the teacher is already trained
        Tensor inputs = Tensor.Randn(32, 2), labels = Tensor.Zeros(32);

        // The student learns from the labels and from how sure the teacher is about each class.
        Tensor loss = Distillation.Loss(student.Forward(inputs), teacher.Predict(inputs), labels);
        loss.Backward();
        #endregion
        Assert.True(loss.Item() > 0);
    }

    [Fact]
    public void OwnLoop() {
        #region Optimizer
        // y = 3x + 2, found from examples. Trainer does this for you; write it yourself when you need something unusual.
        Tensor x = Tensor.Randn(200, 1), y = x * 3 + 2;
        Dense model = new(1);
        model.Build(x);
        Parameter[] weights = [.. model.NamedParameters().Select(weight => weight.Value)];
        Optimizer optimizer = new AdamW(0.1f, weightDecay: 0);

        for (int step = 0; step < 300; step++) {
            model.ZeroGrad();
            Tensor loss = new MseLoss().Compute(model.Forward(x), y);
            loss.Backward();
            optimizer.Step(weights);
        }
        // The weight is now about 3 and the bias about 2.
        #endregion
        Assert.Equal(2, weights.Length);
        Check.Close([3, 2], [.. weights.Select(weight => weight.Value.Item()).OrderDescending()], 0.05);
    }

    [Fact]
    public void Groups() {
        #region Optimizer.SetGroup
        Sequential model = Sequential.Named(("backbone", new Dense(32)), ("head", new Dense(3)));
        model.Build(Tensor.Zeros(1, 2));  // the weights must exist first

        AdamW optimizer = new(0.001f);
        optimizer.SetGroup(model["backbone"].NamedParameters().Select(weight => weight.Value), rateScale: 0.1f);  // learns 10 times slower
        #endregion
        Assert.Equal(0.001f, optimizer.LearningRate);
    }

    [Fact]
    public void Clipping() {
        #region Gradients
        Module model = Networks.Mlp([16], 3);
        new CrossEntropyLoss().Compute(model.Forward(Tensor.Randn(8, 2) * 100), Tensor.Zeros(8)).Backward();

        Parameter[] weights = [.. model.NamedParameters().Select(weight => weight.Value)];
        float before = Gradients.ClipGradNorm(weights, maxNorm: 1);  // returns the size before it was cut
        #endregion
        double after = Math.Sqrt(weights.Sum(weight => (double) weight.Grad.Square().Sum().Item()));
        Assert.True(before > 0 && after <= 1.001);
    }

    [Fact]
    public void Rates() {
        #region Schedulers
        LearningRateSchedule schedule = Schedulers.WarmupCosine(maxRate: 0.01, warmupSteps: 100);
        double early = schedule(50, 1000);  // about 0.005: still rising
        double top = schedule(100, 1000);  // 0.01
        double late = schedule(990, 1000);  // almost 0

        LearningRateSchedule own = (step, total) => step < total / 2 ? 0.01 : 0.001;
        #endregion
        Check.Close(0.005, early, 2e-4);
        Check.Close(0.01, top, 1e-4);
        Assert.True(late < 1e-4);
        Check.Close(0.001, own(600, 1000));
    }

    [Fact]
    public void Series() {
        #region Forecaster
        // 200 days with a weekly pattern
        Tensor sales = Tensor.FromArray([.. Enumerable.Range(0, 200).Select(day => 100 + (day % 7 >= 5 ? 40f : 0) + day * 0.1f)], 200, 1);
        ForecastOptions options = new() { Steps = 7, Season = 7, Epochs = 20 };

        BacktestResult test = Forecaster.Backtest(sales, options, rounds: 2);
        Console.WriteLine($"{test.Error} against {test.SeasonalError} for repeating last week");

        Forecast next = Forecaster.Fit(sales, options).Predict(sales);  // Middle, Low and High for the next 7 days

        // Things known in advance, here holidays: one row per day, also for the 7 days to predict
        Tensor holidays = Tensor.FromArray([.. Enumerable.Range(0, 207).Select(day => day % 31 == 17 ? 1f : 0)], 207, 1);
        Forecast better = Forecaster.Fit(sales, options, holidays).Predict(sales, holidays);
        #endregion
        Assert.Equal([7, 1], next.Middle.Shape);
        Assert.Equal([7, 1], better.Middle.Shape);
    }

    [Fact]
    public void Rows() {
        #region TableModel
        // Made-up houses. With your own file: CsvTable.Load("houses.csv")
        Random random = new(1);
        CsvTable houses = CsvTable.FromRows(["size", "town", "price"], [.. Enumerable.Range(0, 300).Select(_ => {
            (int size, bool isBern) = (random.Next(40, 200), random.Next(2) is 0);
            return new[] { $"{size}", isBern ? "Bern" : "Basel", $"{size * 10 + (isBern ? 300 : 0)}" };
        })]);
        CsvTable[] parts = houses.Split(random, 0.8, 0.2);

        TablePreparation preparation = TablePreparation.Fit(parts[0], target: "price");
        TableModel model = new(Networks.Mlp([32], preparation.OutputCount), preparation);
        model.Fit(parts[0], epochs: 40, validation: parts[1]);

        Console.WriteLine($"{model.ScoreName} {model.Score(parts[1])}");  // close to 1
        string[] prices = model.Predict(CsvTable.FromRows(["size", "town"], [["100", "Bern"]]));  // about 1300
        #endregion
        Assert.True(model.Score(parts[1]) > 0.9);
        Assert.Single(prices);
        Assert.InRange(model.PredictNumbers(CsvTable.FromRows(["size", "town"], [["100", "Bern"]]))[0], 1150, 1450);
    }

    [Fact]
    public void Trying() {
        #region Agent
        // Corridor is a task of our own. Its code is the example of IEnvironment.
        Agent agent = Agent.TrainPpo(() => new Corridor(), outputs => new Sequential(new Dense(16, Activations.Tanh), new Dense(outputs)),
            new PpoOptions { Steps = 8000 });

        double reward = agent.Evaluate(new Corridor(), episodes: 20, new Random(1));  // 0.7: always straight to the goal
        int action = agent.Act([1, 0, 0, 0, 0]);  // 1, to the right
        #endregion
        Check.Close(0.7, reward, 0.01);
        Assert.Equal(1, action);
    }

    [Fact]
    public void AgentsWithAmounts() {
        Tensor.Seed(1);
        #region ContinuousAgent
        // Room is a task of our own. Its code is the example of IContinuousEnvironment.
        ContinuousAgent agent = ContinuousAgent.TrainSac(new Room(), outputs => new Sequential(new Dense(32, Activations.Relu), new Dense(outputs)),
            new SacOptions { Steps = 3000, WarmupSteps = 300 });

        double reward = agent.Evaluate(new Room(), episodes: 20, new Random(1));  // about -0.5: a few steps until the room is warm, then it stays so
        float[] action = agent.Act([0]);  // close to 0: half the power keeps 20 degrees
        #endregion
        Assert.InRange(reward, -1.5, 0);
        Assert.InRange(action[0], -0.15, 0.15);
    }

    [Fact]
    public void Summaries() {
        #region ModelSummary
        Module model = Networks.LeNet(10);
        ModelSummary summary = model.Summary(Tensor.Zeros(1, 1, 28, 28));  // needs using Grove.Diagnostics;

        Console.WriteLine(summary);  // a table: every layer with its shape, weights and time
        Console.WriteLine(summary.ParameterCount);  // 61706
        #endregion
        Assert.Equal(61706, summary.ParameterCount);
    }

    [Fact]
    public void GradientSizes() {
        #region GradientReport
        Module model = Networks.Mlp([16, 16], 3);
        new CrossEntropyLoss().Compute(model.Forward(Tensor.Randn(8, 2)), Tensor.Zeros(8)).Backward();

        foreach (GradientRow row in GradientReport.Create(model)) {
            Console.WriteLine(row);  // almost 0 everywhere: nothing is learned. Huge: lower the rate
        }
        #endregion
        Assert.NotEmpty(GradientReport.Create(model));
    }

    [Fact]
    public void Landscape() {
        Module model = Networks.Mlp([16], 3);
        model.Build(Tensor.Zeros(1, 2));
        #region LossLandscape
        // After training: a wide valley is a good sign, a narrow one often means that new data gives worse results.
        LossLandscape landscape = LossLandscape.Compute(model, new CrossEntropyLoss(), Tensor.Randn(32, 2), Tensor.Zeros(32), new Random(1), points: 9);
        landscape.ToSurface().Save("landscape.svg");
        #endregion
        Assert.Equal(81, landscape.Losses.Length);
    }

    [Fact]
    public void Charts() {
        #region Chart
        double[] epochs = [1, 2, 3, 4], training = [0.9, 0.5, 0.3, 0.2], validation = [0.95, 0.6, 0.5, 0.55];

        Chart.Lines("Loss", "epoch", [new Series("training", epochs, training), new Series("validation", epochs, validation)]).Save("loss.svg");
        Chart.Bars("Photos per class", ["cats", "dogs"], [120, 95]).Save("classes.svg");
        #endregion
        Assert.StartsWith("<svg", File.ReadAllText("loss.svg"));
        Assert.True(File.Exists("classes.svg"));
    }

    [Fact]
    public void Report() {
        DataLoader training = Training, validation = Validation;
        #region HtmlReport
        Module model = Networks.Mlp([32], 3);
        HtmlReport report = new("runs/first.html", "First try") { Classes = ["red", "green", "blue"] };

        new Trainer(model, new CrossEntropyLoss(), new AdamW(0.01f), new TrainingOptions {
            Epochs = 3,
            Metrics = [new Accuracy(), ConfusionMetric.MacroF1(3)],  // the second one also gives a confusion matrix
            Callbacks = [report]
        }).Fit(training, validation);

        RunOverview.Write("runs", "accuracy", higherIsBetter: true);  // compares all reports in the folder
        #endregion
        Assert.True(File.Exists("runs/first.html"));
        Assert.True(File.Exists("runs/overview.html"));
    }
}
