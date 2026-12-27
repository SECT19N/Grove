using System.Globalization;
using Grove.Core;
using Grove.IO;
using Grove.Nn;
using Grove.Optim;
using Buffer = Grove.Core.Buffer;

namespace Grove.Train;

/// <summary>Does something at fixed points of the training. Override only what you need.</summary>
/// <remarks>Use it for anything that should happen during training, such as writing to your own log. See <see cref="EarlyStopping"/>, <see cref="SaveBest"/> and <see cref="ProgressBar"/> for ready ones. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Callback" /></example>
public abstract class Callback {
    /// <summary>Called once before training.</summary>
    /// <param name="trainer">The running trainer.</param>
    /// <param name="finishedEpochs">Above 0 when an earlier run continues.</param>
    public virtual void OnStart(Trainer trainer, int finishedEpochs) { }

    /// <summary>Called after each update of the weights.</summary>
    /// <param name="trainer">The running trainer.</param>
    public virtual void OnStep(Trainer trainer) { }

    /// <summary>Called after each batch, also while the validation data is checked.</summary>
    /// <param name="progress">Where the epoch stands.</param>
    public virtual void OnBatch(BatchProgress progress) { }

    /// <summary>Called once when training ends, also after an error or a cancellation.</summary>
    /// <param name="trainer">The running trainer.</param>
    public virtual void OnEnd(Trainer trainer) { }

    /// <summary>Called after each epoch. If weights are averaged, the model holds the average now.</summary>
    /// <param name="trainer">The running trainer.</param>
    /// <param name="result">What happened in the epoch.</param>
    public virtual void OnEpochEnd(Trainer trainer, EpochResult result) { }

    /// <summary>What has to survive a restart.</summary>
    /// <returns>Any text, or null.</returns>
    public virtual string? SaveState() => null;

    /// <summary>Restores what <see cref="SaveState"/> returned.</summary>
    /// <param name="state">The saved text.</param>
    public virtual void LoadState(string state) { }
}

/// <summary>Follows the best value of a metric.</summary>
public abstract class BestValueCallback : Callback {
    private readonly string? metric;
    private readonly bool higherIsBetter;
    private readonly double smallestChange;
    private int badEpochs;

    /// <summary>Chooses what to follow.</summary>
    /// <param name="metric">Name of a metric, or null for the validation loss, or the training loss without validation data.</param>
    /// <param name="higherIsBetter">True for scores such as accuracy.</param>
    /// <param name="smallestChange">Smaller changes do not count as better.</param>
    private protected BestValueCallback(string? metric, bool higherIsBetter, double smallestChange = 0) {
        this.metric = metric;
        this.higherIsBetter = higherIsBetter;
        this.smallestChange = smallestChange;
    }

    /// <summary>Best value so far, or null before the first epoch.</summary>
    public double? Best { get; private set; }

    /// <inheritdoc/>
    public sealed override void OnEpochEnd(Trainer trainer, EpochResult result) {
        double value = result.Value(metric);
        bool isBetter = Best is null || (higherIsBetter ? value > Best + smallestChange : value < Best - smallestChange);
        if (isBetter) {
            Best = value;
            badEpochs = 0;
        } else {
            badEpochs++;
        }
        OnValue(trainer, isBetter, ref badEpochs);
    }

    /// <summary>Reacts to an epoch.</summary>
    /// <param name="trainer">The running trainer.</param>
    /// <param name="isBetter">This epoch was the best so far.</param>
    /// <param name="badEpochs">Epochs since the best one. Set it to 0 to start counting again.</param>
    private protected abstract void OnValue(Trainer trainer, bool isBetter, ref int badEpochs);

    /// <inheritdoc/>
    public sealed override string SaveState() => string.Create(CultureInfo.InvariantCulture, $"{Best:R};{badEpochs}");

    /// <inheritdoc/>
    public sealed override void LoadState(string state) {
        string[] parts = state.Split(';');
        Best = parts[0].Length is 0 ? null : double.Parse(parts[0], CultureInfo.InvariantCulture);
        badEpochs = int.Parse(parts[1], CultureInfo.InvariantCulture);
    }
}

/// <summary>Ends training when a value stops getting better.</summary>
/// <remarks>Use it if you do not know how many epochs are needed. It needs validation data. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="EarlyStopping" /></example>
public sealed class EarlyStopping : BestValueCallback {
    private readonly int patience;
    private readonly bool restoreBest;
    private (Parameter Weight, Tensor Value)[] bestWeights = [];
    private (Buffer Buffer, Tensor Value)[] bestBuffers = [];

    /// <summary>Creates the callback.</summary>
    /// <param name="patience">Epochs in a row without a better value that are tolerated.</param>
    /// <param name="metric">Name of a metric, or null for the loss.</param>
    /// <param name="higherIsBetter">True for scores such as accuracy.</param>
    /// <param name="smallestChange">Smaller changes do not count as better.</param>
    /// <param name="restoreBest">Give the model the weights of its best epoch when training ends. They are kept in memory, so after resuming only later epochs count.</param>
    public EarlyStopping(int patience = 5, string? metric = null, bool higherIsBetter = false, double smallestChange = 0, bool restoreBest = false)
        : base(metric, higherIsBetter, smallestChange) {
        this.patience = patience;
        this.restoreBest = restoreBest;
    }

    /// <inheritdoc/>
    private protected override void OnValue(Trainer trainer, bool isBetter, ref int badEpochs) {
        trainer.StopRequested |= badEpochs > patience;
        if (isBetter && restoreBest) {
            bestWeights = [.. trainer.Model.Parameters().Select(weight => (weight, weight.Value))];
            bestBuffers = [.. trainer.Model.NamedBuffers().Select(entry => (entry.Value, entry.Value.Value))];
        }
    }

    /// <inheritdoc/>
    public override void OnEnd(Trainer trainer) {
        foreach ((Parameter weight, Tensor value) in bestWeights) {
            weight.Value = value;
        }
        foreach ((Buffer buffer, Tensor value) in bestBuffers) {
            buffer.Value = value;
        }
    }
}

/// <summary>Saves the model whenever a value gets better.</summary>
/// <remarks>Use it for long runs, because the last epoch is often not the best one. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="SaveBest" /></example>
public sealed class SaveBest : BestValueCallback {
    private readonly string path;

    /// <summary>Creates the callback.</summary>
    /// <param name="path">File to create or replace. Load it with <see cref="Checkpoint.Load"/>.</param>
    /// <param name="metric">Name of a metric, or null for the loss.</param>
    /// <param name="higherIsBetter">True for scores such as accuracy.</param>
    public SaveBest(string path, string? metric = null, bool higherIsBetter = false) : base(metric, higherIsBetter) => this.path = path;

    /// <inheritdoc/>
    private protected override void OnValue(Trainer trainer, bool isBetter, ref int badEpochs) {
        if (isBetter) {
            Checkpoint.Save(path, trainer.Model);
        }
    }
}

/// <summary>Lowers the learning rate when a value stops getting better. It also works on top of a schedule, for example after a warm-up.</summary>
/// <remarks>Use it if you do not want to plan a schedule: the rate falls when learning stops. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
public sealed class LowerRateOnPlateau : BestValueCallback {
    private readonly float factor;
    private readonly int patience;
    private readonly float lowestRate;

    /// <summary>Creates the callback.</summary>
    /// <param name="factor">Multiplier for each cut.</param>
    /// <param name="patience">Epochs in a row without a better value that are tolerated.</param>
    /// <param name="lowestRate">The rate never goes below this.</param>
    /// <param name="metric">Name of a metric, or null for the loss.</param>
    /// <param name="higherIsBetter">True for scores such as accuracy.</param>
    public LowerRateOnPlateau(float factor = 0.1f, int patience = 3, float lowestRate = 0, string? metric = null, bool higherIsBetter = false)
        : base(metric, higherIsBetter, smallestChange: 1e-4) {
        this.factor = factor;
        this.patience = patience;
        this.lowestRate = lowestRate;
    }

    /// <inheritdoc/>
    private protected override void OnValue(Trainer trainer, bool isBetter, ref int badEpochs) {
        if (badEpochs > patience) {
            float rate = trainer.Optimizer.LearningRate, lower = MathF.Max(MathF.Min(rate, lowestRate), rate * factor);
            if (trainer.HasSchedule && rate > 0) {
                trainer.RateFactor *= lower / rate;
            }
            trainer.Optimizer.LearningRate = lower;
            badEpochs = 0;
        }
    }
}

/// <summary>Fine-tuning in two steps: first only the new layers learn, then the pretrained ones join with a smaller learning rate.</summary>
/// <remarks>Use it with pretrained networks. The new layer first makes wild steps, which would damage what the network already knows. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="UnfreezeLater" /></example>
public sealed class UnfreezeLater : Callback {
    private readonly int epochs;
    private readonly float rateScale;
    private readonly Module[] parts;

    /// <summary>Creates the callback.</summary>
    /// <param name="epochs">Epochs during which the parts stay fixed.</param>
    /// <param name="rateScale">Learning rate of the parts afterwards, compared to that of the new layers.</param>
    /// <param name="parts">Pretrained parts. Leave out what should stay fixed until the end.</param>
    public UnfreezeLater(int epochs, float rateScale, params Module[] parts) {
        this.epochs = epochs;
        this.rateScale = rateScale;
        this.parts = parts;
    }

    /// <inheritdoc/>
    public override void OnStart(Trainer trainer, int finishedEpochs) {
        trainer.Optimizer.SetGroup(parts.SelectMany(part => part.Parameters()), rateScale);
        Freeze(finishedEpochs);
    }

    /// <inheritdoc/>
    public override void OnEpochEnd(Trainer trainer, EpochResult result) => Freeze(result.Epoch);

    private void Freeze(int finishedEpochs) {
        foreach (Module part in parts) {
            part.Freeze(finishedEpochs < epochs);
        }
    }
}

/// <summary>Prints one line per epoch. <see cref="ProgressBar"/> also shows what happens in between.</summary>
public sealed class PrintProgress : Callback {
    private readonly TextWriter output;
    private readonly Func<EpochResult, string> line;

    /// <summary>Creates the callback.</summary>
    /// <param name="output">Where to print, or null for the console.</param>
    /// <param name="line">Turns a result into text, or null for <see cref="Show.Epoch"/>.</param>
    public PrintProgress(TextWriter? output = null, Func<EpochResult, string>? line = null) {
        this.output = output ?? Console.Out;
        this.line = line ?? Show.Epoch;
    }

    /// <summary>Print only every so many epochs, for long runs. The first and the last one are always printed.</summary>
    public int Every { get; init; } = 1;

    /// <inheritdoc/>
    public override void OnEpochEnd(Trainer trainer, EpochResult result) {
        if (result.Epoch % Every is 0 || result.Epoch is 1 || result.Epoch == trainer.Options.Epochs || trainer.StopRequested) {
            output.WriteLine(line(result));
        }
    }
}

/// <summary>Writes one row per epoch to a CSV file.</summary>
/// <remarks>Use it to look at runs in a spreadsheet. For charts, use <c>HtmlReport</c>. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="SaveBest" /></example>
public sealed class CsvLog : Callback {
    private readonly string path;

    /// <summary>Creates the callback.</summary>
    /// <param name="path">File to write. A new run replaces it, and a resumed run adds to it.</param>
    public CsvLog(string path) => this.path = path;

    /// <inheritdoc/>
    public override void OnStart(Trainer trainer, int finishedEpochs) {
        if (finishedEpochs is 0) {
            File.Delete(path);
        }
    }

    /// <inheritdoc/>
    public override void OnEpochEnd(Trainer trainer, EpochResult result) {
        if (!File.Exists(path)) {
            File.WriteAllText(path, string.Join(',', (string[]) ["epoch", "loss", "validation", "rate", "seconds", .. result.Metrics.Keys, .. result.TrainingMetrics.Keys.Select(name => "training " + name)]) + "\n");
        }
        double[] values = [result.Epoch, result.TrainingLoss, result.ValidationLoss ?? double.NaN, result.LearningRate, result.Duration.TotalSeconds, .. result.Metrics.Values, .. result.TrainingMetrics.Values];
        File.AppendAllText(path, string.Join(',', values.Select(value => double.IsNaN(value) ? "" : value.ToString(CultureInfo.InvariantCulture))) + "\n");
    }
}

/// <summary>Removes more and more small weights during training, until the wanted share is gone.</summary>
/// <remarks>Use it to find out how many weights a model really needs. The file only becomes smaller after compressing it. To save memory and time, use <c>Quantize</c>. More in the <see href="https://sect19n.github.io/Grove/guides/smaller-models.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="PruneGradually" /></example>
public sealed class PruneGradually : Callback {
    private readonly float sparsity;
    private readonly int interval;
    private readonly float end;
    private readonly Dictionary<Parameter, Tensor> masks = [];

    /// <summary>Creates the callback.</summary>
    /// <param name="sparsity">Share of the weights to remove by the end. Biases and norms are kept.</param>
    /// <param name="interval">Updates between two choices of the weights to remove.</param>
    /// <param name="end">Part of the training after which the wanted share is reached.</param>
    public PruneGradually(float sparsity, int interval = 10, float end = 0.75f) {
        this.sparsity = sparsity;
        this.interval = interval;
        this.end = end;
    }

    /// <summary>Share of removed weights at some point. It rises fast at first and then levels off.</summary>
    /// <param name="progress">How far along the training is, from 0 to 1.</param>
    /// <returns>The share.</returns>
    public float SparsityAt(float progress) => sparsity * (1 - MathF.Pow(1 - Math.Clamp(progress / end, 0, 1), 3));

    /// <inheritdoc/>
    public override void OnStep(Trainer trainer) {
        using IDisposable pause = Autograd.NoGrad();
        bool choose = trainer.Step % interval is 0 || trainer.Step == trainer.TotalSteps || masks.Count is 0;
        foreach (Parameter parameter in trainer.Model.Parameters().Where(parameter => parameter.IsTrainable && parameter.Value.Shape.Count(size => size > 1) >= 2)) {
            if (choose) {
                masks[parameter] = Pruning.Mask(parameter.Value, SparsityAt((float) trainer.Step / trainer.TotalSteps));
            }
            parameter.Value = parameter.Value * masks[parameter];
        }
    }
}
