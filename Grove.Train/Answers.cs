using Grove.Core;
using Grove.Data;
using Grove.Metrics;
using Grove.Nn;

namespace Grove.Train;

/// <summary>What a model said about a batch, with or without names. Keeps the training code the same for both kinds of models.</summary>
sealed class Answers {
    private readonly IReadOnlyDictionary<string, Tensor>? named;
    private readonly Tensor main;
    private readonly Sample batch;

    private Answers(Tensor main, IReadOnlyDictionary<string, Tensor>? named, Sample batch) {
        this.main = main;
        this.named = named;
        this.batch = batch;
    }

    /// <summary>Runs a model on a batch.</summary>
    public static Answers Of(Module model, Sample batch) {
        if (model is not MultiModule multi) {
            return batch is MultiSample { Inputs.Count: > 1 } several
                ? throw new ArgumentException($"The batch has the inputs {string.Join(", ", several.Inputs.Keys)}, but {model.GetType().Name} takes only one. Derive the model from MultiModule.")
                : new Answers(model.Forward(batch.Input), null, batch);
        }
        IReadOnlyDictionary<string, Tensor> outputs = multi.Forward(Named(batch).Inputs);
        return new Answers(outputs.Values.First(), outputs, batch);
    }

    /// <summary>Creates the weights of a model from the first batch, if it has none.</summary>
    public static void Build(Module model, DataLoader data) {
        if (model.Parameters().Any()) {
            return;
        }
        Sample batch = data.First();
        if (model is MultiModule multi) {
            multi.Build(Named(batch).Inputs);
        } else {
            model.Build(batch.Input);
        }
    }

    /// <summary>The loss of these answers.</summary>
    public Tensor Loss(Loss loss) {
        if (loss is MultiLoss several) {
            return several.Compute(named ?? throw new ArgumentException("MultiLoss needs a model with named outputs. Derive the model from MultiModule."), Named(batch).Targets);
        }
        return named is { Count: > 1 } ? throw new ArgumentException($"The model has the outputs {string.Join(", ", named.Keys)}. Use MultiLoss to say how much each one counts.")
            : loss.Compute(main, batch.Target);
    }

    /// <summary>Adds these answers to a metric.</summary>
    public void AddTo(Metric metric) {
        if (metric is OutputMetric { Output: string output }) {
            if (named is null || !named.TryGetValue(output, out Tensor? prediction) || !Named(batch).Targets.TryGetValue(output, out Tensor? target)) {
                throw new ArgumentException($"The metric '{metric.Name}' needs a model output and a target called '{output}'.");
            }
            metric.Update(prediction.Detach(), target);
        } else if (named is { Count: > 1 }) {
            throw new ArgumentException($"The model has the outputs {string.Join(", ", named.Keys)}. Wrap the metric '{metric.Name}' in an OutputMetric to choose one.");
        } else {
            metric.Update(main.Detach(), batch.Target);
        }
    }

    static MultiSample Named(Sample batch) => batch as MultiSample
        ?? throw new ArgumentException("A model with named inputs needs batches of MultiSample. MixUp, CutMix, MosaicMix and PackedDataset only handle samples without names.");
}
