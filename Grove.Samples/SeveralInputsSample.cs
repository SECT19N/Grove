using Grove.Core;
using Grove.Data;
using Grove.Diagnostics;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>A model that sees a photo and a table row, and gives two answers.</summary>
static class SeveralInputsSample {
    /// <summary>A made-up task: a handwritten digit is the price of one item, and the table row holds the number of items and a discount. The model says the digit and the total price.</summary>
    /// <param name="arguments">Data folder and number of epochs, both optional.</param>
    public static void Run(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0] : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Grove", "mnist");
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1]) : 5;
        string report = Path.Combine(folder, "order.html");
        // The digits come from one large file that is written once.
        using PackedDataset training = PackedDataset.Create(Path.Combine(folder, "orders.pack"), new Orders(BuiltInDatasets.Mnist(folder, training: true, download: true)), compact: true);
        IDataset<Sample> test = new Orders(BuiltInDatasets.Mnist(folder, training: false, download: true));

        foreach ((string? hidden, bool mix) in new (string?, bool)[] { (null, false), (null, true), ("row", false), ("photo", false) }) {
            Console.WriteLine(mix ? "\nThe same with mixed orders (CutMix):" : hidden is null ? "\nWith photo and table row:" : $"\nThe same without the {hidden}, for comparison:");
            Tensor.Seed(1);
            OrderModel model = new(hidden);
            if (hidden is null && !mix) {
                Console.WriteLine(model.Summary(((MultiSample) Collate.Stack([test[0]])).Inputs));
            }
            Trainer trainer = new(model, new MultiLoss(("digit", new SoftCrossEntropyLoss(), 1), ("total", new HuberLoss(), 1)), new AdamW(), new TrainingOptions {
                Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.003, 200), Metrics = [new OutputMetric("digit", new Accuracy()), new OutputMetric("digit", ConfusionMetric.MacroF1(10)), new OutputMetric("total", new MeanAbsoluteError())], Callbacks = hidden is null && !mix ? [new ProgressBar(), new HtmlReport(report, "Orders") { Examples = test }] : [new ProgressBar()]
            });
            trainer.Fit(new DataLoader(training, 64, shuffle: true, workers: 4, batchTransform: mix ? new CutMix(10) { Image = "photo" }.Apply : null), new DataLoader(test, 256, workers: 4));
        }
        Console.WriteLine($"\nReport: {report}");
    }

    /// <summary>Joins each digit with a random table row. The row of a digit is the same in every epoch.</summary>
    sealed class Orders(LabelledImages digits) : IDataset<Sample> {
        public int Count => digits.Count;

        public Sample this[int index] {
            get {
                Sample digit = digits[index];
                Random random = new(index);
                float items = random.Next(1, 10), discount = random.Next(0, 6) / 10f, total = digit.Target.Item() * items * (1 - discount);
                return new MultiSample(new Dictionary<string, Tensor> { ["photo"] = digit.Input, ["row"] = Tensor.FromArray([items / 10, discount], 2) },
                                       new Dictionary<string, Tensor> { ["digit"] = digit.Target, ["total"] = Tensor.FromArray([total / 10], 1) });
            }
        }
    }

    /// <summary>One small network for each input, and one for each answer on top of both.</summary>
    sealed class OrderModel : MultiModule {
        private readonly string? hidden;
        private readonly Module photo, row, digit, total;

        public OrderModel(string? hidden) {
            this.hidden = hidden;
            photo = AddChild(new Sequential(new Conv2D(8, 5, padding: 2), new Relu(), new MaxPool2D(2), new Conv2D(16, 5), new Relu(), new MaxPool2D(2), new Flatten(), new Dense(64), new Relu()), "photo");
            row = AddChild(new Sequential(new Dense(32), new Relu()), "row");
            digit = AddChild(new Dense(10), "digit");
            total = AddChild(new Sequential(new Dense(128), new Relu(), new Dense(64), new Relu(), new Dense(1)), "total");
        }

        protected override IReadOnlyDictionary<string, Tensor> Run(IReadOnlyDictionary<string, Tensor> inputs) {
            Tensor Read(string name) => name == hidden ? 0f * inputs[name] : inputs[name];
            Tensor seen = photo.Forward(Read("photo")), known = row.Forward(Read("row"));
            return new Dictionary<string, Tensor> { ["digit"] = digit.Forward(seen), ["total"] = total.Forward(Tensor.Cat(1, seen, known)) };
        }
    }
}
