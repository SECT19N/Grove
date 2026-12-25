using System.Globalization;
using System.IO.Compression;
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Reports;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Learns from sound: which class a sound belongs to, and which words somebody says.</summary>
static class AudioSamples {
    const int DigitRate = 8000;
    static readonly string[] Words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];

    /// <summary>Sorts sounds into classes.</summary>
    /// <param name="arguments">Number of epochs, then the speaker to test on or a folder with one folder of WAV files per class. Without them, all spoken digits but those of one person are for training.</param>
    public static void RunSounds(string[] arguments) {
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0]) : 15;
        bool isOwnFolder = arguments.Length > 1 && Directory.Exists(arguments[1]);
        string folder = isOwnFolder ? arguments[1] : Recordings(), tested = arguments.Length > 1 && !isOwnFolder ? arguments[1] : "yweweler";
        int rate = isOwnFolder ? 16000 : DigitRate;
        AudioFolder sounds = isOwnFolder ? new(folder, rate, seconds: 2) : new(folder, rate, seconds: 1, classOf: path => path.Split('_')[0]);
        (IDataset<Sample> training, IDataset<Sample> validation) = isOwnFolder ? Halves(DatasetSplit.Stratified(sounds, sounds.Labels, new Random(1), 0.8, 0.2)) : BySpeaker(sounds, tested);
        Console.WriteLine($"{training.Count} sounds for training, {validation.Count} for validation" + (isOwnFolder ? "" : $", all by {tested}, whom the model never hears in training"));

        LogMel picture = new(rate);
        ITransform augment = new Compose(new SoundAugment(rate), picture, new HideBands());
        DataLoader loader = new(training, 32, shuffle: true, transform: augment.OnInput(), workers: 4), check = new(validation, 64, transform: picture.OnInput(), workers: 4);
        Tensor.Seed(1);
        Sequential model = Networks.AudioCnn(sounds.Classes.Length);
        string report = Path.Combine(folder, "sounds.html");
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.003f), new TrainingOptions {
            Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.003, loader.BatchCount), Metrics = [new Accuracy(), ConfusionMetric.MacroF1(sounds.Classes.Length)], Callbacks = [new ProgressBar(), new HtmlReport(report, "Sounds") { Classes = sounds.Classes }]
        });
        trainer.Fit(loader, check);
        Console.WriteLine($"Report: {report}");
    }

    /// <summary>Reads spoken numbers of several digits as text, letter by letter.</summary>
    /// <param name="arguments">Number of epochs and the speaker to test on, both optional.</param>
    public static void RunSpeech(string[] arguments) {
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0]) : 25;
        string folder = Recordings(), tested = arguments.Length > 1 ? arguments[1] : "yweweler";
        AudioFolder sounds = new(folder, DigitRate, classOf: path => path.Split('_')[0]);
        (Subset<Sample> training, Subset<Sample> validation) = BySpeaker(sounds, tested);
        LetterReader reader = new(" efghinorstuvwxz");
        LogMel picture = new(DigitRate, TimeFirst: true);
        ITransform augment = new Compose(new SoundAugment(DigitRate, KeepLength: false), picture, new HideBands(LargestTime: 5));
        Func<IReadOnlyList<Sample>, Sample> join = Collate.Pad(targetValue: -1);
        DataLoader loader = new(new Sequences(training, 2400, reader), 16, shuffle: true, transform: augment.OnInput(), collate: join, workers: 4);
        DataLoader check = new(new Sequences(validation, 200, reader), 16, transform: picture.OnInput(), collate: join, workers: 4);
        Console.WriteLine($"{training.Count} recordings for training, {validation.Count} by {tested} for validation, joined to sequences of 2 to 6 digits");

        Tensor.Seed(1);
        SpeechReader model = new(reader.LetterCount);
        string report = Path.Combine(folder, "speech.html"), saved = Path.Combine(folder, "speech.safetensors");
        Trainer trainer = new(model, new CtcLoss(), new AdamW(0.002f), new TrainingOptions {
            Epochs = epochs, ClipNorm = 5, Schedule = Schedulers.WarmupCosine(0.002, loader.BatchCount), Metrics = [ReadingErrors.Words(reader), ReadingErrors.Letters(reader)],
            Callbacks = [new ProgressBar(), new HtmlReport(report, "Speech")]
        });
        trainer.Fit(loader, check);

        ModelFile.Save(saved, model);
        SpeechReader loaded = (SpeechReader) ModelFile.Load(saved);
        int wrong = 0, words = 0, shown = 0;
        Console.WriteLine();
        foreach (Sample batch in check) {
            string[] read = reader.ReadCarefully(loaded.Predict(batch.Input));
            string[] truths = [.. batch.Target.ToArray().Chunk(batch.Target.Size(1)).Select(numbers => reader.Decode(numbers.Select(number => (int) number)))];
            foreach ((string guess, string truth) in read.Zip(truths)) {
                wrong += SpeechMetrics.Levenshtein(guess.Split(' ', StringSplitOptions.RemoveEmptyEntries), truth.Split(' '));
                words += truth.Split(' ').Length;
                if (shown++ < 8) {
                    Console.WriteLine($"  said: {truth}\n  read: {guess}\n");
                }
            }
        }
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"Word errors with the careful search: {(double) wrong / words:P1}\nReport: {report}"));
    }

    /// <summary>Puts 2 to 6 recordings of one speaker behind each other, with short pauses. The sequence with a certain number is always the same.</summary>
    sealed class Sequences : IDataset<Sample> {
        private readonly Subset<Sample> digits;
        private readonly LetterReader reader;
        private readonly int perSpeaker;

        public Sequences(Subset<Sample> digits, int count, LetterReader reader) {
            this.digits = digits;
            this.reader = reader;
            Count = count;
            perSpeaker = 500;                                           // the recordings are sorted by speaker, 500 for each
        }

        public int Count { get; }

        public Sample this[int index] {
            get {
                Random random = new(index);
                int speaker = random.Next(digits.Count / perSpeaker);
                List<float> sound = [];
                List<string> words = [];
                for (int left = random.Next(2, 7); left > 0; left--) {
                    Sample digit = digits[speaker * perSpeaker + random.Next(perSpeaker)];
                    sound.AddRange([.. new float[random.Next(DigitRate / 20, DigitRate / 4)], .. digit.Input.ToArray()]);
                    words.Add(Words[(int) digit.Target.Item()]);
                }
                return new Sample(Tensor.FromArray([.. sound], sound.Count), reader.Encode(string.Join(' ', words)));
            }
        }
    }

    static (IDataset<Sample>, IDataset<Sample>) Halves(Subset<Sample>[] parts) => (parts[0], parts[1]);

    /// <summary>All recordings of one person are for validation. Mixing them would test whether the model remembers voices.</summary>
    static (Subset<Sample> Training, Subset<Sample> Validation) BySpeaker(AudioFolder sounds, string tested) {
        string[] speakers = Array.ConvertAll(sounds.Names, name => name.Split('_')[1]);
        int[] sorted = [.. Enumerable.Range(0, sounds.Count).OrderBy(index => speakers[index], StringComparer.Ordinal)];
        return speakers.Contains(tested) ? (new(sounds, [.. sorted.Where(index => speakers[index] != tested)]), new(sounds, [.. sorted.Where(index => speakers[index] == tested)]))
            : throw new ArgumentException($"'{tested}' is neither a folder nor one of the speakers {string.Join(", ", speakers.Distinct())}.");
    }

    /// <summary>The Free Spoken Digit Dataset (CC BY-SA 4.0): 3000 recordings of single digits by six people.</summary>
    static string Recordings() {
        string folder = Download.DefaultFolder("fsdd"), root = Path.Combine(folder, "free-spoken-digit-dataset-1.0.10", "recordings");
        string archive = Download.Fetch(folder, "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/tags/v1.0.10.zip", "c680098f5d2355ba7cc4bd8b0ca9e0a24c00ebe3b4c552208889a4d28d4fbc2b", allowed: true);
        if (!Directory.Exists(root)) {
            ZipFile.ExtractToDirectory(archive, folder, overwriteFiles: true);
        }
        return root;
    }
}
