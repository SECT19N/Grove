using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Text;
using Grove.Train;

namespace Grove.Samples;

/// <summary>A small SigLIP that finds the right description for a picture. Then its image part and its text part get different number types.</summary>
static class MatchSample {
    const int TextLength = 6;
    static readonly string[] Clothes = ["t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"];
    static readonly (string Name, float[] Color)[] Colors = [("red", [1, 0.1f, 0.1f]), ("green", [0.1f, 1, 0.1f]), ("blue", [0.1f, 0.2f, 1]), ("yellow", [1, 1, 0.1f]), ("purple", [0.8f, 0.1f, 1]), ("white", [1, 1, 1])];

    /// <summary>Trains on most combinations of color and garment, and tests on all of them.</summary>
    /// <param name="arguments">Fashion-MNIST folder and number of epochs, both optional.</param>
    public static void Run(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0] : Download.DefaultFolder("fashion");
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1], CultureInfo.InvariantCulture) : 5;
        string[] captions = [.. Colors.SelectMany(color => Clothes.Select(garment => $"a {color.Name} {garment}"))];
        WordTokenizer tokenizer = WordTokenizer.Train(captions);
        Tensor texts = Tokens(captions);
        TintedClothes training = new(BuiltInDatasets.FashionMnist(folder, training: true, download: true), texts, onlyKnown: true);
        TintedClothes test = new(BuiltInDatasets.FashionMnist(folder, training: false, download: true), texts, onlyKnown: false);

        Tensor.Seed(1);
        Siglip model = new(new SiglipOptions { Features = 96, Heads = 4, Layers = 3, HiddenSize = 192, ImageSize = 28, PatchSize = 7, VocabularySize = tokenizer.VocabularySize, TextLength = TextLength });
        Console.WriteLine($"Each picture has one of {captions.Length} descriptions. {captions.Where((_, id) => IsHeldOut(id)).Count()} of them never appear in training: {string.Join(", ", captions.Where((_, id) => IsHeldOut(id)).Take(3))}, ...");
        new Trainer(model, new MultiLoss(("scores", new PairLoss(), 1)), new AdamW(), new TrainingOptions { Epochs = epochs, Schedule = Schedulers.WarmupCosine(0.001, 300), Callbacks = [new ProgressBar()] })
            .Fit(new DataLoader(training, 64, shuffle: true, workers: 4), new DataLoader(test, 64, workers: 4));

        string saved = Path.Combine(folder, "match.safetensors");
        Checkpoint.Save(saved, model);
        Console.WriteLine($"\n{"image part",-10} {"text part",-10} {"memory",8} {"known",8} {"new",8} {"same answer",12}");
        int[]? expected = null;
        foreach ((NumberType vision, NumberType text) in ((NumberType, NumberType)[]) [(NumberType.Float32, NumberType.Float32), (NumberType.Float16, NumberType.Int8), (NumberType.Int8, NumberType.Int8), (NumberType.Int8, NumberType.Int4)]) {
            Checkpoint.Load(saved, model);
            model.Quantize(name => name.StartsWith("vision.", StringComparison.Ordinal) ? vision : text);
            int[] answers = Answers();
            expected ??= answers;
            double Share(bool heldOut) {
                int[] rows = [.. Enumerable.Range(0, answers.Length).Where(row => IsHeldOut(test.Caption(row)) == heldOut)];
                return rows.Average(row => answers[row] == test.Caption(row) ? 1.0 : 0);
            }
            double same = answers.Zip(expected).Average(pair => pair.First == pair.Second ? 1.0 : 0);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{vision,-10} {text,-10} {model.ByteCount() / 1024,5} KB {Share(false),8:P1} {Share(true),8:P1} {same,12:P1}"));
        }

        Tensor Tokens(string[] lines) {
            int end = tokenizer.SpecialId(SpecialTokens.End), padding = tokenizer.SpecialId(SpecialTokens.Padding);
            int[][] rows = [.. lines.Select(line => (int[]) [.. tokenizer.Encode(line), end])];
            return TextBatches.Pad([.. rows.Select(row => (int[]) [.. row, .. Enumerable.Repeat(padding, Math.Max(0, TextLength - row.Length))])], padding, TextLength).Tokens;
        }

        // The texts are turned into vectors once and then compared with all pictures.
        int[] Answers() {
            using IDisposable pause = Autograd.NoGrad();
            model.SetTraining(false);
            Tensor known = model.EmbedTexts(texts);
            return [.. new DataLoader(test, 256, workers: 4).SelectMany(batch => {
                float[] scores = model.Compare(model.EmbedImages(batch.Input), known).ToArray();
                return scores.Chunk(captions.Length).Select(row => Array.IndexOf(row, row.Max()));
            })];
        }
    }

    /// <summary>Every garment misses one color in training, so the model must understand the two words separately.</summary>
    static bool IsHeldOut(int caption) => caption / Clothes.Length == caption % Clothes.Length % Colors.Length;

    /// <summary>Colors gray pictures. A picture has the same color in every epoch.</summary>
    sealed class TintedClothes(LabelledImages source, Tensor texts, bool onlyKnown) : IDataset<Sample> {
        public int Count => source.Count;

        public int Caption(int index) => Caption(index, (int) source[index].Target.Item());

        public Sample this[int index] {
            get {
                Sample gray = source[index];
                int caption = Caption(index, (int) gray.Target.Item());
                Tensor picture = gray.Input * Tensor.FromArray(Colors[caption / Clothes.Length].Color, 3, 1, 1);
                return new MultiSample(new Dictionary<string, Tensor> { ["images"] = picture, ["texts"] = texts.Slice(0, caption, caption + 1).Reshape(-1) },
                                       new Dictionary<string, Tensor> { ["scores"] = Tensor.Full(caption) });
            }
        }

        private int Caption(int index, int garment) {
            Random random = new(index);
            int caption;
            do {
                caption = random.Next(Colors.Length) * Clothes.Length + garment;
            } while (onlyKnown && IsHeldOut(caption));
            return caption;
        }
    }
}
