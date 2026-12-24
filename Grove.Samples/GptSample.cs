using Grove.Core;
using Grove.Data;
using Grove.Generate;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Text;
using Grove.Train;

namespace Grove.Samples;

/// <summary>A small GPT that writes text letter by letter.</summary>
static class GptSample {
    const int Length = 64;

    /// <summary>Runs the sample.</summary>
    /// <param name="arguments">Optional text file and number of epochs.</param>
    public static void Run(string[] arguments) {
        string text = arguments.Length > 0 ? File.ReadAllText(arguments[0]) : MadeUpText();
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1]) : 3;
        CharacterTokenizer tokenizer = CharacterTokenizer.FromText(text);
        int[] tokens = tokenizer.Encode(text);
        // The end of the text is for validation. A random split would let the model see its neighbours.
        int split = tokens.Length * 9 / 10;
        LanguageModelDataset training = new(tokens[..split], Length, Length / 2), validation = new(tokens[split..], Length);
        if (training.Count is 0 || validation.Count is 0) {
            throw new ArgumentException($"The text is too short. It needs at least {11 * Length} characters.");
        }

        Tensor.Seed(1);
        Gpt model = new(tokenizer.VocabularySize, new TransformerOptions { Features = 96, Heads = 4, Layers = 3, MaxLength = 128, Dropout = 0.1f }, modern: true);
        Console.WriteLine($"{tokens.Length} characters, {tokenizer.VocabularySize} different tokens. Pure guessing has a loss of {Math.Log(tokenizer.VocabularySize):F2}.");
        Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.002f), new TrainingOptions {
            Epochs = epochs, ClipNorm = 1, Schedule = Schedulers.WarmupCosine(0.002, 50, 0.0002), Callbacks = [new PrintProgress()]
        });
        trainer.Fit(new DataLoader(training, 32, shuffle: true, dropLast: training.Count > 32), new DataLoader(validation, 32));

        Console.WriteLine();
        int[] prompt = tokens[split..(split + 20)];
        Console.Write(tokenizer.Decode(prompt));
        foreach (int token in Generator.Stream(model, prompt, new Random(1), new GenerationOptions { MaxTokens = 300, Temperature = 0.7f, TopK = 20 })) {
            Console.Write(tokenizer.Decode([token]));
        }
        Console.WriteLine();
    }

    /// <summary>Simple sentences, so the sample runs without any file.</summary>
    private static string MadeUpText() {
        string[] who = ["the old gardener", "a small fox", "the quiet river", "my neighbor", "the red bird"];
        string[] does = ["looks at", "walks around", "dreams about", "remembers", "protects"];
        string[] what = ["the tall oak", "a field of flowers", "the morning light", "an empty nest", "the stone bridge"];
        string[] when = ["every day", "before the rain", "in autumn", "without a word"];
        Random random = new(1);
        string Pick(string[] words) => words[random.Next(words.Length)];
        return string.Concat(Enumerable.Range(0, 2500).Select(_ => $"{Pick(who)} {Pick(does)} {Pick(what)} {Pick(when)}.\n"));
    }
}
