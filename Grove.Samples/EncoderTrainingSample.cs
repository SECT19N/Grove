using System.Globalization;
using System.Text.RegularExpressions;
using Grove.Core;
using Grove.Generate;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Teaches a text encoder the words of a field. Here these are names of functions, and their descriptions in the comments of C# code.</summary>
static partial class EncoderTrainingSample {
    /// <summary>Everyday sentences, to see whether the model forgets what it knew. Each pair means the same.</summary>
    static readonly (string First, string Second)[] Everyday = [
        ("public transport in winter", "The trains are late again because of the snow."), ("I hurt myself during a holiday", "He broke his leg while skiing."), ("problems with a computer", "My laptop does not turn on anymore."),
        ("an animal outside", "A fox crossed the garden at night."), ("dessert for a party", "She baked a cake for her brother's birthday."), ("politics", "The new law will be discussed in parliament on Monday."),
        ("bad business results", "The company lost a lot of money last year."), ("a popular band", "The concert was sold out within minutes."), ("growing vegetables", "Tomatoes need a lot of sun."), ("a new home", "They moved to a smaller flat near the sea.")
    ];

    /// <summary>Trains on most files and tests on the others.</summary>
    /// <param name="arguments">Folder with C# code that has comments, and the number of epochs, both optional.</param>
    public static void Run(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0] : Directory.GetCurrentDirectory();
        int epochs = arguments.Length > 1 ? int.Parse(arguments[1], CultureInfo.InvariantCulture) : 3;
        (string Name, string Text)[][] files = [.. Directory.EnumerateFiles(folder, "*.cs", SearchOption.AllDirectories).Where(file => !file.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}"))
            .Order(StringComparer.Ordinal).Select(file => Described(File.ReadAllText(file))).Where(own => own.Length > 0)];
        if (files.Length < 10) {
            throw new ArgumentException($"{folder} has only {files.Length} C# files with comments. Start the sample in the folder of Grove, or name another one with code.");
        }
        // Whole files are kept for the test, because neighbours in one file are often alike.
        new Random(1).Shuffle(files);
        int kept = files.Length / 5;
        (string First, string Second)[] test = [.. files[..kept].SelectMany(file => file).DistinctBy(pair => pair.Text).DistinctBy(pair => pair.Name)];
        HashSet<string> secret = [.. test.Select(pair => pair.Second)];
        (string First, string Second)[] known = [.. files[kept..].SelectMany(file => file).Distinct().Where(pair => !secret.Contains(pair.Text))];
        Console.WriteLine($"{known.Length} names with descriptions for training, {test.Length} from other files for the test");

        TextEncoder encoder = TextEncoder.Load(SimilarSample.MiniLm());
        Show("before");
        encoder.Train(known, new TrainingOptions { Epochs = epochs, Callbacks = [new ProgressBar()] });
        Show("after");
        string target = Path.Combine(Download.DefaultFolder("models"), "code-search");
        encoder.Save(target);
        Console.WriteLine($"Saved in {target}");

        void Show(string when) {
            (double first, double ten) = Found(test);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{when,-7} right description first {first:P1}, among the best ten {ten:P1}, everyday sentences {Found(Everyday).First:P0}"));
        }

        (double First, double Ten) Found((string First, string Second)[] pairs) {
            float[][] scores = [.. TextEncoder.Similarity(encoder.Embed([.. pairs.Select(pair => pair.First)]), encoder.Embed([.. pairs.Select(pair => pair.Second)])).ToArray().Chunk(pairs.Length)];
            int[] places = [.. scores.Select((row, right) => row.Count(score => score > row[right]))];
            return (places.Average(place => place is 0 ? 1.0 : 0), places.Average(place => place < 10 ? 1.0 : 0));
        }
    }

    /// <summary>Names of types, functions and properties in words, with the first line of their comment.</summary>
    static (string Name, string Text)[] Described(string code) => [.. Summaries().Matches(code.Replace("\r\n", "\n")).Select(match
        => (string.Join(' ', NameParts().Matches(match.Groups["name"].Value).Select(part => part.Value)).ToLowerInvariant(), Tags().Replace(match.Groups["text"].Value, "$1"))).Where(pair => pair.Item2.Length > 20)];

    [GeneratedRegex("""/// <summary>(?<text>.*?)</summary>\n(?:\s*(?:///|\[).*\n)*\s*(?:public|internal|private|protected|static) [^\n=(;{]*?\b(?<name>\w+)\s*(?:<[^>\n]*>)?\s*[({=;:]""")]
    private static partial Regex Summaries();

    [GeneratedRegex("[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")]
    private static partial Regex NameParts();

    [GeneratedRegex("""<see(?:also)? \w+="(?:[^"]*[.])?([^".]*)"\s*/>|</?\w+[^>]*>""")]
    private static partial Regex Tags();
}
