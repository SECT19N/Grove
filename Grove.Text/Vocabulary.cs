using System.Text;
using System.Text.Json;
using Grove.Core;

namespace Grove.Text;

/// <summary>Names of the special tokens that Grove uses by itself.</summary>
public static class SpecialTokens {
    /// <summary>Fills short texts up to the length of the batch.</summary>
    public const string Padding = "<pad>";

    /// <summary>Stands for text that is not in the vocabulary.</summary>
    public const string Unknown = "<unk>";

    /// <summary>Start of a text.</summary>
    public const string Start = "<bos>";

    /// <summary>End of a text.</summary>
    public const string End = "<eos>";

    /// <summary>A hidden token that the model must guess.</summary>
    public const string Mask = "<mask>";

    /// <summary>Padding, unknown, start and end, in this order, so padding has id 0.</summary>
    public static IReadOnlyList<string> Default { get; } = [Padding, Unknown, Start, End];

    /// <summary>The names used by BERT.</summary>
    public static IReadOnlyList<string> Bert { get; } = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];
}

/// <summary>Two-way table between tokens and ids.</summary>
public sealed class Vocabulary {
    private readonly List<string> tokens = [];
    private readonly Dictionary<string, int> ids = [];
    private readonly HashSet<int> special = [];

    /// <summary>Creates a vocabulary. Ids follow the order, special tokens first.</summary>
    /// <param name="tokens">Normal tokens. Repeated ones are skipped.</param>
    /// <param name="specialTokens">Special tokens, or null for <see cref="SpecialTokens.Default"/>.</param>
    public Vocabulary(IEnumerable<string> tokens, IEnumerable<string>? specialTokens = null) {
        foreach (string token in specialTokens ?? SpecialTokens.Default) {
            special.Add(Add(token));
        }
        foreach (string token in tokens) {
            Add(token);
        }
        UnknownId = Find(SpecialTokens.Unknown) ?? Find("[UNK]");
    }

    /// <summary>Number of tokens.</summary>
    public int Count => tokens.Count;

    /// <summary>All tokens in the order of their ids.</summary>
    public IReadOnlyList<string> Tokens => tokens;

    /// <summary>Id given to text that is not in the vocabulary, or null when there is no such token.</summary>
    public int? UnknownId { get; }

    /// <summary>Token of an id.</summary>
    /// <param name="id">The id.</param>
    public string this[int id] => id >= 0 && id < tokens.Count ? tokens[id]
        : throw new ArgumentOutOfRangeException(nameof(id), $"The vocabulary has ids 0 to {tokens.Count - 1}, not {id}.");

    /// <summary>Id of a token, or the unknown id.</summary>
    /// <param name="token">The token.</param>
    public int this[string token] => Find(token) ?? UnknownId ?? throw new ArgumentException($"'{token}' is not in the vocabulary, and there is no unknown token.", nameof(token));

    /// <summary>Collects the most frequent tokens.</summary>
    /// <param name="tokens">All tokens of the training text.</param>
    /// <param name="maxSize">Largest number of tokens, including the special ones.</param>
    /// <param name="minimumCount">Tokens seen less often are left out.</param>
    /// <param name="specialTokens">Special tokens, or null for <see cref="SpecialTokens.Default"/>.</param>
    /// <returns>The vocabulary, most frequent token first.</returns>
    public static Vocabulary Build(IEnumerable<string> tokens, int maxSize = int.MaxValue, int minimumCount = 1, IReadOnlyCollection<string>? specialTokens = null) {
        specialTokens ??= [.. SpecialTokens.Default];
        IEnumerable<string> ranked = tokens.CountBy(token => token).Where(entry => entry.Value >= minimumCount && !specialTokens.Contains(entry.Key))
            .OrderByDescending(entry => entry.Value).ThenBy(entry => entry.Key, StringComparer.Ordinal)
            .Select(entry => entry.Key);
        return new Vocabulary(ranked.Take(Math.Max(0, maxSize - specialTokens.Count)), specialTokens);
    }

    /// <summary>Looks for a token.</summary>
    /// <param name="token">The token.</param>
    /// <returns>Its id, or null when it is missing.</returns>
    public int? Find(string token) => ids.TryGetValue(token, out int id) ? id : null;

    /// <summary>Tells whether an id belongs to a special token.</summary>
    /// <param name="id">The id.</param>
    /// <returns>True for special tokens.</returns>
    public bool IsSpecial(int id) => special.Contains(id);

    /// <summary>Saves the vocabulary as JSON.</summary>
    /// <param name="path">File to write.</param>
    public void Save(string path) => TextFile.WriteJson(path, new Stored([.. special.Order().Select(id => tokens[id])], [.. tokens.Where((_, id) => !special.Contains(id))]));

    /// <summary>Loads a saved vocabulary, or a text file with one token per line such as the vocab.txt of BERT.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>The vocabulary.</returns>
    public static Vocabulary Load(string path) {
        if (Path.GetExtension(path).Equals(".json", StringComparison.OrdinalIgnoreCase)) {
            Stored stored = TextFile.ReadJson<Stored>(path);
            return new Vocabulary(stored.Tokens, stored.Special);
        }
        Vocabulary result = new(File.ReadLines(path, Encoding.UTF8), []);      // the special tokens keep their line numbers
        foreach (string name in SpecialTokens.Bert.Concat(SpecialTokens.Default)) {
            if (result.Find(name) is int id) {
                result.special.Add(id);
            }
        }
        return result;
    }

    private int Add(string token) {
        if (!ids.TryGetValue(token, out int id)) {
            id = tokens.Count;
            ids[token] = id;
            tokens.Add(token);
        }
        return id;
    }

    private sealed record Stored(string[] Special, string[] Tokens);
}

/// <summary>Small JSON files.</summary>
static class TextFile {
    /// <summary>Writes to a temporary file first, so a crash never leaves half a file.</summary>
    /// <typeparam name="T">Type of the content.</typeparam>
    /// <param name="path">File to write.</param>
    /// <param name="content">What to write.</param>
    public static void WriteJson<T>(string path, T content) {
        string temporary = path + ".tmp";
        File.WriteAllText(temporary, JsonSerializer.Serialize(content, JsonSettings.Plain));
        File.Move(temporary, path, overwrite: true);
    }

    /// <summary>Reads a file and explains what is wrong when it does not fit.</summary>
    /// <typeparam name="T">Type of the content.</typeparam>
    /// <param name="path">File to read.</param>
    /// <returns>The content.</returns>
    public static T ReadJson<T>(string path) where T : class {
        try {
            return JsonSerializer.Deserialize<T>(File.ReadAllText(path), new JsonSerializerOptions { TypeInfoResolver = JsonSettings.Resolver, RespectNullableAnnotations = true, RespectRequiredConstructorParameters = true })
                ?? throw new JsonException("The file is empty.");
        } catch (JsonException error) {
            throw new InvalidDataException($"{path} is not a file saved by Grove: {error.Message}", error);
        }
    }
}
