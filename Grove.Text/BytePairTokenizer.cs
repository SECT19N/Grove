using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace Grove.Text;

/// <summary>Byte-level pair encoding as in GPT. It can write any text, so nothing is ever unknown. Ids 0 to 255 are the plain bytes.</summary>
/// <remarks>The first choice for your own language model. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="BytePairTokenizer" /></example>
public sealed partial class BytePairTokenizer : ITokenizer {
    private readonly List<(int Left, int Right)> merges;
    private readonly Dictionary<(int Left, int Right), int> mergedIds = [];
    private readonly List<byte[]> pieces = [];
    private readonly string[] specialTokens;

    private BytePairTokenizer(List<(int Left, int Right)> merges, IEnumerable<string> specialTokens) {
        this.merges = merges;
        this.specialTokens = [.. specialTokens.Distinct()];
        for (int value = 0; value < 256; value++) {
            pieces.Add([(byte) value]);
        }
        foreach ((int left, int right) in merges) {
            if (left < 0 || right < 0 || left >= pieces.Count || right >= pieces.Count) {
                throw new InvalidDataException($"The merge of {left} and {right} uses a token that does not exist yet.");
            }
            mergedIds[(left, right)] = pieces.Count;
            pieces.Add([.. pieces[left], .. pieces[right]]);
        }
    }

    /// <inheritdoc/>
    public int VocabularySize => pieces.Count + specialTokens.Length;

    /// <summary>Learns which neighbours to join.</summary>
    /// <param name="texts">Training texts.</param>
    /// <param name="vocabularySize">Wanted number of tokens, including 256 bytes and the special tokens. Small texts can give fewer.</param>
    /// <param name="specialTokens">Special tokens, or null for <see cref="SpecialTokens.Default"/>.</param>
    /// <returns>The tokenizer.</returns>
    public static BytePairTokenizer Train(IEnumerable<string> texts, int vocabularySize, IEnumerable<string>? specialTokens = null) {
        string[] special = [.. (specialTokens ?? SpecialTokens.Default).Distinct()];
        int wanted = vocabularySize - 256 - special.Length;
        if (wanted < 0) {
            throw new ArgumentOutOfRangeException(nameof(vocabularySize), $"The vocabulary needs at least {256 + special.Length} tokens.");
        }
        List<(int[] Symbols, long Count)> words = [];
        foreach ((string word, int count) in texts.SelectMany(Words).CountBy(word => word)) {
            words.Add((Array.ConvertAll(Encoding.UTF8.GetBytes(word), value => (int) value), count));
        }
        int next = 256;
        return new BytePairTokenizer(PairMerger.Learn(words, wanted, (_, _) => next++), special);
    }

    /// <inheritdoc/>
    public int[] Encode(string text) {
        List<int> ids = [];
        Dictionary<string, int[]> known = [];       // most words repeat
        foreach (string word in Words(text)) {
            if (!known.TryGetValue(word, out int[]? encoded)) {
                encoded = EncodeWord(word);
                known[word] = encoded;
            }
            ids.AddRange(encoded);
        }
        return [.. ids];
    }

    /// <inheritdoc/>
    public string Decode(IEnumerable<int> ids) => Encoding.UTF8.GetString([.. ids.SelectMany(Bytes)]);

    /// <summary>Bytes of one token. A character can be spread over several tokens, so a single token is not always readable text.</summary>
    /// <param name="id">Token id.</param>
    /// <returns>Its bytes. Special tokens have none.</returns>
    public byte[] Bytes(int id) => id < 0 || id >= VocabularySize ? throw new ArgumentOutOfRangeException(nameof(id), $"The tokenizer has ids 0 to {VocabularySize - 1}, not {id}.")
        : id < pieces.Count ? pieces[id] : [];

    /// <inheritdoc/>
    public int SpecialId(string name) {
        int position = Array.IndexOf(specialTokens, name);
        return position >= 0 ? pieces.Count + position : throw new ArgumentException($"The tokenizer has no special token '{name}'.", nameof(name));
    }

    /// <summary>Saves the tokenizer as JSON.</summary>
    /// <param name="path">File to write.</param>
    public void Save(string path) => TextFile.WriteJson(path, new Stored([.. merges.Select(pair => new[] { pair.Left, pair.Right })], specialTokens));

    /// <summary>Loads a saved tokenizer.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>The tokenizer.</returns>
    public static BytePairTokenizer Load(string path) {
        Stored stored = TextFile.ReadJson<Stored>(path);
        return stored.Merges.All(pair => pair?.Length is 2) ? new BytePairTokenizer([.. stored.Merges.Select(pair => (pair[0], pair[1]))], stored.Special)
            : throw new InvalidDataException($"{path} has a merge that is not a pair.");
    }

    /// <summary>Joins the pair that was learned first, until none is left.</summary>
    private int[] EncodeWord(string word) {
        List<int> symbols = [.. Encoding.UTF8.GetBytes(word)];
        while (symbols.Count > 1) {
            int best = int.MaxValue;
            for (int i = 0; i < symbols.Count - 1; i++) {
                if (mergedIds.TryGetValue((symbols[i], symbols[i + 1]), out int id) && id < best) {
                    best = id;
                }
            }
            if (best is int.MaxValue) {
                break;
            }
            (int left, int right) = merges[best - 256];
            symbols = PairMerger.Join(symbols, left, right, best);
        }
        return [.. symbols];
    }

    private static IEnumerable<string> Words(string text) => WordPattern().Matches(text).Select(match => match.Value);

    /// <summary>The word pattern of GPT-2: a space belongs to the word after it.</summary>
    [GeneratedRegex(@"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")]
    private static partial Regex WordPattern();

    private sealed record Stored(int[][] Merges, string[] Special);
}

/// <summary>Finds the neighbours that appear together most often and joins them, again and again.</summary>
static class PairMerger {
    /// <summary>Learns merges.</summary>
    /// <param name="words">Symbols of each different word, and how often it appears.</param>
    /// <param name="count">Largest number of merges.</param>
    /// <param name="createSymbol">Gives the id of a joined pair.</param>
    /// <returns>The pairs in the order they were joined.</returns>
    public static List<(int Left, int Right)> Learn(List<(int[] Symbols, long Count)> words, int count, Func<int, int, int> createSymbol) {
        List<int>[] symbols = [.. words.Select(word => word.Symbols.ToList())];
        Dictionary<(int Left, int Right), long> counts = [];
        Dictionary<(int Left, int Right), HashSet<int>> places = [];
        for (int word = 0; word < symbols.Length; word++) {
            Tally(word, words[word].Count);
        }
        List<(int Left, int Right)> merges = [];
        while (merges.Count < count) {
            (int Left, int Right) best = default;
            long bestCount = 1;                     // a pair seen once is not worth a token
            foreach (((int Left, int Right) pair, long seen) in counts) {
                if (seen > bestCount || (seen == bestCount && seen > 1 && pair.CompareTo(best) < 0)) {
                    best = pair;
                    bestCount = seen;
                }
            }
            if (bestCount is 1) {
                break;
            }
            int joined = createSymbol(best.Left, best.Right);
            merges.Add(best);
            foreach (int word in places[best].ToArray()) {
                Tally(word, -words[word].Count);
                symbols[word] = Join(symbols[word], best.Left, best.Right, joined);
                Tally(word, words[word].Count);
            }
        }
        return merges;

        void Tally(int word, long amount) {
            List<int> current = symbols[word];
            for (int i = 0; i < current.Count - 1; i++) {
                (int, int) pair = (current[i], current[i + 1]);
                ref long total = ref CollectionsMarshal.GetValueRefOrAddDefault(counts, pair, out _);
                total += amount;
                if (amount > 0) {
                    if (!places.TryGetValue(pair, out HashSet<int>? found)) {
                        places[pair] = found = [];
                    }
                    found.Add(word);
                } else {
                    places[pair].Remove(word);
                    if (total is 0) {
                        counts.Remove(pair);
                    }
                }
            }
        }
    }

    /// <summary>Replaces every occurrence of a pair, from left to right.</summary>
    /// <param name="symbols">Symbols of a word.</param>
    /// <param name="left">First symbol of the pair.</param>
    /// <param name="right">Second symbol of the pair.</param>
    /// <param name="joined">Symbol that replaces both.</param>
    /// <returns>The shorter word.</returns>
    public static List<int> Join(List<int> symbols, int left, int right, int joined) {
        List<int> result = new(symbols.Count);
        for (int i = 0; i < symbols.Count; i++) {
            if (i + 1 < symbols.Count && symbols[i] == left && symbols[i + 1] == right) {
                result.Add(joined);
                i++;
            } else {
                result.Add(symbols[i]);
            }
        }
        return result;
    }
}
