using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Grove.Text;

/// <summary>Turns text into token ids and back.</summary>
public interface ITokenizer {
    /// <summary>Number of different ids, including the special tokens.</summary>
    int VocabularySize { get; }

    /// <summary>Splits a text into ids. Special tokens written in the text are treated as normal text.</summary>
    /// <param name="text">The text.</param>
    /// <returns>Token ids.</returns>
    int[] Encode(string text);

    /// <summary>Joins ids into text. Special tokens are left out.</summary>
    /// <param name="ids">Token ids.</param>
    /// <returns>The text.</returns>
    string Decode(IEnumerable<int> ids);

    /// <summary>Id of a special token, such as <see cref="SpecialTokens.End"/>.</summary>
    /// <param name="name">Name of the token.</param>
    /// <returns>Its id.</returns>
    /// <exception cref="ArgumentException">The tokenizer has no such token.</exception>
    int SpecialId(string name);
}

/// <summary>One token per character. Needs no training and suits small experiments.</summary>
/// <remarks>Use it for first experiments and very small texts. Models then need many more steps per word. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="CharacterTokenizer" /></example>
public sealed class CharacterTokenizer : ITokenizer {
    /// <summary>Creates the tokenizer.</summary>
    /// <param name="vocabulary">Known characters.</param>
    public CharacterTokenizer(Vocabulary vocabulary) => Vocabulary = vocabulary;

    /// <summary>Known characters.</summary>
    public Vocabulary Vocabulary { get; }

    /// <inheritdoc/>
    public int VocabularySize => Vocabulary.Count;

    /// <summary>Uses every character of a text, in alphabetical order.</summary>
    /// <param name="text">Training text.</param>
    /// <returns>The tokenizer.</returns>
    public static CharacterTokenizer FromText(string text) => new(new Vocabulary(Characters(text).Distinct().Order(StringComparer.Ordinal)));

    /// <inheritdoc/>
    public int[] Encode(string text) => [.. Characters(text).Select(character => Vocabulary[character])];

    /// <inheritdoc/>
    public string Decode(IEnumerable<int> ids) => string.Concat(ids.Where(id => !Vocabulary.IsSpecial(id)).Select(id => Vocabulary[id]));

    /// <inheritdoc/>
    public int SpecialId(string name) => Tokenizers.SpecialId(Vocabulary, name);

    /// <summary>Characters outside the basic range, such as emoji, stay whole.</summary>
    private static IEnumerable<string> Characters(string text) => text.EnumerateRunes().Select(rune => rune.ToString());
}

/// <summary>One token per word. Punctuation is separate, and the original spacing is lost.</summary>
/// <remarks>Use it to sort texts into classes. New words become "unknown", so it does not suit writing. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TextExamples.cs" region="WordTokenizer" /></example>
public sealed class WordTokenizer : ITokenizer {
    private readonly bool lowercase;

    /// <summary>Creates the tokenizer.</summary>
    /// <param name="vocabulary">Known words.</param>
    /// <param name="lowercase">Ignore upper and lower case.</param>
    public WordTokenizer(Vocabulary vocabulary, bool lowercase = true) {
        Vocabulary = vocabulary;
        this.lowercase = lowercase;
    }

    /// <summary>Known words.</summary>
    public Vocabulary Vocabulary { get; }

    /// <inheritdoc/>
    public int VocabularySize => Vocabulary.Count;

    /// <summary>Learns the most frequent words.</summary>
    /// <param name="texts">Training texts.</param>
    /// <param name="maxSize">Largest vocabulary, including special tokens.</param>
    /// <param name="minimumCount">Words seen less often become unknown.</param>
    /// <param name="lowercase">Ignore upper and lower case.</param>
    /// <returns>The tokenizer.</returns>
    public static WordTokenizer Train(IEnumerable<string> texts, int maxSize = 30000, int minimumCount = 1, bool lowercase = true)
        => new(Vocabulary.Build(texts.SelectMany(text => Tokenizers.Words(text, lowercase, removeAccents: false)), maxSize, minimumCount), lowercase);

    /// <inheritdoc/>
    public int[] Encode(string text) => [.. Tokenizers.Words(text, lowercase, removeAccents: false).Select(word => Vocabulary[word])];

    /// <inheritdoc/>
    public string Decode(IEnumerable<int> ids) => string.Join(' ', ids.Where(id => !Vocabulary.IsSpecial(id)).Select(id => Vocabulary[id]));

    /// <inheritdoc/>
    public int SpecialId(string name) => Tokenizers.SpecialId(Vocabulary, name);
}

/// <summary>The tokenizer of BERT. Words are split into the longest known pieces, and pieces inside a word start with ##.</summary>
/// <remarks>Use it to train a <c>Bert</c> of your own. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
public sealed class WordPieceTokenizer : ITokenizer {
    /// <summary>Longer words become unknown, as in BERT.</summary>
    const int LongestWord = 100;

    private readonly bool lowercase;
    private readonly int unknownId;

    /// <summary>Creates the tokenizer, for example from the vocab.txt of a published model.</summary>
    /// <param name="vocabulary">Known pieces. Must have an unknown token.</param>
    /// <param name="lowercase">Ignore case and accents, as the "uncased" models do.</param>
    public WordPieceTokenizer(Vocabulary vocabulary, bool lowercase = true) {
        Vocabulary = vocabulary;
        this.lowercase = lowercase;
        unknownId = vocabulary.UnknownId ?? throw new ArgumentException("The vocabulary needs an unknown token.", nameof(vocabulary));
    }

    /// <summary>Known pieces.</summary>
    public Vocabulary Vocabulary { get; }

    /// <inheritdoc/>
    public int VocabularySize => Vocabulary.Count;

    /// <summary>Learns pieces by joining the most frequent neighbours.</summary>
    /// <param name="texts">Training texts.</param>
    /// <param name="vocabularySize">Wanted number of pieces, including special tokens.</param>
    /// <param name="lowercase">Ignore case and accents.</param>
    /// <returns>The tokenizer.</returns>
    public static WordPieceTokenizer Train(IEnumerable<string> texts, int vocabularySize, bool lowercase = true) {
        List<string> pieces = [];
        Dictionary<string, int> pieceIds = [];
        List<(int[] Symbols, long Count)> words = [];
        foreach ((string word, int count) in texts.SelectMany(text => Tokenizers.Words(text, lowercase, lowercase)).CountBy(word => word)) {
            words.Add(([.. word.EnumerateRunes().Select((rune, position) => PieceId(position is 0 ? rune.ToString() : "##" + rune))], count));
        }
        int merges = vocabularySize - SpecialTokens.Bert.Count - pieces.Count;
        PairMerger.Learn(words, merges, (left, right) => PieceId(pieces[left] + pieces[right][2..]));
        return new WordPieceTokenizer(new Vocabulary(pieces, SpecialTokens.Bert), lowercase);

        int PieceId(string piece) {
            if (!pieceIds.TryGetValue(piece, out int id)) {
                id = pieces.Count;
                pieceIds[piece] = id;
                pieces.Add(piece);
            }
            return id;
        }
    }

    /// <inheritdoc/>
    public int[] Encode(string text) {
        List<int> ids = [];
        foreach (string word in Tokenizers.Words(text, lowercase, lowercase)) {
            int before = ids.Count, start = word.Length > LongestWord ? -1 : 0;
            while (start >= 0 && start < word.Length) {
                int end = word.Length;
                int? id = null;
                for (; end > start; end--) {
                    id = Vocabulary.Find(start is 0 ? word[..end] : "##" + word[start..end]);
                    if (id is not null) {
                        ids.Add(id.Value);
                        break;
                    }
                }
                start = id is null ? -1 : end;
            }
            if (start < 0) {
                ids.RemoveRange(before, ids.Count - before);        // one missing piece makes the whole word unknown
                ids.Add(unknownId);
            }
        }
        return [.. ids];
    }

    /// <summary>Encodes one text, or a pair of texts, with the start and separator tokens around them.</summary>
    /// <param name="first">First text.</param>
    /// <param name="second">Second text, or null.</param>
    /// <returns>Ids, and for each one 0 for the first text or 1 for the second.</returns>
    public (int[] Ids, int[] Segments) EncodePair(string first, string? second = null) {
        int start = SpecialId("[CLS]"), separator = SpecialId("[SEP]");
        int[] left = [start, .. Encode(first), separator], right = second is null ? [] : [.. Encode(second), separator];
        return ([.. left, .. right], [.. new int[left.Length], .. Enumerable.Repeat(1, right.Length)]);
    }

    /// <inheritdoc/>
    public string Decode(IEnumerable<int> ids) {
        StringBuilder text = new();
        foreach (int id in ids.Where(id => !Vocabulary.IsSpecial(id))) {
            string piece = Vocabulary[id];
            bool inside = piece.StartsWith("##", StringComparison.Ordinal) && piece.Length > 2;
            if (!inside && text.Length > 0) {
                text.Append(' ');
            }
            text.Append(inside ? piece[2..] : piece);
        }
        return text.ToString();
    }

    /// <inheritdoc/>
    public int SpecialId(string name) => Tokenizers.SpecialId(Vocabulary, name);
}

/// <summary>Parts shared by the tokenizers.</summary>
static partial class Tokenizers {
    /// <summary>Splits text into words, with each punctuation mark and each Chinese character on its own.</summary>
    /// <param name="text">The text.</param>
    /// <param name="lowercase">Change to lower case.</param>
    /// <param name="removeAccents">Turn é into e.</param>
    /// <returns>The words.</returns>
    public static IEnumerable<string> Words(string text, bool lowercase, bool removeAccents) {
        // Accents go first, as in BERT. The Turkish İ has a small letter only without its dot.
        if (removeAccents) {
            text = string.Concat(text.Normalize(NormalizationForm.FormD).Where(character => CharUnicodeInfo.GetUnicodeCategory(character) is not UnicodeCategory.NonSpacingMark));
        }
        if (lowercase) {
            text = text.ToLowerInvariant();
        }
        return WordPattern().Matches(text).Select(match => match.Value);
    }

    /// <summary>Id of a special token, with a clear error when it is missing.</summary>
    /// <param name="vocabulary">Where to look.</param>
    /// <param name="name">Name of the token.</param>
    /// <returns>The id.</returns>
    public static int SpecialId(Vocabulary vocabulary, string name) => vocabulary.Find(name) is int id && vocabulary.IsSpecial(id) ? id
        : throw new ArgumentException($"The tokenizer has no special token '{name}'.", nameof(name));

    [GeneratedRegex(@"[\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]|[\p{P}$+<=>^`|~]|[^\s\p{P}$+<=>^`|~\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]+")]
    private static partial Regex WordPattern();
}
