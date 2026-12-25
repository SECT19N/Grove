using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Grove.Text;

/// <summary>Reads the tokenizer.json files of Gemma, SigLIP 2 and similar models: pairs of characters are joined, spaces are written as "▁", and unknown characters become bytes.</summary>
/// <remarks>Files with other rules, such as those of GPT-2 or BERT, are refused with a clear error instead of giving wrong tokens.</remarks>
public sealed class JsonTokenizer : ITokenizer {
    const string Space = "▁";
    private readonly string[] tokens;
    private readonly Dictionary<string, int> ids = [];
    private readonly Dictionary<(int Left, int Right), (int Rank, int Joined)> merges = [];
    private readonly Dictionary<string, int> specialIds = [];
    private readonly HashSet<int> hidden = [];
    private readonly int[] byteIds;
    private readonly int unknownId;
    private readonly Regex? wholeTokens;
    private readonly bool lowerCase;

    private JsonTokenizer(JsonElement root, bool lowerCase) {
        this.lowerCase = lowerCase;
        JsonElement model = root.GetProperty("model");
        CheckRules(root, model);
        foreach (JsonProperty entry in model.GetProperty("vocab").EnumerateObject()) {
            ids[entry.Name] = entry.Value.GetInt32();
        }
        List<string> whole = [];
        foreach (JsonElement entry in root.GetProperty("added_tokens").EnumerateArray()) {
            string content = entry.GetProperty("content").GetString()!;
            int id = entry.GetProperty("id").GetInt32();
            ids[content] = id;
            if (entry.GetProperty("special").GetBoolean()) {
                specialIds[content] = id;
                hidden.Add(id);
            } else if (content.Length > 0) {
                whole.Add(content);
            }
        }
        int count = ids.Count is 0 ? 0 : ids.Values.Max() + 1;
        if (ids.Values.Any(id => id < 0) || count > 10_000_000) {
            throw new FormatException("A token id is out of range.");
        }
        tokens = new string[count];
        Array.Fill(tokens, "");
        foreach ((string token, int id) in ids) {
            tokens[id] = token;
        }
        int rank = 0;
        foreach (JsonElement entry in model.GetProperty("merges").EnumerateArray()) {
            (string left, string right) = Pair(entry);
            merges.TryAdd((Known(left), Known(right)), (rank++, Known(left + right)));
        }
        unknownId = model.GetProperty("unk_token").GetString() is string unknown ? Known(unknown) : throw new FormatException("There is no token for unknown text.");
        byteIds = [.. Enumerable.Range(0, 256).Select(value => ids.GetValueOrDefault($"<0x{value:X2}>", unknownId))];
        wholeTokens = whole.Count is 0 ? null : new Regex(string.Join('|', whole.OrderByDescending(token => token.Length).Select(Regex.Escape)), RegexOptions.CultureInvariant);

        int Known(string token) => ids.TryGetValue(token, out int id) ? id : throw new FormatException($"The token '{token}' has no id.");
    }

    /// <inheritdoc/>
    public int VocabularySize => tokens.Length;

    /// <summary>Loads a tokenizer.json file.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="lowerCase">Write all text in small letters first. SigLIP 2 was trained that way, but its file does not say so.</param>
    /// <returns>The tokenizer.</returns>
    public static JsonTokenizer Load(string path, bool lowerCase = false) {
        using FileStream file = File.OpenRead(path);
        try {
            using JsonDocument json = JsonDocument.Parse(file);
            return new JsonTokenizer(json.RootElement, lowerCase);
        } catch (Exception error) when (error is JsonException or KeyNotFoundException or InvalidOperationException or FormatException) {
            throw new InvalidDataException($"{path} is not a tokenizer that Grove can read: {error.Message}", error);
        }
    }

    /// <inheritdoc/>
    public int[] Encode(string text) {
        List<int> result = [];
        text = lowerCase ? text.ToLowerInvariant() : text;
        int start = 0;
        foreach (Match match in wholeTokens?.Matches(text) ?? Enumerable.Empty<Match>()) {
            EncodePart(text[start..match.Index], result);
            result.Add(ids[match.Value]);
            start = match.Index + match.Length;
        }
        EncodePart(text[start..], result);
        return [.. result];
    }

    /// <summary>Encodes a text, adds the end token, and fills it up with padding. This is how models with a fixed text length want it.</summary>
    /// <param name="text">The text.</param>
    /// <param name="length">Number of tokens to return. A longer text loses its end, but not the end token.</param>
    /// <returns>Exactly that many ids.</returns>
    public int[] EncodeFixed(string text, int length) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        int[] encoded = Encode(text), result = new int[length];
        int kept = Math.Min(encoded.Length, length - 1);
        Array.Fill(result, SpecialId(SpecialTokens.Padding));
        Array.Copy(encoded, result, kept);
        result[kept] = SpecialId(SpecialTokens.End);
        return result;
    }

    /// <inheritdoc/>
    public string Decode(IEnumerable<int> ids) {
        List<byte> bytes = [];
        foreach (int id in ids) {
            if (id < 0 || id >= tokens.Length) {
                throw new ArgumentOutOfRangeException(nameof(ids), $"The tokenizer has ids 0 to {tokens.Length - 1}, not {id}.");
            }
            if (hidden.Contains(id)) {
                continue;
            }
            string token = tokens[id];
            if (token.Length is 6 && token.StartsWith("<0x", StringComparison.Ordinal) && byte.TryParse(token.AsSpan(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out byte value)) {
                bytes.Add(value);
            } else {
                bytes.AddRange(Encoding.UTF8.GetBytes(token.Replace(Space, " ")));
            }
        }
        return Encoding.UTF8.GetString([.. bytes]);
    }

    /// <inheritdoc/>
    public int SpecialId(string name) => specialIds.TryGetValue(name, out int id) ? id : throw new ArgumentException($"The tokenizer has no special token '{name}'.", nameof(name));

    /// <summary>Joins pairs, best rank first and then from left to right. A queue keeps this fast for long texts, because the whole text is one piece.</summary>
    private void EncodePart(string text, List<int> result) {
        if (text.Length is 0) {
            return;
        }
        List<int> symbols = [];
        foreach (Rune character in text.Replace(" ", Space).EnumerateRunes()) {
            if (ids.TryGetValue(character.ToString(), out int id)) {
                symbols.Add(id);
            } else {
                symbols.AddRange(Encoding.UTF8.GetBytes(character.ToString()).Select(value => byteIds[value]));
            }
        }
        const int Removed = -1;
        int count = symbols.Count;
        int[] next = [.. Enumerable.Range(1, count)], previous = [.. Enumerable.Range(-1, count)];
        PriorityQueue<(int Position, int Left, int Right), (int Rank, int Position)> queue = new();
        for (int i = 0; i < count - 1; i++) {
            Offer(i);
        }
        while (queue.TryDequeue(out (int Position, int Left, int Right) pair, out _)) {
            int right = next[pair.Position];
            if (symbols[pair.Position] != pair.Left || right >= count || symbols[right] != pair.Right) {
                continue;                                   // one of the two was joined with something else in the meantime
            }
            symbols[pair.Position] = merges[(pair.Left, pair.Right)].Joined;
            symbols[right] = Removed;
            next[pair.Position] = next[right];
            if (next[right] < count) {
                previous[next[right]] = pair.Position;
                Offer(pair.Position);
            }
            if (previous[pair.Position] >= 0) {
                Offer(previous[pair.Position]);
            }
        }
        result.AddRange(symbols.Where(symbol => symbol is not Removed));

        void Offer(int position) {
            (int Left, int Right) pair = (symbols[position], symbols[next[position]]);
            if (merges.TryGetValue(pair, out (int Rank, int Joined) merge)) {
                queue.Enqueue((position, pair.Left, pair.Right), (merge.Rank, position));
            }
        }
    }

    /// <summary>Newer files store a merge as a list of two texts, and older ones as one text with a space.</summary>
    private static (string Left, string Right) Pair(JsonElement entry) {
        string[] parts = entry.ValueKind is JsonValueKind.Array ? [.. entry.EnumerateArray().Select(part => part.GetString() ?? "")] : entry.GetString()!.Split(' ');
        return parts is [string left, string right] ? (left, right) : throw new FormatException("A merge is not a pair.");
    }

    private static void CheckRules(JsonElement root, JsonElement model) {
        string kind = model.GetProperty("type").GetString() ?? "";
        if (kind is not "BPE") {
            throw new FormatException($"It is of the kind '{kind}', not BPE.");
        }
        if (!model.TryGetProperty("byte_fallback", out JsonElement fallback) || fallback.ValueKind is not JsonValueKind.True) {
            throw new FormatException("It does not write unknown characters as bytes, so it follows other rules.");
        }
        JsonElement normalizer = root.GetProperty("normalizer");
        if (normalizer.ValueKind is not JsonValueKind.Object || normalizer.GetProperty("type").GetString() is not "Replace"
            || normalizer.GetProperty("pattern").GetProperty("String").GetString() is not " " || normalizer.GetProperty("content").GetString() is not Space) {
            throw new FormatException("It prepares text in a way that is not supported.");
        }
        // By now the text has no spaces left, so cutting at spaces changes nothing.
        if (root.TryGetProperty("pre_tokenizer", out JsonElement cutter) && cutter.ValueKind is JsonValueKind.Object
            && !(cutter.GetProperty("type").GetString() is "Split" && cutter.GetProperty("pattern").TryGetProperty("String", out JsonElement pattern) && pattern.GetString() is " ")) {
            throw new FormatException("It cuts text in a way that is not supported.");
        }
    }
}
