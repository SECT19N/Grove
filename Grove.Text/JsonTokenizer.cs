using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Grove.Text;

/// <summary>Reads the tokenizer.json files of published models. Four kinds are known: joined characters with "▁" for spaces (Gemma, SigLIP 2, Phi-3), joined bytes (GPT-2, Llama 3, Qwen, SmolLM2, RoBERTa), word pieces (BERT, MPNet), and the best-scoring pieces (Unigram: XLM-RoBERTa, multilingual E5, T5).</summary>
/// <remarks>
/// <para>Use it with published models. Loading them already brings the right one along.</para>
/// <para>Files with other rules are refused with a clear error instead of giving wrong tokens. Special tokens in a text are treated as plain text, and start and end tokens are not added. Use <see cref="SpecialId"/> or <see cref="ChatTemplate"/> for them. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</para>
/// </remarks>
public sealed partial class JsonTokenizer : ITokenizer {
    const string Space = "▁";
    const string Inside = "##";
    const int LongestWord = 100;
    const int MostRemembered = 100_000;

    /// <summary>How the file turns text into tokens.</summary>
    private enum Kind { Characters, Bytes, WordPieces, Unigram }

    /// <summary>GPT-2 writes each byte as a letter that can be seen. These are the letters of the bytes 0 to 255.</summary>
    static readonly char[] ByteLetters = MakeByteLetters();
    static readonly Dictionary<char, byte> LetterBytes = ByteLetters.Index().ToDictionary(entry => entry.Item, entry => (byte) entry.Index);

    private readonly Kind kind;
    /// <summary>Steps that cut a text. The second argument tells whether it is at the very beginning.</summary>
    private readonly List<Func<string, bool, IEnumerable<string>>> cutters = [];
    private readonly TextCleaner cleaner;
    private readonly UnigramTokens? unigram;
    private readonly HashSet<int> addedIds = [];
    private readonly ConcurrentDictionary<string, int[]> remembered = new();
    private readonly bool wholePiecesFirst;
    private readonly bool pieceLowerCase;
    private readonly bool removeAccents;
    private readonly bool dropsInvisible;
    private readonly string[] tokens;
    private readonly Dictionary<string, int> ids = [];
    private readonly Dictionary<(int Left, int Right), (int Rank, int Joined)> merges = [];
    private readonly Dictionary<string, int> specialIds = [];
    private readonly PairPart[]? pairRule;
    private readonly HashSet<int> hidden = [];
    private readonly int[] byteIds;
    private readonly int unknownId;
    private readonly Regex? wholeTokens;
    private readonly bool lowerCase;

    private JsonTokenizer(JsonElement root, bool lowerCase) {
        this.lowerCase = lowerCase;
        JsonElement model = root.GetProperty("model");
        kind = KindOf(root, model);
        JsonElement normalizer = Optional(root, "normalizer");
        cleaner = new TextCleaner(kind is Kind.WordPieces ? default : normalizer);
        AddsSpace = cleaner.Prepends;
        if (kind is Kind.Bytes) {
            wholePiecesFirst = Optional(model, "ignore_merges").ValueKind is JsonValueKind.True;
            AddCutters(Optional(root, "pre_tokenizer"));
        } else if (kind is Kind.WordPieces) {
            dropsInvisible = Optional(normalizer, "clean_text").ValueKind is not JsonValueKind.False;
            pieceLowerCase = Optional(normalizer, "lowercase").ValueKind is JsonValueKind.True;
            removeAccents = Optional(normalizer, "strip_accents") is { ValueKind: JsonValueKind.True or JsonValueKind.False } own ? own.GetBoolean() : pieceLowerCase;
        }
        if (kind is Kind.Unigram) {
            (string Piece, double Score)[] scores = [.. model.GetProperty("vocab").EnumerateArray().Select(entry => (entry[0].GetString()!, entry[1].GetDouble()))];
            unigram = new UnigramTokens(scores, Optional(model, "unk_id") is { ValueKind: JsonValueKind.Number } unknownPlace ? unknownPlace.GetInt32() : -1);
            foreach ((int id, (string piece, _)) in scores.Index()) {
                ids[piece] = id;
            }
            AddSpaceCutters(Optional(root, "pre_tokenizer"));
        } else {
            foreach (JsonProperty entry in model.GetProperty("vocab").EnumerateObject()) {
                ids[entry.Name] = entry.Value.GetInt32();
            }
        }
        List<string> whole = [];
        foreach (JsonElement entry in root.GetProperty("added_tokens").EnumerateArray()) {
            string content = entry.GetProperty("content").GetString()!;
            int id = entry.GetProperty("id").GetInt32();
            ids[content] = id;
            addedIds.Add(id);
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
        foreach (JsonElement entry in kind is Kind.WordPieces or Kind.Unigram ? default : model.GetProperty("merges").EnumerateArray()) {
            (string left, string right) = Pair(entry);
            merges.TryAdd((Known(left), Known(right)), (rank++, Known(left + right)));
        }
        // Some files have no token for control characters. Such bytes are left out, as in the original programs.
        unknownId = kind is Kind.Bytes or Kind.Unigram ? -1 : Optional(model, "unk_token").GetString() is string unknown ? Known(unknown) : throw new FormatException("There is no token for unknown text.");
        byteIds = [.. Enumerable.Range(0, 256).Select(value => kind is Kind.Bytes ? ids.GetValueOrDefault(ByteLetters[value].ToString(), unknownId) : ids.GetValueOrDefault($"<0x{value:X2}>", unknownId))];
        wholeTokens = whole.Count is 0 ? null : new Regex(string.Join('|', whole.OrderByDescending(token => token.Length).Select(Regex.Escape)), RegexOptions.CultureInvariant);

        (StartIds, EndIds) = ReadAround(Optional(root, "post_processor"));
        pairRule = ReadPair(Optional(root, "post_processor"));

        int Known(string token) => ids.TryGetValue(token, out int id) ? id : throw new FormatException($"The token '{token}' has no id.");
    }

    /// <inheritdoc/>
    public int VocabularySize => tokens.Length;

    /// <summary>Whether a space is put in front of each text, as in Phi-3 and XLM-RoBERTa. <see cref="Decode"/> takes it away again.</summary>
    public bool AddsSpace { get; private set; }

    /// <summary>Tokens that the file wants before each text, such as [CLS]. <see cref="Encode"/> does not add them. Empty if the file names none.</summary>
    public IReadOnlyList<int> StartIds { get; }

    /// <summary>Tokens that the file wants after each text, such as [SEP]. <see cref="Encode"/> does not add them. Empty if the file names none.</summary>
    public IReadOnlyList<int> EndIds { get; }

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

    /// <summary>Makes a tokenizer from the settings of a GGUF file. Only files that join bytes can be used, such as those of Llama 3, Qwen and SmolLM2.</summary>
    /// <param name="metadata">All settings of the file.</param>
    /// <returns>The tokenizer.</returns>
    /// <exception cref="NotSupportedException">The file follows other rules.</exception>
    public static JsonTokenizer FromGguf(IReadOnlyDictionary<string, object> metadata) {
        const int Control = 3, Added = 4;
        const string Words = @"[^\r\n\p{L}\p{N}]?\p{L}+", Rest = @" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", Endings = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
        string kind = Text("tokenizer.ggml.model"), rules = Text("tokenizer.ggml.pre");
        if (kind is not "gpt2") {
            throw new NotSupportedException($"The file has a tokenizer of the kind '{kind}'. Only 'gpt2', which joins bytes, is supported.");
        }
        JsonObject cutter = rules switch {
            "gpt-2" or "gpt2" => Bytes(true),
            "smollm" => Sequence(new JsonObject { ["type"] = "Digits", ["individual_digits"] = true }, Bytes(true)),
            "llama-bpe" or "llama3" or "llama-v3" => Sequence(Split($@"{Endings}|{Words}|\p{{N}}{{1,3}}|{Rest}"), Bytes(false)),
            "qwen2" => Sequence(Split($@"{Endings}|{Words}|\p{{N}}|{Rest}"), Bytes(false)),
            _ => throw new NotSupportedException($"The file cuts text by the rules '{rules}'. Known are gpt-2, smollm, llama-bpe and qwen2.")
        };
        string[] tokens = [.. List("tokenizer.ggml.tokens").Cast<string>()];
        int[] kinds = [.. List("tokenizer.ggml.token_type").Select(Convert.ToInt32)];
        if (kinds.Length != tokens.Length) {
            throw new InvalidDataException("The lists of tokens and of their kinds have different lengths.");
        }
        // The same content as in a tokenizer.json, so there is one place that knows the rules.
        JsonObject vocabulary = [];
        JsonArray added = [];
        foreach ((int id, string token) in tokens.Index()) {
            vocabulary[token] = id;
            if (kinds[id] is Control or Added) {
                added.Add((JsonNode) new JsonObject { ["id"] = id, ["content"] = token, ["special"] = kinds[id] is Control });
            }
        }
        JsonObject content = new() {
            ["added_tokens"] = added, ["normalizer"] = rules is "qwen2" ? new JsonObject { ["type"] = "NFC" } : null, ["pre_tokenizer"] = cutter,
            ["model"] = new JsonObject {
                ["type"] = "BPE", ["vocab"] = vocabulary, ["merges"] = new JsonArray([.. List("tokenizer.ggml.merges").Select(merge => (JsonNode) (string) merge)]),
                ["ignore_merges"] = rules is "llama-bpe" or "llama3" or "llama-v3"
            }
        };
        try {
            using JsonDocument json = JsonDocument.Parse(content.ToJsonString());
            return new JsonTokenizer(json.RootElement, lowerCase: false);
        } catch (Exception error) when (error is KeyNotFoundException or InvalidOperationException or FormatException) {
            throw new InvalidDataException($"The tokenizer in the file cannot be read: {error.Message}", error);
        }

        static JsonObject Bytes(bool cuts) => new() { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["use_regex"] = cuts };
        static JsonObject Split(string pattern) => new() { ["type"] = "Split", ["pattern"] = new JsonObject { ["Regex"] = pattern }, ["behavior"] = "Isolated", ["invert"] = false };
        static JsonObject Sequence(params JsonNode[] steps) => new() { ["type"] = "Sequence", ["pretokenizers"] = new JsonArray(steps) };
        string Text(string name) => metadata.GetValueOrDefault(name) as string ?? "";
        object[] List(string name) => metadata.GetValueOrDefault(name) as object[] ?? throw new InvalidDataException($"The file has no list '{name}'.");
    }

    /// <inheritdoc/>
    public int[] Encode(string text) {
        List<int> result = [];
        text = lowerCase ? text.ToLowerInvariant() : text;
        int start = 0;
        foreach (Match match in wholeTokens?.Matches(text) ?? Enumerable.Empty<Match>()) {
            EncodePart(text[start..match.Index], start is 0, result);
            result.Add(ids[match.Value]);
            start = match.Index + match.Length;
        }
        EncodePart(text[start..], start is 0, result);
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
        string text = DecodePiece(ids);
        return AddsSpace && text.StartsWith(' ') ? text[1..] : text;
    }

    /// <summary>Turns tokens from the middle of a text back into text. Other than <see cref="Decode"/>, it keeps a space at the start.</summary>
    /// <param name="ids">Token ids.</param>
    /// <returns>The text.</returns>
    public string DecodePiece(IEnumerable<int> ids) {
        List<byte> bytes = [];
        foreach (int id in ids) {
            if (id < 0 || id >= tokens.Length) {
                throw new ArgumentOutOfRangeException(nameof(ids), $"The tokenizer has ids 0 to {tokens.Length - 1}, not {id}.");
            }
            if (hidden.Contains(id)) {
                continue;
            }
            string token = tokens[id];
            if (kind is Kind.WordPieces) {
                bool continues = token.StartsWith(Inside, StringComparison.Ordinal) && token.Length > Inside.Length;
                bytes.AddRange(Encoding.UTF8.GetBytes(continues ? token[Inside.Length..] : bytes.Count > 0 ? " " + token : token));
            } else if (kind is Kind.Bytes) {
                bytes.AddRange(addedIds.Contains(id) ? Encoding.UTF8.GetBytes(token) : token.Select(letter => LetterBytes.GetValueOrDefault(letter, (byte) '?')));
            } else if (token.Length is 6 && token.StartsWith("<0x", StringComparison.Ordinal) && byte.TryParse(token.AsSpan(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out byte value)) {
                bytes.Add(value);
            } else {
                bytes.AddRange(Encoding.UTF8.GetBytes(token.Replace(Space, " ")));
            }
        }
        return Encoding.UTF8.GetString([.. bytes]);
    }

    /// <inheritdoc/>
    public int SpecialId(string name) => specialIds.TryGetValue(name, out int id) ? id : throw new ArgumentException($"The tokenizer has no special token '{name}'.", nameof(name));

    /// <summary>Whether the file says how to join two texts for models that read both together.</summary>
    public bool CanPair => pairRule is not null;

    /// <summary>Joins two texts, such as a question and an answer, with the special tokens that the file names for this.</summary>
    /// <param name="first">The first text.</param>
    /// <param name="second">The second text.</param>
    /// <param name="maxLength">Most tokens for both together, or null for all. The longer text loses its end first.</param>
    /// <returns>The tokens, and for each of them the kind of its text, which is 0 or 1.</returns>
    /// <exception cref="NotSupportedException">The file does not say how to join texts.</exception>
    public (int[] Tokens, int[] Segments) EncodePair(string first, string second, int? maxLength = null) {
        if (pairRule is null) {
            throw new NotSupportedException("The tokenizer does not say how to join two texts.");
        }
        int[][] texts = [Encode(first), Encode(second)];
        if (maxLength is int most) {
            int room = most - pairRule.Sum(part => part.Tokens.Length);
            if (room < 2) {
                throw new ArgumentOutOfRangeException(nameof(maxLength), $"{most} tokens leave no room for two texts.");
            }
            int shorter = texts[0].Length <= texts[1].Length ? 0 : 1, kept = Math.Min(texts[shorter].Length, room / 2);
            if (texts[0].Length + texts[1].Length > room) {
                texts[shorter] = texts[shorter][..kept];
                texts[1 - shorter] = texts[1 - shorter][..(room - kept)];
            }
        }
        (int Token, int Segment)[] joined = [.. pairRule.SelectMany(part => (part.Text is int text ? texts[text] : part.Tokens).Select(token => (token, part.Segment)))];
        return ([.. joined.Select(entry => entry.Token)], [.. joined.Select(entry => entry.Segment)]);
    }

    /// <summary>Whether there is a special token with this name.</summary>
    /// <param name="name">Name of the token, such as "&lt;|im_start|&gt;".</param>
    /// <returns>True if <see cref="SpecialId"/> would find it.</returns>
    public bool HasSpecial(string name) => specialIds.ContainsKey(name);

    /// <summary>Encodes text without any added tokens in it.</summary>
    private void EncodePart(string text, bool isFirst, List<int> result) {
        text = cleaner.Clean(text);
        if (text.Length is 0) {
            return;
        }
        if (kind is Kind.Characters) {
            List<int> symbols = [];
            foreach (Rune character in text.EnumerateRunes()) {
                if (ids.TryGetValue(character.ToString(), out int id)) {
                    symbols.Add(id);
                } else {
                    symbols.AddRange(Encoding.UTF8.GetBytes(character.ToString()).Select(value => byteIds[value]));
                }
            }
            result.AddRange(Join(symbols));
            return;
        }
        IEnumerable<string> pieces = kind is Kind.WordPieces ? Tokenizers.Words(dropsInvisible ? WithoutInvisible(text) : text, pieceLowerCase, removeAccents)
            : cutters.Aggregate((IEnumerable<string>) [text], (parts, cut) => parts.SelectMany((part, place) => cut(part, isFirst && place is 0)));
        foreach (string piece in pieces) {
            if (!remembered.TryGetValue(piece, out int[]? own)) {
                own = kind is Kind.WordPieces ? CutWord(piece) : unigram?.Encode(piece) ?? JoinBytes(piece);
                if (remembered.Count < MostRemembered) {
                    remembered[piece] = own;
                }
            }
            result.AddRange(own);
        }
    }

    /// <summary>Removes letters that cannot be seen, such as spaces without a width. Tabs and line breaks stay, because they separate words.</summary>
    private static string WithoutInvisible(string text) => string.Concat(text.Where(letter => letter is '\t' or '\n' or '\r' || letter is not '\uFFFD' && char.GetUnicodeCategory(letter) is not (UnicodeCategory.Control or UnicodeCategory.Format)));

    private int[] JoinBytes(string piece) {
        byte[] bytes = Encoding.UTF8.GetBytes(piece);
        return wholePiecesFirst && ids.TryGetValue(string.Concat(bytes.Select(value => ByteLetters[value])), out int whole) ? [whole] : [.. Join([.. bytes.Select(value => byteIds[value]).Where(id => id >= 0)])];
    }

    /// <summary>Takes the longest known piece again and again. One missing piece makes the whole word unknown.</summary>
    private int[] CutWord(string word) {
        List<int> found = [];
        for (int start = 0; start < word.Length;) {
            int end = word.Length, id = 0;
            while (end > start && !ids.TryGetValue(start is 0 ? word[..end] : Inside + word[start..end], out id)) {
                end--;
            }
            if (end == start || word.Length > LongestWord) {
                return [unknownId];
            }
            found.Add(id);
            start = end;
        }
        return [.. found];
    }

    /// <summary>Joins pairs, best rank first and then from left to right. A queue keeps this fast for long texts, because the whole text is one piece.</summary>
    private IEnumerable<int> Join(List<int> symbols) {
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
        return symbols.Where(symbol => symbol is not Removed);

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

    private static JsonElement Optional(JsonElement parent, string name) => parent.ValueKind is JsonValueKind.Object && parent.TryGetProperty(name, out JsonElement value) ? value : default;

    /// <summary>Finds out which rules a file follows, and refuses all that would give wrong tokens.</summary>
    private static Kind KindOf(JsonElement root, JsonElement model) {
        string name = Optional(model, "type").ValueKind is JsonValueKind.String ? model.GetProperty("type").GetString()! : model.TryGetProperty("merges", out _) ? "BPE"
            : Optional(model, "vocab").ValueKind is JsonValueKind.Array ? "Unigram" : model.TryGetProperty("continuing_subword_prefix", out _) ? "WordPiece" : "";              // older files do not name it
        JsonElement normalizer = Optional(root, "normalizer"), cutter = Optional(root, "pre_tokenizer");
        string prepares = TypeOf(normalizer), cuts = TypeOf(cutter);
        if (name is "WordPiece") {
            return prepares is "BertNormalizer" && cuts is "BertPreTokenizer" && Optional(model, "continuing_subword_prefix").GetString() is Inside ? Kind.WordPieces
                : throw new FormatException("It prepares or cuts words in another way than BERT, which is not supported.");
        }
        if (name is "Unigram") {
            return Optional(model, "byte_fallback").ValueKind is not JsonValueKind.True ? Kind.Unigram : throw new FormatException("It writes unknown letters as bytes (byte_fallback), which is not supported for this kind.");
        }
        if (name is not "BPE") {
            throw new FormatException($"It is of the kind '{name}'. BPE, WordPiece and Unigram are supported.");
        }
        foreach (string mark in new[] { "continuing_subword_prefix", "end_of_word_suffix" }) {
            if (Optional(model, mark) is { ValueKind: JsonValueKind.String } value && value.GetString() is not "") {
                throw new FormatException($"It marks parts of words ({mark}), which is not supported.");
            }
        }
        if (Optional(model, "byte_fallback").ValueKind is JsonValueKind.True) {
            // Without this step, tokens would start with a real space, and the cutting below would matter.
            JsonElement last = prepares is "Sequence" ? normalizer.GetProperty("normalizers").EnumerateArray().LastOrDefault() : normalizer;
            if (TypeOf(last) is not "Replace" || Optional(last.GetProperty("pattern"), "String").GetString() is not " " || last.GetProperty("content").GetString() is not Space) {
                throw new FormatException("It does not write spaces as '▁', which is not supported for this kind.");
            }
            // By now the text has no spaces left, so cutting at spaces changes nothing.
            return cuts is "" || cuts is "Split" && cutter.GetProperty("pattern").TryGetProperty("String", out JsonElement pattern) && pattern.GetString() is " " ? Kind.Characters
                : throw new FormatException("It cuts text in a way that is not supported.");
        }
        return Kind.Bytes;
    }

    /// <summary>Reads which tokens stand around a single text.</summary>
    private static (int[] Start, int[] End) ReadAround(JsonElement step) {
        List<int> start = [], end = [];
        switch (TypeOf(step)) {
            case "Sequence":
                foreach (JsonElement part in step.GetProperty("processors").EnumerateArray()) {
                    (int[] first, int[] last) = ReadAround(part);
                    start.InsertRange(0, first);
                    end.AddRange(last);
                }
                break;
            case "BertProcessing" or "RobertaProcessing":
                start.Add(step.GetProperty("cls")[1].GetInt32());
                end.Add(step.GetProperty("sep")[1].GetInt32());
                break;
            case "TemplateProcessing":
                bool isAfter = false;
                foreach (JsonElement part in step.GetProperty("single").EnumerateArray()) {
                    if (part.TryGetProperty("SpecialToken", out JsonElement token)) {
                        IEnumerable<int> own = step.GetProperty("special_tokens").GetProperty(token.GetProperty("id").GetString()!).GetProperty("ids").EnumerateArray().Select(id => id.GetInt32());
                        (isAfter ? end : start).AddRange(own);
                    } else {
                        isAfter = true;
                    }
                }
                break;
        }
        return ([.. start], [.. end]);
    }

    /// <summary>Reads how two texts are joined, or null if the file does not say it.</summary>
    private static PairPart[]? ReadPair(JsonElement step) {
        switch (TypeOf(step)) {
            case "Sequence":
                return step.GetProperty("processors").EnumerateArray().Select(ReadPair).FirstOrDefault(rule => rule is not null);
            case "BertProcessing" or "RobertaProcessing":
                PairPart start = new([step.GetProperty("cls")[1].GetInt32()], null, 0);
                int[] end = [step.GetProperty("sep")[1].GetInt32()];
                return TypeOf(step) is "BertProcessing" ? [start, new([], 0, 0), new(end, null, 0), new([], 1, 1), new(end, null, 1)] : [start, new([], 0, 0), new([.. end, .. end], null, 0), new([], 1, 0), new(end, null, 0)];
            case "TemplateProcessing" when Optional(step, "pair").ValueKind is JsonValueKind.Array:
                PairPart[] rule = [.. step.GetProperty("pair").EnumerateArray().Select(part => part.TryGetProperty("SpecialToken", out JsonElement token)
                    ? new PairPart([.. step.GetProperty("special_tokens").GetProperty(token.GetProperty("id").GetString()!).GetProperty("ids").EnumerateArray().Select(id => id.GetInt32())], null, token.GetProperty("type_id").GetInt32())
                    : new PairPart([], part.GetProperty("Sequence").GetProperty("id").GetString() is "A" ? 0 : 1, part.GetProperty("Sequence").GetProperty("type_id").GetInt32()))];
                return rule.Count(part => part.Text is 0) is 1 && rule.Count(part => part.Text is 1) is 1 ? rule : null;
            default:
                return null;
        }
    }

    /// <summary>One piece of two joined texts: fixed tokens, or one of the texts.</summary>
    /// <param name="Tokens">Fixed tokens. Empty for a text.</param>
    /// <param name="Text">0 for the first text, 1 for the second, or null for fixed tokens.</param>
    /// <param name="Segment">Kind of text that the model is told.</param>
    private sealed record PairPart(int[] Tokens, int? Text, int Segment);

    private static string TypeOf(JsonElement element) => element.ValueKind is JsonValueKind.Object ? element.GetProperty("type").GetString() ?? "" : "";

    /// <summary>Reads how to cut text for Unigram: at spaces, which become the first letter of the next piece.</summary>
    private void AddSpaceCutters(JsonElement cutter) {
        foreach (JsonElement step in TypeOf(cutter) is "Sequence" ? [.. cutter.GetProperty("pretokenizers").EnumerateArray()] : new[] { cutter }) {
            switch (TypeOf(step)) {
                case "WhitespaceSplit":
                    cutters.Add((text, _) => text.Split((char[]?) null, StringSplitOptions.RemoveEmptyEntries));
                    break;
                case "Metaspace" when step.GetProperty("replacement").GetString() is Space:
                    string scheme = (Optional(step, "prepend_scheme") is { ValueKind: JsonValueKind.String } own ? own.GetString() : null) ?? (Optional(step, "add_prefix_space").ValueKind is JsonValueKind.False ? "never" : "always");
                    bool splits = Optional(step, "split").ValueKind is not JsonValueKind.False;
                    AddsSpace |= scheme is not "never";
                    cutters.Add((text, isFirst) => {
                        text = text.Replace(" ", Space);
                        if ((scheme is "always" || scheme is "first" && isFirst) && !text.StartsWith(Space, StringComparison.Ordinal)) {
                            text = Space + text;
                        }
                        return splits ? BeforeSpaces().Split(text).Where(part => part.Length > 0) : [text];
                    });
                    break;
                default:
                    throw new FormatException($"It cuts text with '{TypeOf(step)}', which is not supported.");
            }
        }
    }

    [GeneratedRegex("(?=▁)")]
    private static partial Regex BeforeSpaces();

    /// <summary>Reads how to cut text into pieces before pairs are joined. The last step must write bytes as letters.</summary>
    private void AddCutters(JsonElement cutter) {
        JsonElement[] steps = TypeOf(cutter) is "Sequence" ? [.. cutter.GetProperty("pretokenizers").EnumerateArray()] : [cutter];
        if (TypeOf(steps[^1]) is not "ByteLevel" || steps[..^1].Any(step => TypeOf(step) is "ByteLevel")) {
            throw new FormatException("It does not write text as bytes, so it follows other rules.");
        }
        foreach (JsonElement step in steps) {
            switch (TypeOf(step)) {
                case "Digits":
                    cutters.Add(CutAt(Optional(step, "individual_digits").ValueKind is JsonValueKind.True ? @"\p{N}" : @"\p{N}+"));
                    break;
                // Both ways cut at every match. "Removed" with "invert" also drops what lies between the matches.
                case "Split" when (Optional(step, "behavior").GetString(), Optional(step, "invert").ValueKind is JsonValueKind.True) is ("Isolated", false) or ("Removed", true):
                    JsonElement pattern = step.GetProperty("pattern");
                    cutters.Add(CutAt(pattern.TryGetProperty("Regex", out JsonElement regex) ? regex.GetString()! : Regex.Escape(pattern.GetProperty("String").GetString()!), dropsRest: Optional(step, "invert").ValueKind is JsonValueKind.True));
                    break;
                case "ByteLevel":
                    if (Optional(step, "add_prefix_space").ValueKind is JsonValueKind.True) {
                        cutters.Insert(0, (piece, _) => [piece.StartsWith(' ') ? piece : " " + piece]);
                    }
                    if (Optional(step, "use_regex").ValueKind is not JsonValueKind.False) {
                        cutters.Add(CutAt(@"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"));
                    }
                    break;
                default:
                    throw new FormatException($"It cuts text with '{TypeOf(step)}', which is not supported.");
            }
        }
    }

    /// <summary>Makes every match a piece of its own, and everything between two matches too, or drops it.</summary>
    private static Func<string, bool, IEnumerable<string>> CutAt(string pattern, bool dropsRest = false) {
        Regex regex;
        try {
            regex = new Regex(pattern, RegexOptions.CultureInvariant | RegexOptions.Compiled);
        } catch (ArgumentException error) {
            throw new FormatException($"Its rule for cutting text is not understood: {error.Message}");
        }
        return Cut;

        IEnumerable<string> Cut(string text, bool isFirst) {
            int start = 0;
            foreach (Match match in regex.Matches(text)) {
                if (match.Length is 0) {
                    continue;
                }
                if (match.Index > start && !dropsRest) {
                    yield return text[start..match.Index];
                }
                yield return match.Value;
                start = match.Index + match.Length;
            }
            if (start < text.Length && !dropsRest) {
                yield return text[start..];
            }
        }
    }

    static char[] MakeByteLetters() {
        const int FirstReplacement = 256;
        char[] letters = new char[256];
        int replaced = 0;
        for (int value = 0; value < letters.Length; value++) {
            bool isVisible = value is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE and <= 0xFF;
            letters[value] = (char) (isVisible ? value : FirstReplacement + replaced++);
        }
        return letters;
    }
}
