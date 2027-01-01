using Grove.Data;
using System.Text.Json;

namespace Grove.Text.Tests;

/// <summary>Tests for reading tokenizer.json files.</summary>
public class JsonTokenizerTests {
    const string Characters = "▁abcdehlorstuw\n!";

    /// <summary>Writes a small file in the format of Gemma and reads it.</summary>
    static JsonTokenizer Create(bool lowerCase = false, bool bytes = true, string kind = "BPE", object? cutter = null, bool oldMerges = false) {
        (string Left, string Right)[] merges = [("l", "l"), ("h", "e"), ("he", "ll"), ("▁", "w"), ("hell", "o"), ("o", "r"), ("▁w", "or"), ("a", "a"), ("aa", "aa")];
        List<string> tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "\n\n"];
        if (bytes) {
            tokens.AddRange(Enumerable.Range(0, 256).Select(value => $"<0x{value:X2}>"));
        }
        tokens.AddRange(Characters.Select(character => character.ToString()));
        tokens.AddRange(merges.Select(pair => pair.Left + pair.Right));
        string path = Path.GetTempFileName();
        try {
            File.WriteAllText(path, JsonSerializer.Serialize(new {
                added_tokens = tokens.Take(5).Select((token, id) => new { id, content = token, special = id < 4 }),
                normalizer = new { type = "Replace", pattern = new { String = " " }, content = "▁" },
                pre_tokenizer = cutter ?? new { type = "Split", pattern = new { String = " " } },
                model = new {
                    type = kind, unk_token = "<unk>", byte_fallback = true, vocab = tokens.Index().ToDictionary(entry => entry.Item, entry => entry.Index),
                    merges = merges.Select(pair => oldMerges ? (object) $"{pair.Left} {pair.Right}" : new[] { pair.Left, pair.Right })
                }
            }));
            return JsonTokenizer.Load(path, lowerCase);
        } finally {
            File.Delete(path);
        }
    }

    static string[] Pieces(JsonTokenizer tokenizer, string text) => [.. tokenizer.Encode(text).Select(id => tokenizer.Decode([id]))];

    /// <summary>Pairs are joined by rank, whatever their place, and both ways to write merges mean the same.</summary>
    [Fact]
    public void JoinsByRank() {
        JsonTokenizer tokenizer = Create();
        Assert.Equal(["hello", " wor", "l", "d", "!"], Pieces(tokenizer, "hello world!"));
        Assert.Equal(["aaaa", "aa", "a"], Pieces(tokenizer, "aaaaaaa"));
        Assert.Equal(["h", "a", "\n\n", "\n", "b"], Pieces(tokenizer, "ha\n\n\nb"));
        Assert.Equal(tokenizer.Encode("hello world"), Create(oldMerges: true).Encode("hello world"));
        Assert.Equal(["<", "e", "o", "s", ">"], Pieces(tokenizer, "<eos>"));
        Assert.Empty(tokenizer.Encode(""));
    }

    /// <summary>Text that is not in the vocabulary survives as bytes, and long texts stay fast.</summary>
    [Fact]
    public void RestoresAnyText() {
        JsonTokenizer tokenizer = Create();
        foreach (string text in new[] { "Zoë 中文 🌳  hello\n\n", " ", string.Concat(Enumerable.Repeat("hello world ", 20000)) }) {
            Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text)));
        }
        Assert.Equal([tokenizer.SpecialId("<unk>"), tokenizer.SpecialId("<unk>")], Create(bytes: false).Encode("é"));
    }

    /// <summary>The result has the wanted length and always an end token.</summary>
    [Fact]
    public void FixedLength() {
        JsonTokenizer tokenizer = Create(lowerCase: true);
        int[] hello = tokenizer.Encode("hello");
        Assert.Equal([hello[0], 1, 0, 0], tokenizer.EncodeFixed("HELLO", 4));
        Assert.Equal([hello[0], tokenizer.Encode(" wor")[0], 1], tokenizer.EncodeFixed("hello world", 3));
        Assert.Throws<ArgumentException>(() => tokenizer.SpecialId("<mask>"));
        Assert.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode([-1]));
    }

    /// <summary>Writes a small file in the format of GPT-2, Llama 3 and Qwen and reads it.</summary>
    static JsonTokenizer CreateBytes(object cutter, object? normalizer = null, bool wholePiecesFirst = false) {
        // Visible bytes stand for themselves, and a space is written as Ġ. A line break has no token here.
        List<string> tokens = [.. Enumerable.Range(33, 94).Select(value => ((char) value).ToString()), "Ġ", "Ã", "©", "Ì", "ģ", "12", "123", "he", "ll", "hell", "hello", "Ġw", "or", "Ġhello", "<|end|>", "<tool>"];
        string[] merges = ["1 2", "12 3", "h e", "l l", "he ll", "hell o", "Ġ w", "o r"];
        return Load(new {
            added_tokens = new[] { new { id = tokens.IndexOf("<|end|>"), content = "<|end|>", special = true }, new { id = tokens.IndexOf("<tool>"), content = "<tool>", special = false } },
            normalizer, pre_tokenizer = cutter, model = new { type = "BPE", unk_token = (string?) null, byte_fallback = false, ignore_merges = wholePiecesFirst, vocab = tokens.Index().ToDictionary(entry => entry.Item, entry => entry.Index), merges }
        });
    }

    static JsonTokenizer Load(object content) {
        string path = Path.GetTempFileName();
        try {
            File.WriteAllText(path, JsonSerializer.Serialize(content));
            return JsonTokenizer.Load(path);
        } finally {
            File.Delete(path);
        }
    }

    /// <summary>Bytes are joined inside pieces, and each family of models cuts the pieces in its own way.</summary>
    [Fact]
    public void JoinsBytes() {
        object gpt = new { type = "ByteLevel", add_prefix_space = false }, plain = new { type = "ByteLevel", add_prefix_space = false, use_regex = false };
        JsonTokenizer tokenizer = CreateBytes(gpt);
        Assert.Equal(["hello", " w", "or", "l", "d", "!", " ", " w", "123"], Pieces(tokenizer, "hello world!  w123"));
        Assert.Equal(["hell", "<tool>", "o"], Pieces(tokenizer, "hell<tool>o"));
        Assert.Equal(5, tokenizer.Encode("<end>").Length);
        Assert.Equal(7, tokenizer.Encode("<|end|>").Length);                                           // text cannot imitate a special token
        Assert.True(tokenizer.HasSpecial("<|end|>") && !tokenizer.HasSpecial("<tool>"));
        Assert.Equal("é", tokenizer.Decode(tokenizer.Encode("é")));
        Assert.Equal("hihi", tokenizer.Decode(tokenizer.Encode("hi\nhi")));                            // the line break has no token

        object digits = new { type = "Sequence", pretokenizers = new[] { new { type = "Digits", individual_digits = true }, gpt } };
        Assert.Equal(["a", "1", "2", "3"], Pieces(CreateBytes(digits), "a123"));
        object split = new { type = "Sequence", pretokenizers = new[] { new { type = "Split", pattern = new { Regex = @"\p{N}{1,2}| ?[^\s\p{N}]+|\s+" }, behavior = "Isolated", invert = false }, plain } };
        Assert.Equal(["12", "3", " w", "or"], Pieces(CreateBytes(split), "123 wor"));
        Assert.Equal([" ", "hello"], Pieces(CreateBytes(plain), " hello"));
        Assert.Equal([" hello"], Pieces(CreateBytes(plain, wholePiecesFirst: true), " hello"));
        Assert.Equal(4, CreateBytes(gpt).Encode("e\u0301x").Length);
        Assert.Equal(3, CreateBytes(gpt, new { type = "NFC" }).Encode("e\u0301x").Length);             // e and its accent become one character of two bytes
        Assert.Equal(["hello"], Pieces(CreateBytes(gpt, new { type = "Lowercase" }), "HELLO"));
        Assert.Contains("Nmt", Assert.Throws<InvalidDataException>(() => CreateBytes(gpt, new { type = "Nmt" })).Message);
        object matches = new { type = "Sequence", pretokenizers = new[] { new { type = "Split", pattern = new { Regex = @"\p{N}| ?\p{L}+" }, behavior = "Removed", invert = true }, plain } };
        Assert.Equal(["1", " w", "or"], Pieces(CreateBytes(matches), "1! wor"));
        Assert.Contains("Metaspace", Assert.Throws<InvalidDataException>(() => CreateBytes(new { type = "Sequence", pretokenizers = new[] { new { type = "Metaspace" }, plain } })).Message);
    }

    /// <summary>Files of BERT give the same tokens as the word piece tokenizer of this library.</summary>
    [Fact]
    public void ReadsWordPieces() {
        string[] tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "play", "##ing", "##ed", "the", "cafe", "!", "un", "##play"];
        JsonTokenizer tokenizer = Load(new {
            added_tokens = tokens.Take(4).Select((content, id) => new { id, content, special = true }),
            normalizer = new { type = "BertNormalizer", lowercase = true, strip_accents = (bool?) null }, pre_tokenizer = new { type = "BertPreTokenizer" },
            model = new { type = "WordPiece", unk_token = "[UNK]", continuing_subword_prefix = "##", vocab = tokens.Index().ToDictionary(entry => entry.Item, entry => entry.Index) }
        });
        const string Text = "The café!played unplaying xyz";
        Assert.Equal([7, 8, 9, 4, 6, 10, 11, 5, 1], tokenizer.Encode(Text));
        Assert.Equal(new WordPieceTokenizer(new Vocabulary(tokens[4..], tokens[..4])).Encode(Text), tokenizer.Encode(Text));
        Assert.Equal([7, 8, 4, 5], tokenizer.Encode("t\u200Bhe\tcafe\u0301 PLAYİNG"));                    // letters without a width vanish, and İ becomes i
        Assert.Equal("the cafe ! played unplaying", tokenizer.Decode(tokenizer.Encode(Text)));
    }

    /// <summary>Conversations are marked as published models expect, and only the answer is learned.</summary>
    [Fact]
    public void WritesPublishedChatFormats() {
        string[] special = ["<pad>", "<|im_start|>", "<|im_end|>", "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"];
        CharacterTokenizer tokenizer = new(new Vocabulary("abcdefghijklmnopqrstuvwxyz\n".Select(letter => letter.ToString()), special));
        string Show(IEnumerable<int> ids) => string.Concat(ids.Select(id => tokenizer.Vocabulary[id]));
        ChatMessage[] messages = [new(ChatTemplate.User, "hi"), new(ChatTemplate.Assistant, "yo")];
        ChatTemplate small = new(tokenizer, ChatFormat.ChatMl("be nice")), llama = new(tokenizer, ChatFormat.Llama3);
        Assert.Throws<ArgumentException>(() => small.Encode(messages));                              // the space of "be nice" is unknown here
        small = new(tokenizer, ChatFormat.ChatMl("nice"));
        Assert.Equal("<|im_start|>system\nnice<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", Show(small.Encode(messages[..1])));
        Assert.StartsWith("<|im_start|>system\nx<", Show(small.Encode([new(ChatTemplate.System, "x"), .. messages])));
        Assert.Equal("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", Show(llama.Encode(messages[..1])));

        CharacterTokenizer letters = new(new Vocabulary("abcdefghijklmnopqrstuvwxyz \n".Select(letter => letter.ToString()), ["<pad>", "<s>", "</s>", "[INST]", "[/INST]"]));
        ChatTemplate mistral = new(letters, ChatFormat.Mistral);
        string Written(IEnumerable<int> ids) => string.Concat(ids.Select(id => letters.Vocabulary[id]));
        ChatMessage[] longer = [new(ChatTemplate.System, "be nice"), .. messages, new(ChatTemplate.User, "ok")];
        Assert.Equal("<s>[INST] hi[/INST] yo</s>[INST] be nice\n\nok[/INST]", Written(mistral.Encode(longer)));
        Sample learned = mistral.EncodeForTraining([.. longer, new(ChatTemplate.Assistant, " fine ")]);
        Assert.Equal(" yo</s> fine</s>", Written(learned.Target.ToArray().Where(id => id >= 0).Select(id => (int) id)));

        Sample sample = small.EncodeForTraining(messages);
        Assert.Equal("yo<|im_end|>", Show(sample.Target.ToArray().Where(id => id >= 0).Select(id => (int) id)));
    }

    /// <summary>Files with other rules would give wrong tokens, so they are refused.</summary>
    [Fact]
    public void RefusesOtherRules() {
        Assert.Contains("WordLevel", Assert.Throws<InvalidDataException>(() => Create(kind: "WordLevel")).Message);
        Assert.Contains("BERT", Assert.Throws<InvalidDataException>(() => Create(kind: "WordPiece")).Message);
        Assert.Contains("cuts text", Assert.Throws<InvalidDataException>(() => Create(cutter: new { type = "ByteLevel" })).Message);
        string path = Path.GetTempFileName();
        try {
            File.WriteAllText(path, "{\"model\": 3}");
            Assert.Throws<InvalidDataException>(() => JsonTokenizer.Load(path));
        } finally {
            File.Delete(path);
        }
    }

    /// <summary>A tokenizer with scores. "ab" and "c" together are better than "a" and "bc".</summary>
    static JsonTokenizer CreateUnigram(object? normalizer = null, object? cutter = null) => Load(new {
        added_tokens = new[] { new { id = 0, content = "<unk>", special = true } }, normalizer, pre_tokenizer = cutter ?? new { type = "Metaspace", replacement = "▁", add_prefix_space = true },
        model = new { type = "Unigram", unk_id = 0, vocab = new object[][] { ["<unk>", 0.0], ["▁", -3.0], ["a", -4.0], ["b", -4.0], ["c", -4.0], ["ab", -2.0], ["bc", -3.0], ["▁a", -3.5], ["é", -5.0], ["e", -5.0] } }
    });

    /// <summary>The best sum of scores wins, letters without a piece become one unknown token, and each word starts with a mark for the space.</summary>
    [Fact]
    public void ReadsUnigram() {
        JsonTokenizer tokenizer = CreateUnigram();
        Assert.Equal([7, 6], tokenizer.Encode("abc"));                                                 // "▁a" and "bc" give -6.5, but "▁", "ab" and "c" -9
        Assert.Equal([1, 5, 1, 4], tokenizer.Encode("ab c"));                                          // here "▁" and "ab" are best with -5
        Assert.Equal([1, 0, 7, 0], tokenizer.Encode("你好🙂 a你"));
        Assert.Equal([1, 1, 5], tokenizer.Encode("  ab"));                                             // the first space already is the mark
        Assert.Empty(tokenizer.Encode(""));
        Assert.True(tokenizer.AddsSpace);
        Assert.Equal("ab c", tokenizer.Decode(tokenizer.Encode("ab c")));
        Assert.Equal(" ab c", tokenizer.DecodePiece(tokenizer.Encode("ab c")));
        object words = new { type = "Sequence", pretokenizers = new object[] { new { type = "WhitespaceSplit" }, new { type = "Metaspace", replacement = "▁", prepend_scheme = "always" } } };
        Assert.Equal([1, 5, 1, 4], CreateUnigram(cutter: words).Encode(" ab \n  c "));
        Assert.Equal([5, 1, 4], CreateUnigram(cutter: new { type = "Metaspace", replacement = "▁", prepend_scheme = "never" }).Encode("ab c"));
        Assert.Contains("Whitespace", Assert.Throws<InvalidDataException>(() => CreateUnigram(cutter: new { type = "Whitespace" })).Message);
    }

    /// <summary>Text is prepared as the file says, step by step. A table of letters is a search tree, here with "A" to "b" and "é" to "e".</summary>
    [Fact]
    public void PreparesText() {
        const uint Ends = 1 << 8, Value = 1u << 31;
        uint[] tree = new uint[200];
        tree[0] = 1 << 10;                                                                             // the first byte leads to place 1 ^ byte
        tree[1 ^ 'A'] = 'A' | Ends | 2 << 10;
        tree[1 ^ 'A' ^ 2] = Value | 0;
        tree[1 ^ 0xC3] = 0xC3 | 4 << 10;
        tree[1 ^ 0xC3 ^ 4 ^ 0xA9] = 0xA9 | Ends | 2 << 10;
        tree[1 ^ 0xC3 ^ 4 ^ 0xA9 ^ 2] = Value | 2;
        byte[] table = [.. BitConverter.GetBytes(4 * tree.Length), .. tree.SelectMany(BitConverter.GetBytes), .. "b\0e\0"u8];
        JsonTokenizer tokenizer = CreateUnigram(new { type = "Precompiled", precompiled_charsmap = Convert.ToBase64String(table) });
        Assert.Equal(tokenizer.Encode("abe c"), tokenizer.Encode("aAé c"));
        Assert.Throws<InvalidDataException>(() => CreateUnigram(new { type = "Precompiled", precompiled_charsmap = Convert.ToBase64String(table[..90]) }));

        object steps = new { type = "Sequence", normalizers = new object[] { new { type = "NFKD" }, new { type = "StripAccents" }, new { type = "Lowercase" }, new { type = "Replace", pattern = new { Regex = " {2,}" }, content = " " }, new { type = "Strip", strip_left = true, strip_right = true } } };
        Assert.Equal(tokenizer.Encode("abe c"), CreateUnigram(steps).Encode("  ＡBÉ    c "));
    }

    /// <summary>Phi-3 and TinyLlama join characters too, but put a space in front of each text. Decoding takes it away again.</summary>
    [Fact]
    public void PutsSpaceInFront() {
        string[] tokens = ["<unk>", "▁", "h", "i", "▁h", "hi", "▁hi", .. Enumerable.Range(0, 256).Select(value => $"<0x{value:X2}>")];
        JsonTokenizer tokenizer = Load(new {
            added_tokens = new[] { new { id = 0, content = "<unk>", special = true } },
            normalizer = new { type = "Sequence", normalizers = new object[] { new { type = "Prepend", prepend = "▁" }, new { type = "Replace", pattern = new { String = " " }, content = "▁" } } },
            model = new { type = "BPE", unk_token = "<unk>", byte_fallback = true, vocab = tokens.Index().ToDictionary(entry => entry.Item, entry => entry.Index), merges = new[] { "▁ h", "▁h i", "h i" } }
        });
        Assert.Equal([6, 6], tokenizer.Encode("hi hi"));
        Assert.Equal([1, 6], tokenizer.Encode(" hi"));
        Assert.Empty(tokenizer.Encode(""));
        Assert.Equal("hi é", tokenizer.Decode(tokenizer.Encode("hi é")));
    }

    /// <summary>Newer files write spaces as "▁" while cutting, as that of Mistral. Unlike older ones, they put no second space in front.</summary>
    [Fact]
    public void WritesSpacesWhileCutting() {
        string[] tokens = ["<unk>", "▁", "h", "i", "▁h", "hi", "▁hi", .. Enumerable.Range(0, 256).Select(value => $"<0x{value:X2}>"), "<tool>"];
        JsonTokenizer Create(string scheme, bool split, object? normalizer = null) => Load(new {
            added_tokens = new[] { new { id = 0, content = "<unk>", special = true }, new { id = tokens.Length - 1, content = "<tool>", special = false } }, normalizer,
            pre_tokenizer = new { type = "Metaspace", replacement = "▁", prepend_scheme = scheme, split },
            model = new { type = "BPE", unk_token = "<unk>", byte_fallback = true, vocab = tokens.Index().ToDictionary(entry => entry.Item, entry => entry.Index), merges = new[] { "▁ h", "▁h i", "h i" } }
        });
        JsonTokenizer tokenizer = Create("first", false);
        Assert.Equal([6, 6], tokenizer.Encode("hi hi"));
        Assert.Equal([6], tokenizer.Encode(" hi"));
        Assert.Equal([6, tokens.Length - 1, 5], tokenizer.Encode("hi<tool>hi"));
        Assert.Empty(tokenizer.Encode(""));
        Assert.Equal("hi é", tokenizer.Decode(tokenizer.Encode("hi é")));
        Assert.Equal([6, tokens.Length - 1, 6], Create("always", true).Encode("hi<tool>hi"));
        Assert.Equal([5, 6], Create("never", false).Encode("hi hi"));
        Assert.Contains("spaces", Assert.Throws<InvalidDataException>(() => Create("first", false, new { type = "NFC" })).Message);
    }

    /// <summary>GGUF files with "▁" for spaces have scores instead of merges. The best score goes first, and added tokens stand in them with real spaces.</summary>
    [Fact]
    public void ReadsScoresOfGguf() {
        // Token, score and kind: 1 normal, 2 unknown, 3 special, 4 added, 6 a byte
        (string Token, float Score, int Kind)[] tokens = [("<unk>", 0, 2), ("<s>", 0, 3), ("</s>", 0, 3), .. Enumerable.Range(0, 256).Select(value => ($"<0x{value:X2}>", 0f, 6)),
            ("ab", -1, 1), ("▁a", -2, 1), ("bc", -3, 1), ("  ", -1000, 4), ("   ", -1000, 4), ("a", -9, 1), ("b", -9, 1), ("c", -9, 1), ("▁", -9, 1), ("é", -9, 1), ("<go>", -1000, 4)];
        Dictionary<string, object> file = new() {
            ["tokenizer.ggml.model"] = "llama", ["tokenizer.ggml.pre"] = "default", ["tokenizer.ggml.tokens"] = tokens.Select(token => (object) token.Token).ToArray(), ["tokenizer.ggml.scores"] = tokens.Select(token => (object) token.Score).ToArray(),
            ["tokenizer.ggml.token_type"] = tokens.Select(token => (object) token.Kind).ToArray(), ["tokenizer.ggml.bos_token_id"] = 1u, ["tokenizer.ggml.eos_token_id"] = 2u, ["tokenizer.ggml.add_space_prefix"] = false
        };
        JsonTokenizer tokenizer = JsonTokenizer.FromGguf(file);
        Assert.Equal(["ab", "c"], Pieces(tokenizer, "abc"));                        // "ab" is better than "bc"
        Assert.Equal([" ", "ab"], Pieces(tokenizer, " ab"));                        // and better than "▁a"
        Assert.Equal([" a", "c"], Pieces(tokenizer, " ac"));
        Assert.Equal(["   ", " a", "é"], Pieces(tokenizer, "    aé"));              // three spaces at once, not two and two
        Assert.Equal(["a", "<go>", "b"], Pieces(tokenizer, "a<go>b"));
        Assert.Equal("a 🌳  ñ", tokenizer.Decode(tokenizer.Encode("a 🌳  ñ")));
        Assert.Equal((1, 0), (tokenizer.StartIds.Single(), tokenizer.EndIds.Count));
        Assert.False(tokenizer.AddsSpace);

        file.Remove("tokenizer.ggml.add_space_prefix");
        (file["tokenizer.ggml.add_bos_token"], file["tokenizer.ggml.add_eos_token"]) = (false, true);
        JsonTokenizer other = JsonTokenizer.FromGguf(file);
        Assert.Equal([" ", "ab"], other.Encode("ab").Select(id => other.DecodePiece([id])));
        Assert.Equal("ab", other.Decode(other.Encode("ab")));
        Assert.Equal((0, 2), (other.StartIds.Count, other.EndIds.Single()));

        // Some files mark the token for unknown text as a special one, and name it in a setting.
        (file["tokenizer.ggml.token_type"], file["tokenizer.ggml.unknown_token_id"]) = (tokens.Select(token => (object) (token.Kind is 2 ? 3 : token.Kind)).ToArray(), 0u);
        Assert.Equal(other.Encode("ab c é"), JsonTokenizer.FromGguf(file).Encode("ab c é"));

        file["tokenizer.ggml.model"] = "bert";
        Assert.Contains("'bert'", Assert.Throws<NotSupportedException>(() => JsonTokenizer.FromGguf(file)).Message);
        (file["tokenizer.ggml.model"], file["tokenizer.ggml.scores"]) = ("llama", new object[] { 1f });
        Assert.Contains("scores", Assert.Throws<InvalidDataException>(() => JsonTokenizer.FromGguf(file)).Message);
    }

    /// <summary>Granite files name the rules "refact". Its tokenizer keeps a space together with a sign such as "①", which counts as a digit, but the rules "smollm" cut there.</summary>
    [Fact]
    public void KeepsDigitsTogetherAsPublished() {
        // The bytes of " ①" as this kind of tokenizer writes them
        string[] tokens = ["Ġ", "â", "ĳ", "ł", "Ġâ"];
        Dictionary<string, object> file = new() {
            ["tokenizer.ggml.model"] = "gpt2", ["tokenizer.ggml.pre"] = "refact", ["tokenizer.ggml.tokens"] = tokens, ["tokenizer.ggml.token_type"] = tokens.Select(_ => (object) 1).ToArray(), ["tokenizer.ggml.merges"] = new object[] { "Ġ â" }
        };
        Assert.Equal([4, 2, 3], JsonTokenizer.FromGguf(file).Encode(" ①"));
        file["tokenizer.ggml.pre"] = "smollm";
        Assert.Equal([0, 1, 2, 3], JsonTokenizer.FromGguf(file).Encode(" ①"));
    }

    /// <summary>The rules "gpt-4o" also cut before a capital letter inside a word, and those of OLMo are the ones of GPT-2 with joined accents.</summary>
    [Fact]
    public void KnowsTheRulesOfPhi4AndOlmo() {
        string[] tokens = ["a", "B", "aB", "Ã", "©", "Ã©"];
        Dictionary<string, object> file = new() {
            ["tokenizer.ggml.model"] = "gpt2", ["tokenizer.ggml.pre"] = "gpt-4o", ["tokenizer.ggml.tokens"] = tokens, ["tokenizer.ggml.token_type"] = tokens.Select(_ => (object) 1).ToArray(), ["tokenizer.ggml.merges"] = new object[] { "a B", "Ã ©" }
        };
        Assert.Equal([0, 1], JsonTokenizer.FromGguf(file).Encode("aB"));
        file["tokenizer.ggml.pre"] = "olmo";
        Assert.Equal([2, 5], JsonTokenizer.FromGguf(file).Encode("aB\u00e9"));
        file["tokenizer.ggml.tokens"] = tokens = ["e", "Ì", "ģ", "Ã", "©", "Ã©"];
        file["tokenizer.ggml.merges"] = new object[] { "Ã ©" };
        Assert.Equal([5], JsonTokenizer.FromGguf(file).Encode("e\u0301"));
    }

    /// <summary>The tokens around a text are read from all three ways to write them down.</summary>
    [Fact]
    public void KnowsTokensAroundText() {
        static JsonTokenizer With(object? around) => Load(new {
            added_tokens = new[] { new { id = 0, content = "<s>", special = true }, new { id = 1, content = "</s>", special = true } }, pre_tokenizer = new { type = "ByteLevel" }, post_processor = around,
            model = new { type = "BPE", vocab = new Dictionary<string, int> { ["a"] = 2 }, merges = Array.Empty<string>() }
        });
        object old = new { type = "RobertaProcessing", sep = new object[] { "</s>", 1 }, cls = new object[] { "<s>", 0 } };
        object start = new { SpecialToken = new { id = "<s>", type_id = 0 } }, text = new { Sequence = new { id = "A", type_id = 0 } };
        object template = new { type = "TemplateProcessing", single = new[] { start, text }, special_tokens = new Dictionary<string, object> { ["<s>"] = new { ids = new[] { 0 } } } };
        Assert.Equal("0 / 1", Around(With(old)));
        Assert.Equal("0 / ", Around(With(new { type = "Sequence", processors = new[] { new { type = "ByteLevel" }, template } })));
        Assert.Equal(" / ", Around(With(null)));

        static string Around(JsonTokenizer tokenizer) => $"{string.Join(',', tokenizer.StartIds)} / {string.Join(',', tokenizer.EndIds)}";
    }

    /// <summary>Two texts are joined as the file says. If they are too long, the longer one loses its end first.</summary>
    [Fact]
    public void JoinsTwoTexts() {
        static JsonTokenizer With(object? around) => Load(new {
            added_tokens = new[] { new { id = 0, content = "<s>", special = true }, new { id = 1, content = "</s>", special = true } }, pre_tokenizer = new { type = "ByteLevel", add_prefix_space = false }, post_processor = around,
            model = new { type = "BPE", vocab = new Dictionary<string, int> { ["a"] = 2, ["b"] = 3, ["c"] = 4 }, merges = Array.Empty<string>() }
        });
        object[] end = ["</s>", 1], start = ["<s>", 0];
        JsonTokenizer roberta = With(new { type = "RobertaProcessing", sep = end, cls = start }), bert = With(new { type = "BertProcessing", sep = end, cls = start });
        Assert.Equal("0 2 3 1 1 4 1 / 0 0 0 0 0 0 0", Joined(roberta, "ab", "c"));
        Assert.Equal("0 2 3 1 4 1 / 0 0 0 0 1 1", Joined(bert, "ab", "c"));
        static object Token(string id, int kind) => new { SpecialToken = new { id, type_id = kind } };
        static object Text(string id, int kind) => new { Sequence = new { id, type_id = kind } };
        object template = new { type = "TemplateProcessing", single = new[] { Text("A", 0) }, pair = new[] { Text("A", 0), Token("</s>", 0), Text("B", 1) }, special_tokens = new Dictionary<string, object> { ["</s>"] = new { ids = new[] { 1 } } } };
        JsonTokenizer other = With(new { type = "Sequence", processors = new[] { new { type = "ByteLevel" }, template } });
        Assert.Equal("2 3 1 4 / 0 0 0 1", Joined(other, "ab", "c"));

        Assert.Equal("2 3 2 1 4 4 4 / 0 0 0 0 1 1 1", Joined(other, "aba", "ccc", 7));
        Assert.Equal("2 3 1 4 4 4 / 0 0 0 1 1 1", Joined(other, "ab", "ccccc", 6));
        Assert.Equal("2 3 1 4 4 4 / 0 0 0 1 1 1", Joined(other, "abab", "cccccc", 6));
        Assert.Equal("2 3 2 1 4 / 0 0 0 0 1", Joined(other, "abab", "c", 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => other.EncodePair("a", "b", 2));

        JsonTokenizer none = With(null);
        Assert.True(bert.CanPair && !none.CanPair);
        Assert.Throws<NotSupportedException>(() => none.EncodePair("a", "b"));

        static string Joined(JsonTokenizer tokenizer, string first, string second, int? maxLength = null) {
            (int[] tokens, int[] segments) = tokenizer.EncodePair(first, second, maxLength);
            return $"{string.Join(' ', tokens)} / {string.Join(' ', segments)}";
        }
    }
}
