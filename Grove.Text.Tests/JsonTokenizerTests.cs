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
        Assert.Contains("Lowercase", Assert.Throws<InvalidDataException>(() => CreateBytes(gpt, new { type = "Lowercase" })).Message);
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
        Sample sample = small.EncodeForTraining(messages);
        Assert.Equal("yo<|im_end|>", Show(sample.Target.ToArray().Where(id => id >= 0).Select(id => (int) id)));
    }

    /// <summary>Files with other rules would give wrong tokens, so they are refused.</summary>
    [Fact]
    public void RefusesOtherRules() {
        Assert.Contains("Unigram", Assert.Throws<InvalidDataException>(() => Create(kind: "Unigram")).Message);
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
}
