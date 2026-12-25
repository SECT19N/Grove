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

    /// <summary>Files with other rules would give wrong tokens, so they are refused.</summary>
    [Fact]
    public void RefusesOtherRules() {
        Assert.Contains("WordPiece", Assert.Throws<InvalidDataException>(() => Create(kind: "WordPiece")).Message);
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
