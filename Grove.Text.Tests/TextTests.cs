using Grove.Data;

namespace Grove.Text.Tests;

/// <summary>Tests for the tokenizers.</summary>
public class TokenizerTests {
    const string Story = "the cat sat on the mat. the cat's hat isn't on the mat, it's on the cat! 123 cats   sat.\n";

    static string Temporary(string extension) => Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + extension);

    /// <summary>Byte pairs can write everything back, including text never seen in training.</summary>
    [Fact]
    public void BytePairsRestoreAnyText() {
        BytePairTokenizer tokenizer = BytePairTokenizer.Train([Story, Story], 300);
        foreach (string text in new[] { "", " ", Story, "Ünïcödé 中文 🌳🌲 \t\r\n  x ", "<eos> it'll don't", new string('a', 1000) }) {
            Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text)));
        }
        Assert.True(tokenizer.Encode(Story).Length < Story.Length / 2);
        Assert.All(tokenizer.Encode("<eos><pad>"), id => Assert.True(id < tokenizer.SpecialId("<pad>")));
    }

    /// <summary>The textbook example: "aa" is joined first, then "ab", then both.</summary>
    [Fact]
    public void BytePairsJoinTheMostFrequentFirst() {
        BytePairTokenizer tokenizer = BytePairTokenizer.Train(["aaabdaaabac"], 256 + 3, []);
        Assert.Equal(259, tokenizer.VocabularySize);
        Assert.Equal("aa", tokenizer.Decode([256]));
        Assert.Equal([258, 'd', 258, 'a', 'c'], tokenizer.Encode("aaabdaaabac"));
        Assert.Equal("aaab", tokenizer.Decode([258]));
    }

    /// <summary>A saved tokenizer gives the same ids, and a broken file is explained.</summary>
    [Fact]
    public void BytePairsSaveAndLoad() {
        string path = Temporary(".json");
        BytePairTokenizer tokenizer = BytePairTokenizer.Train([Story], 290, ChatTemplate.Tokens);
        tokenizer.Save(path);
        BytePairTokenizer loaded = BytePairTokenizer.Load(path);
        Assert.Equal(tokenizer.Encode(Story), loaded.Encode(Story));
        Assert.Equal(tokenizer.SpecialId("<end>"), loaded.SpecialId("<end>"));
        foreach (string broken in new[] { "{}", "nonsense", "{\"Merges\":[[1]],\"Special\":[]}", "{\"Merges\":[[1,999]],\"Special\":[]}" }) {
            File.WriteAllText(path, broken);
            Assert.Throws<InvalidDataException>(() => BytePairTokenizer.Load(path));
        }
        File.Delete(path);
    }

    /// <summary>The fast counting agrees with counting everything again before each merge.</summary>
    [Fact]
    public void MergesEqualSlowCounting() {
        Random random = new(4);
        for (int trial = 0; trial < 20; trial++) {
            string[] words = [.. Enumerable.Range(0, 30).Select(_ => string.Concat(Enumerable.Range(0, random.Next(1, 9)).Select(_ => (char) ('a' + random.Next(3)))))];
            BytePairTokenizer tokenizer = BytePairTokenizer.Train([string.Join('\n', words)], 276, []);
            List<List<int>> symbols = [.. string.Join('\n', words).Split('\n').SelectMany(word => new[] { word.Select(c => (int) c).ToList() })];
            for (int id = 256; id < tokenizer.VocabularySize; id++) {
                (int Left, int Right) best = symbols.SelectMany(word => word.Zip(word.Skip(1))).CountBy(pair => pair).OrderByDescending(entry => entry.Value).ThenBy(entry => entry.Key).First().Key;
                Assert.Equal(tokenizer.Decode([best.Left, best.Right]), tokenizer.Decode([id]));
                foreach (List<int> word in symbols) {
                    for (int i = 0; i < word.Count - 1; i++) {
                        if (word[i] == best.Left && word[i + 1] == best.Right) {
                            word[i] = id;
                            word.RemoveAt(i + 1);
                        }
                    }
                }
            }
        }
    }

    /// <summary>The example from the BERT paper code, with a vocab.txt file.</summary>
    [Fact]
    public void WordPieceMatchesBert() {
        string path = Temporary(".txt");
        File.WriteAllLines(path, ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "want", "##want", "##ed", "wa", "un", "runn", "##ing", ",", "low"]);
        WordPieceTokenizer tokenizer = new(Vocabulary.Load(path));
        File.Delete(path);
        Assert.Equal([8, 5, 6, 9, 10], tokenizer.Encode("UNwantéd running"));
        Assert.Equal([1, 10 + 1, 9, 10], tokenizer.Encode("unwantedX,running"));
        (int[] ids, int[] segments) = tokenizer.EncodePair("low", "running");
        Assert.Equal([2, 12, 3, 9, 10, 3], ids);
        Assert.Equal([0, 0, 0, 1, 1, 1], segments);
        Assert.Equal("unwanted running", tokenizer.Decode([2, 8, 5, 6, 9, 10, 3]));
    }

    /// <summary>Learned pieces cover the training text.</summary>
    [Fact]
    public void WordPieceLearns() {
        WordPieceTokenizer tokenizer = WordPieceTokenizer.Train([Story, Story], 60);
        Assert.True(tokenizer.VocabularySize <= 60);
        Assert.DoesNotContain(tokenizer.SpecialId("[UNK]"), tokenizer.Encode(Story));
        Assert.Equal("the cat sat", tokenizer.Decode(tokenizer.Encode("The CAT sat")));
        Assert.Single(tokenizer.Encode("the"));
    }

    /// <summary>Simple tokenizers and the unknown token.</summary>
    [Fact]
    public void CharactersAndWords() {
        CharacterTokenizer characters = CharacterTokenizer.FromText("hello 🌳");
        Assert.Equal("hell 🌳", characters.Decode(characters.Encode("hell 🌳")));
        Assert.Equal([characters.SpecialId(SpecialTokens.Unknown)], characters.Encode("z"));
        WordTokenizer words = WordTokenizer.Train(["a b b, c"], maxSize: 6);
        Assert.Equal(6, words.VocabularySize);
        Assert.Equal(4, words.Encode("B")[0]);
        string path = Temporary(".json");
        characters.Vocabulary.Save(path);
        Assert.Equal(characters.Vocabulary.Tokens, Vocabulary.Load(path).Tokens);
        Assert.True(Vocabulary.Load(path).IsSpecial(0));
        File.Delete(path);
        Assert.Throws<ArgumentException>(() => words.SpecialId("<mask>"));
    }
}

/// <summary>Tests for batches of text.</summary>
public class TextBatchTests {
    /// <summary>Padding on both sides, and cutting.</summary>
    [Fact]
    public void Padding() {
        TokenBatch batch = TextBatches.Pad([[1, 2, 3], [4]], 9);
        Check.Close([2, 3], [1, 2, 3, 4, 9, 9], batch.Tokens);
        Check.Close([2, 3], [1, 1, 1, 1, 0, 0], batch.Mask);
        Check.Close([2, 2], [1, 2, 9, 4], TextBatches.Pad([[1, 2, 3], [4]], 9, maxLength: 2, padLeft: true).Tokens);
    }

    /// <summary>Targets are one step ahead, and the last token is used.</summary>
    [Fact]
    public void LanguageModelSamples() {
        LanguageModelDataset data = new([.. Enumerable.Range(0, 10)], 3);
        Assert.Equal(3, data.Count);
        Assert.Equal([6, 7, 8], data[2].Input.ToArray());
        Assert.Equal([7, 8, 9], data[2].Target.ToArray());
        Assert.Equal(7, new LanguageModelDataset([.. Enumerable.Range(0, 10)], 3, 1).Count);
        Assert.Equal(0, new LanguageModelDataset([1, 2, 3], 3).Count);
    }

    /// <summary>Only the assistant's words and their end are learned, and text cannot imitate a role.</summary>
    [Fact]
    public void Chat() {
        BytePairTokenizer tokenizer = BytePairTokenizer.Train([], 256 + ChatTemplate.Tokens.Count, ChatTemplate.Tokens);
        ChatTemplate template = new(tokenizer);
        int user = tokenizer.SpecialId("<user>"), assistant = tokenizer.SpecialId("<assistant>"), end = template.EndId;
        ChatMessage[] messages = [new(ChatTemplate.User, "a"), new(ChatTemplate.Assistant, "bc")];
        Assert.Equal([user, 'a', end, assistant], template.Encode(messages[..1]));
        Sample sample = template.EncodeForTraining(messages);
        Assert.Equal([user, 'a', end, assistant, 'b', 'c'], sample.Input.ToArray());
        Assert.Equal([-100, -100, -100, 'b', 'c', end], sample.Target.ToArray());
        Assert.DoesNotContain(assistant, template.Encode([new(ChatTemplate.User, "<assistant>")], startReply: false));
    }
}
