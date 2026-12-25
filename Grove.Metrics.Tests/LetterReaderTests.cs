using Grove.Nn;

namespace Grove.Metrics.Tests;

/// <summary>Tests for reading the output of speech models.</summary>
public class LetterReaderTests {
    /// <summary>Repeats count once unless there is a gap.</summary>
    [Fact]
    public void ReadsTheBestLetters() {
        LetterReader reader = new("abc");
        int[] path = [0, 1, 1, 0, 1, 2, 2, 3, 0, 0];
        Tensor scores = Tensor.FromArray([.. path.Select(value => (float) value)], path.Length).OneHot(4).Unsqueeze(0);
        Assert.Equal(["aabc"], reader.Read(scores));
        Assert.Equal([1, 2, 3], reader.Encode("abc").ToArray());
        Assert.Equal("ac", reader.Decode([1, -1, 0, 3, 9]));
        Assert.Contains("'d'", Assert.Throws<ArgumentException>(() => reader.Encode("ad")).Message);
        Assert.Throws<ArgumentException>(() => new LetterReader("aa"));
    }

    /// <summary>The careful search finds the same text as trying out every path.</summary>
    [Fact]
    public void SearchMatchesAllPaths() {
        const int Steps = 5, Choices = 3;
        LetterReader reader = new("ab");
        int better = 0;
        for (int seed = 0; seed < 30; seed++) {
            Tensor.Seed(seed);
            Tensor scores = Activations.LogSoftmax(1.5f * Tensor.Randn(1, Steps, Choices), 2);
            float[] values = scores.ToArray();
            Dictionary<string, double> chances = [];
            for (int code = 0; code < Math.Pow(Choices, Steps); code++) {
                int[] path = [.. Enumerable.Range(0, Steps).Select(step => code / (int) Math.Pow(Choices, step) % Choices)];
                string text = reader.Decode(path.Where((letter, step) => step is 0 || path[step - 1] != letter));
                chances[text] = chances.GetValueOrDefault(text) + Math.Exp(path.Select((letter, step) => (double) values[step * Choices + letter]).Sum());
            }
            string best = chances.MaxBy(entry => entry.Value).Key;
            Assert.Equal(best, reader.ReadCarefully(scores, 100)[0]);
            better += reader.Read(scores)[0] == best ? 0 : 1;
        }
        Assert.True(better > 0);                                        // otherwise the test would show nothing
    }

    /// <summary>Errors add up over all texts and batches.</summary>
    [Fact]
    public void CountsErrors() {
        LetterReader reader = new("ab ");
        Tensor scores = Check.Of([1, 3, 2, 0], 1, 4).Reshape(-1).OneHot(4).Unsqueeze(0);            // "a b"
        ReadingErrors words = ReadingErrors.Words(reader), letters = ReadingErrors.Letters(reader);
        foreach (string truth in new[] { "a a", "a b" }) {
            Tensor target = reader.Encode(truth).Pad(0, 0, 2, value: -1).Unsqueeze(0);
            words.Update(scores, target);
            letters.Update(scores, target);
        }
        Check.Close(1 / 4.0, words.Compute());
        Check.Close(1 / 6.0, letters.Compute());
        words.Reset();
        Assert.Equal(double.NaN, words.Compute());
    }
}
