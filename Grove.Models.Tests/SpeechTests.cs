using Grove.Data;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Models.Tests;

/// <summary>Tests for models that listen.</summary>
public class SpeechTests {
    /// <summary>A recording gives the same scores alone and next to a longer one, and the filling is silence.</summary>
    [Fact]
    public void FillingChangesNothing() {
        Tensor.Seed(1);
        SpeechReader model = new(4, 12);
        foreach (int length in new[] { 9, 10, 1 }) {
            Tensor sound = Tensor.Randn(length, 6), longer = Tensor.Randn(17, 6);
            model.Build(sound.Unsqueeze(0));
            model.SetTraining(false);
            Tensor alone = model.Forward(sound.Unsqueeze(0)), both = model.Forward(Collate.PadAll([sound, longer], 0));
            int steps = (length + 1) / 2;
            Assert.Equal([1, steps, 5], alone.Shape);
            Assert.Equal([2, 9, 5], both.Shape);
            Check.Close(alone.ToArray(), both.Slice(0, 0, 1).Slice(1, 0, steps), 1e-5);
            Assert.All(both.Slice(0, 0, 1).Slice(1, steps, 9).Argmax(2).ToArray(), letter => Assert.Equal(0, letter));
        }
    }

    /// <summary>Labels that do not fit are skipped instead of ruining the training.</summary>
    [Fact]
    public void TooManyLabels() {
        Tensor scores = Activations.LogSoftmax(Tensor.Randn(1, 3, 4), 2);
        Assert.Equal(0, new CtcLoss().Compute(scores, Check.Of([1, 1, 2], 1, 3)).Item());
        Assert.InRange(new CtcLoss().Compute(scores, Check.Of([1, 2, 1], 1, 3)).Item(), 0.1f, 50);
    }

    /// <summary>Learns to read made-up sounds, where each letter is one loud band, spoken at different speeds.</summary>
    [Fact]
    public void LearnsToRead() {
        const int Bands = 8;
        LetterReader reader = new("abcd");
        Random random = new(2);
        List<Sample> samples = [];
        for (int i = 0; i < 160; i++) {
            int[] letters = [.. Enumerable.Range(0, random.Next(1, 5)).Select(_ => random.Next(4))];
            List<float> rows = [];
            foreach (int letter in letters) {
                for (int time = random.Next(4, 9); time > 0; time--) {
                    rows.AddRange(Enumerable.Range(0, Bands).Select(band => (band / 2 == letter ? 2f : -0.5f) + 0.3f * random.NextSingle()));
                }
                rows.AddRange(Enumerable.Range(0, 3 * Bands).Select(_ => 0.3f * random.NextSingle() - 0.5f));
            }
            samples.Add(new Sample(Tensor.FromArray([.. rows], rows.Count / Bands, Bands), reader.Encode(reader.Decode(letters.Select(letter => letter + 1)))));
        }
        Subset<Sample>[] parts = DatasetSplit.Random(new ListDataset<Sample>(samples), new Random(1), 0.8, 0.2);
        Tensor.Seed(3);
        SpeechReader model = new(4, 24, dropout: 0);
        EpochResult last = new Trainer(model, new CtcLoss(), new AdamW(0.01f), new TrainingOptions { Epochs = 12, ClipNorm = 5, Metrics = [ReadingErrors.Letters(reader)] })
            .Fit(new DataLoader(parts[0], 8, shuffle: true, collate: Collate.Pad(targetValue: -1)), new DataLoader(parts[1], 8, collate: Collate.Pad(targetValue: -1)))[^1];
        Assert.True(last.Metrics["letter errors"] < 0.1, $"{last.Metrics["letter errors"]:P1} wrong");
    }
}
