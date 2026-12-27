using Grove.Core;
using Grove.Nn;

namespace Grove.Models;

/// <summary>Turns speech into letters. Convolutions look at short sounds, and two recurrent layers read the whole recording from both ends.</summary>
/// <remarks>
/// <para>Use it to train your own small speech recognition for a few words. For normal speech, use <c>SpeechToText</c>.</para>
/// <para>Input is [batch, times, bands], as LogMel(..., TimeFirst: true) and Collate.Pad make it. Train it with <see cref="CtcLoss"/>, which needs no information about when each letter is spoken, and read the output with LetterReader.
/// Rows of zeros at the end of a recording count as filling, so a recording gives the same letters alone and in a batch with longer ones. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</para>
/// </remarks>
public sealed class SpeechReader : Module {
    /// <summary>Logarithm of a chance that is practically 0.</summary>
    const float Never = -30;

    private readonly int letterCount;
    private readonly int units;
    private readonly float dropout;
    private readonly Conv2D first;
    private readonly Conv2D second;
    private readonly Sequential narrow;
    private readonly Gru forward;
    private readonly Gru backward;
    private readonly Sequential letters;

    /// <summary>Creates the network.</summary>
    /// <param name="letterCount">Number of letters, without the "no letter".</param>
    /// <param name="units">Size of the recurrent layers.</param>
    /// <param name="dropout">Chance of dropping each value between the parts.</param>
    public SpeechReader(int letterCount, int units = 128, float dropout = 0.2f) {
        const int Filters = 32;
        this.letterCount = letterCount;
        this.units = units;
        this.dropout = dropout;
        first = AddChild(new Conv2D(Filters, 3, stride: 2, padding: 1), "first");
        second = AddChild(new Conv2D(Filters, 3, padding: 1), "second");
        narrow = AddChild(new Sequential(new Dense(this.units), new LayerNorm(), new Relu(), new Dropout(dropout)), "narrow");
        forward = AddChild(new Gru(this.units), "forward");
        backward = AddChild(new Gru(this.units), "backward");
        letters = AddChild(new Sequential(new Dropout(this.dropout), new Dense(this.letterCount + 1)), "letters");
    }

    /// <summary>Runs the network.</summary>
    /// <param name="input">Pictures of the pitches over time, [batch, times, bands].</param>
    /// <returns>Logarithms of the chances of "no letter" and of each letter, for every second time step, [batch, steps, letters + 1].</returns>
    protected override Tensor Run(Tensor input) {
        int batch = input.Size(0);
        int[] lengths = Array.ConvertAll(Lengths(input), length => (length + 1) / 2);
        Tensor hidden = Activations.Relu(first.Forward(input.Unsqueeze(1)));
        int steps = hidden.Size(2);
        // Without the mask, the filling would leak into the last steps of short recordings.
        Tensor isReal = Tensor.FromArray([.. lengths.SelectMany(length => Enumerable.Range(0, steps).Select(step => step < length ? 1f : 0f))], batch, steps, 1);
        hidden = Activations.Relu(second.Forward(hidden * isReal.Unsqueeze(1)));
        hidden = narrow.Forward(hidden.Permute(0, 2, 1, 3).Reshape(batch, steps, -1));
        Tensor both = Tensor.Cat(2, forward.Forward(hidden), Turn(backward.Forward(Turn(hidden, lengths)), lengths));
        Tensor scores = Activations.LogSoftmax(letters.Forward(both), 2);
        Tensor silence = Tensor.FromArray([0, .. Enumerable.Repeat(Never, letterCount)], letterCount + 1);
        return Tensor.Where(isReal.Eq(0f), silence, scores);
    }

    /// <summary>Rows until the last one that is not all zeros.</summary>
    static int[] Lengths(Tensor input) {
        int times = input.Size(1), bands = input.Size(2);
        float[] values = input.ToArray();
        return [.. Enumerable.Range(0, input.Size(0)).Select(sample => {
            int last = values.AsSpan(sample * times * bands, times * bands).LastIndexOfAnyExcept(0f);
            return Math.Max(1, last / bands + 1);
        })];
    }

    /// <summary>Reverses the real part of every recording and leaves the filling at the end.</summary>
    static Tensor Turn(Tensor hidden, int[] lengths) {
        int steps = hidden.Size(1), size = hidden.Size(2);
        float[] order = [.. lengths.SelectMany((length, sample) => Enumerable.Range(0, steps).Select(step => (float) (sample * steps + (step < length ? length - 1 - step : step))))];
        return hidden.Reshape(-1, size).IndexSelect(0, Tensor.FromArray(order, order.Length)).Reshape(lengths.Length, steps, size);
    }
}
