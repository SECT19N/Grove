using Grove.Core;

namespace Grove.Nn;

/// <summary>Losses for sequences without known timing. Unlike the float versions in <see cref="Losses"/>, gradients flow through them.</summary>
public static class SequenceLosses {
    /// <summary>Stands for the logarithm of 0. A real infinity would turn into NaN when subtracted.</summary>
    const float Impossible = -1e30f;

    /// <summary>CTC: the chance of all ways to stretch the labels over the time steps.</summary>
    /// <param name="logProbabilities">Log-probabilities shaped [time, classes].</param>
    /// <param name="labels">Wanted labels, without blanks.</param>
    /// <param name="blank">Class that means "no label".</param>
    /// <returns>The negative log-likelihood.</returns>
    public static Tensor Ctc(Tensor logProbabilities, int[] labels, int blank = 0) {
        int states = 2 * labels.Length + 1;
        int[] path = [.. Enumerable.Range(0, states).Select(state => state % 2 is 0 ? blank : labels[state / 2])];
        float[] canSkip = [.. Enumerable.Range(0, states).Select(state => state >= 2 && path[state] != blank && path[state] != path[state - 2] ? 1f : 0f)];
        Tensor skipAllowed = Tensor.FromArray(canSkip, states);
        Tensor emissions = logProbabilities.IndexSelect(1, Tensor.FromArray(Array.ConvertAll(path, label => (float) label), states));
        Tensor forward = Tensor.Where(Tensor.Arange(states).Lt(2), emissions.Slice(0, 0, 1).Squeeze(0), Tensor.Full(Impossible, states));
        for (int time = 1; time < logProbabilities.Size(0); time++) {
            Tensor fromPrevious = Shift(forward, 1);
            Tensor fromSkip = Tensor.Where(skipAllowed, Shift(forward, 2), Tensor.Full(Impossible, states));
            forward = MathOps.LogSumExp(Tensor.Stack(0, forward, fromPrevious, fromSkip), 0) + emissions.Slice(0, time, time + 1).Squeeze(0);
        }
        return -MathOps.LogSumExp(forward.Slice(0, Math.Max(0, states - 2), states), 0);
    }

    /// <summary>RNN transducer loss from the scores along the wanted labels.</summary>
    /// <param name="blankLogProbabilities">Log-probability of moving on in time, shaped [time, labels + 1].</param>
    /// <param name="emitLogProbabilities">Log-probability of the next wanted label, shaped [time, labels].</param>
    /// <returns>The negative log-likelihood.</returns>
    public static Tensor Rnnt(Tensor blankLogProbabilities, Tensor emitLogProbabilities) {
        int timeSteps = blankLogProbabilities.Size(0), states = blankLogProbabilities.Size(1);
        Tensor earlier = Tensor.Where(Tensor.Arange(states).Unsqueeze(1).Ge(Tensor.Arange(states)), Tensor.Zeros(1), Tensor.Full(Impossible, 1));
        Tensor entering = Tensor.Where(Tensor.Arange(states).Eq(0f), Tensor.Zeros(1), Tensor.Full(Impossible, 1));
        Tensor forward = entering;
        for (int time = 0; time < timeSteps; time++) {
            // Emitting labels v..u within one step costs the difference of two running sums.
            Tensor emitted = emitLogProbabilities.Slice(0, time, time + 1).Squeeze(0).Pad(0, 1, 0).CumSum(0);
            forward = MathOps.LogSumExp((entering - emitted).Unsqueeze(0) + earlier, 1) + emitted;
            entering = forward + blankLogProbabilities.Slice(0, time, time + 1).Squeeze(0);
        }
        return -entering.Slice(0, states - 1, states).Sum();
    }

    static Tensor Shift(Tensor values, int places) => values.Pad(0, places, 0, value: Impossible).Slice(0, 0, values.Size(0));
}
